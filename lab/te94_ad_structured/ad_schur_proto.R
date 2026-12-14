suppressMessages({library(torch); library(jaba.torch)})
ns <- asNamespace("jaba.torch"); torch_set_num_threads(4L); options(jaba.torch.fallback = "silent")
tt <- function(x) torch_tensor(x, dtype = torch_float64())
# AD + Schur 補數的 Laplace（原型）：u = (p 側：每單位 1 維，彼此不耦合；q 側：少量交叉元素）
ad_schur_obj <- function(prog, p_var, q_var) {
  n_p <- length(prog$meta$ir$layer$idx[[p_var]]); n_q <- length(prog$meta$ir$layer$idx[[q_var]])
  st <- new.env(); st$u <- torch_zeros(n_p + n_q, dtype = torch_float64()); st$newton <- 0L
  f_of <- function(p_t, u) prog$eval_total(p_t, setNames(list(u[1:n_p], u[(n_p + 1):(n_p + n_q)]), c(p_var, q_var)))
  # 結構化 Hessian：1 次反傳得 p 側對角，n_q 次反傳得 q 側整欄（AD，沒有手推公式）
  hess <- function(p_t, u, create_graph) {
    f <- f_of(p_t, u)
    g <- autograd_grad(f, u, create_graph = TRUE)[[1]]
    if (isTRUE(getOption("proto_vmap"))) {
      # 一次批次反傳：第 1 組是 p 側全 1（p 側互不耦合，得對角），其餘是 q 側各一個 one-hot（得整欄）
      E <- torch_zeros(c(n_q + 1L, n_p + n_q), dtype = torch_float64())
      E[1, 1:n_p] <- 1
      for (j in seq_len(n_q)) E[j + 1L, n_p + j] <- 1
      lv_ns <- asNamespace("lumos")
      Hb <- lv_ns$lumos_with_vmap(n_q + 1L, function(lv) {
        h <- lv_ns$.autograd_grad(g, u, lv_ns$.add_bdim(E, 0L, lv), retain_graph = TRUE, create_graph = create_graph)[[1]]
        lv_ns$.rm_bdim(h, lv, n_q + 1L, 0L)
      })
      hp <- Hb[1, 1:n_p]
      Hq <- Hb[2:(n_q + 1L), ]$t()
    } else {
      hp <- autograd_grad(torch_sum(g[1:n_p]), u, create_graph = create_graph, retain_graph = TRUE)[[1]][1:n_p]
      cols <- lapply(seq_len(n_q), \(j) autograd_grad(g[n_p + j], u, create_graph = create_graph, retain_graph = TRUE)[[1]])
      Hq <- torch_stack(cols, dim = 2L)              # (n_p+n_q) x n_q
    }
    list(f = f, g = g, a_p = hp, A_pq = Hq[1:n_p, ], A_qq = Hq[(n_p + 1):(n_p + n_q), ])
  }
  schur <- function(h) {
    if (isTRUE(getOption('dbg'))) { print(range(as.numeric(h$a_p))); print(diag(as.matrix(h$A_qq))); print(dim(h$A_pq)) }
    W <- h$A_pq / h$a_p$unsqueeze(2L)
    Sm <- h$A_qq - h$A_pq$t()$mm(W); Sm <- 0.5 * (Sm + Sm$t())
    list(W = W, L = linalg_cholesky(Sm))
  }
  solve_A <- function(h, sc, r) {
    rp <- r[1:n_p]; rq <- r[(n_p + 1):(n_p + n_q)]
    xq <- torch_cholesky_solve((rq - sc$W$t()$mv(rp))$unsqueeze(2L), sc$L)$squeeze(2L)
    torch_cat(list((rp - h$A_pq$mv(xq)) / h$a_p, xq))
  }
  find_mode <- function(p_t) {
    u <- st$u$detach()
    for (it in 1:50) {
      u$requires_grad_(TRUE)
      h <- with_enable_grad(hess(p_t$detach(), u, FALSE)); st$newton <- st$newton + 1L
      step <- solve_A(h, schur(h), h$g$detach())
      u <- (u$detach() - step)$detach()
      if (as.numeric(step$abs()$max()) < 1e-9) break
    }
    st$u <- u; u
  }
  laplace_nll <- function(p_t, u, create_graph) {
    h <- hess(p_t, u, create_graph); sc <- schur(h)
    ld <- torch_sum(torch_log(h$a_p)) + torch_sum(torch_log(torch_diagonal(sc$L))) * 2
    list(nll = h$f - tt(0.5 * (n_p + n_q) * log(2 * pi)) + ld * 0.5, h = h, sc = sc)
  }
  fn <- function(p) { p_t <- tt(p); u <- find_mode(p_t)
    as.numeric(with_enable_grad({ u$requires_grad_(TRUE); laplace_nll(p_t, u, FALSE)$nll })) }
  gr <- function(p) {
    p_t <- tt(p); u <- find_mode(p_t)
    with_enable_grad({
      p_t$requires_grad_(TRUE); u$requires_grad_(TRUE)
      o <- laplace_nll(p_t, u, TRUE)
      gg <- autograd_grad(o$nll, list(p_t, u), retain_graph = TRUE)
      # 隱函數：d nll/dp = ∂/∂p − (A⁻¹ ∂nll/∂u)ᵀ ∂g/∂p … 這裡 g = ∇f，dû/dp = A⁻¹ ∂g/∂p
      v <- solve_A(lapply(o$h, \(x) x$detach()), lapply(o$sc, \(x) x$detach()), gg[[2]]$detach())
      g_p2 <- autograd_grad(torch_sum(v * o$h$g), p_t)[[1]]
      as.numeric(gg[[1]] - g_p2)
    })
  }
  list(fn = fn, gr = gr, st = st)
}
tm <- function(o, p, reps = 4) { o$fn(p); o$gr(p); t0 <- proc.time()[["elapsed"]]
  for (r in seq_len(reps)) { pp <- p + 0.01 * r; o$fn(pp); o$gr(pp) }; (proc.time()[["elapsed"]] - t0) / reps }
set.seed(1)
for (N in c(300L, 1000L)) {
  J <- 20L; g <- expand.grid(p = seq_len(N), i = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(rnorm(N)[g$p] - seq(-1, 1, length.out = J)[g$i]))
  dat <- list(y = y, p = g$p, i = g$i, N = N, J = J)
  m2 <- jaba({ s ~ exponential(1); t ~ exponential(1)
    theta ~ normal(0, s, dim = N) |> laplace(); b ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i]) })
  prog <- ns$jaba_torch_program(m2, dat)
  fast <- ns$torch_fast_laplace_obj(prog); ad <- ad_schur_obj(prog, "theta", "b")
  p <- prog$par + c(0.1, -0.2)
  cat(sprintf("N=%d  |dfn| %.1e  |dgr| %.1e\n", N, abs(ad$fn(p) - fast$fn(p)), max(abs(ad$gr(p) - as.numeric(fast$gr(p))))))
  n0 <- ad$st$newton
  cat(sprintf("      Schur template %.3fs   AD+Schur loop %.3fs\n", tm(fast, p), tm(ad, p)))
  options(proto_vmap = TRUE); ad2 <- ad_schur_obj(prog, "theta", "b")
  cat(sprintf("      AD+Schur vmap %.3fs  |dfn| vs loop %.1e |dgr| %.1e\n", tm(ad2, p), abs(ad2$fn(p) - ad$fn(p)), max(abs(ad2$gr(p) - ad$gr(p)))))
  gen <- ns$torch_laplace_prog_obj(prog, he_mode = "none")
  cat(sprintf("      generic vs AD: |dfn| %.1e  fast vs generic |dfn| %.1e\n", abs(gen$fn(p) - ad$fn(p)), abs(gen$fn(p) - fast$fn(p))))
  options(proto_vmap = FALSE)
}
