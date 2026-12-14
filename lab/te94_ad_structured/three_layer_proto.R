suppressMessages({library(torch); library(jaba.torch)}); ns <- asNamespace("jaba.torch")
torch_set_num_threads(4L); tt64 <- function(x) torch_tensor(x, dtype = torch_float64())
lv <- asNamespace("lumos")
# 稠密 ψ（三層：θ 在 eval_joint 裡求積），Hessian 用一次批次反傳（K 個 one-hot）
ad_dense_obj <- function(joint, rnd, K) {
  st <- new.env(); st$u <- torch_zeros(K, dtype = torch_float64())
  hess <- function(p_t, u, create_graph) {
    f <- joint(p_t, setNames(list(u), rnd)); g <- autograd_grad(f, u, create_graph = TRUE)[[1]]
    E <- torch_eye(K, dtype = torch_float64())
    H <- lv$lumos_with_vmap(K, function(l) lv$.rm_bdim(lv$.autograd_grad(g, u, lv$.add_bdim(E, 0L, l),
      retain_graph = TRUE, create_graph = create_graph)[[1]], l, K, 0L))
    list(f = f, g = g, A = (H + H$t()) * 0.5)
  }
  find_mode <- function(p_t) { u <- st$u$detach()
    for (it in 1:50) { u$requires_grad_(TRUE); h <- with_enable_grad(hess(p_t$detach(), u, FALSE))
      step <- torch_cholesky_solve(h$g$detach()$unsqueeze(2L), linalg_cholesky(h$A$detach()))$squeeze(2L)
      u <- (u$detach() - step)$detach(); if (as.numeric(step$abs()$max()) < 1e-9) break }
    st$u <- u; u }
  nll <- function(p_t, u, cg) { h <- hess(p_t, u, cg); L <- linalg_cholesky(h$A)
    list(v = h$f - tt64(0.5 * K * log(2 * pi)) + torch_sum(torch_log(torch_diagonal(L))), h = h, L = L) }
  fn <- function(p) { p_t <- tt64(p); u <- find_mode(p_t); as.numeric(with_enable_grad({ u$requires_grad_(TRUE); nll(p_t, u, FALSE)$v })) }
  gr <- function(p) { p_t <- tt64(p); u <- find_mode(p_t)
    with_enable_grad({ p_t$requires_grad_(TRUE); u$requires_grad_(TRUE); o <- nll(p_t, u, TRUE)
      gg <- autograd_grad(o$v, list(p_t, u), retain_graph = TRUE)
      v <- torch_cholesky_solve(gg[[2]]$detach()$unsqueeze(2L), o$L$detach())$squeeze(2L)
      as.numeric(gg[[1]] - autograd_grad(torch_sum(o$h$g * v), p_t)[[1]]) }) }
  list(fn = fn, gr = gr)
}
tm <- function(o, p, reps = 3) { o$fn(p); o$gr(p); t0 <- proc.time()[["elapsed"]]
  for (r in seq_len(reps)) { pp <- p + 0.01 * r; o$fn(pp); o$gr(pp) }; (proc.time()[["elapsed"]] - t0) / reps }
for (type in c("a", "b", "c")) {
  src <- readLines("flagship_models.R"); src <- src[1:(grep("^  truth <- c\\(sd_t|^}$", src)[1])]
  N <- 300L; a <- c(type, "ml", "300"); commandArgs <- function(...) a
  eval(parse(text = sub("^a <- commandArgs\\(TRUE\\)", "a <- a", src[-(1:6)])))
  prog <- ns$jaba_torch_program(m, dat)
  rnd <- prog$meta$ir$layer$vars$random; K <- length(prog$meta$ir$layer$idx[[rnd]])
  q <- ns$torch_quad_obj(prog, points = 5L, adaptive = FALSE, he_mode = "none", allow_random = TRUE)
  o_louis <- ns$torch_laplace_prog_obj(prog, he_mode = "none", eval_joint_fn = q$eval_joint_fn, eval_louis_fn = q$eval_louis_fn)
  o_ad <- ns$torch_laplace_prog_obj(prog, he_mode = "none", eval_joint_fn = q$eval_joint_fn)
  o_b <- ad_dense_obj(q$eval_joint_fn, rnd, K)
  p <- prog$par + seq(-0.05, 0.05, length.out = length(prog$par))
  f0 <- o_louis$fn(p); g0 <- as.numeric(o_louis$gr(p))
  cat(sprintf("type %s (K=%d, %d outer): |dfn| loop %.1e batched %.1e  |dgr| loop %.1e batched %.1e\n", type, K, length(p),
    abs(o_ad$fn(p) - f0), abs(o_b$fn(p) - f0), max(abs(as.numeric(o_ad$gr(p)) - g0)), max(abs(o_b$gr(p) - g0))))
  cat(sprintf("        Louis %.2fs   AD loop %.2fs   AD batched %.2fs  (fn+gr)\n", tm(o_louis, p), tm(o_ad, p), tm(o_b, p)))
}
