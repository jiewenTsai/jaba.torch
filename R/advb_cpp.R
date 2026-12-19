# exp-advb：整個迴圈在 lumos 的 C++ 裡跑（2026-12-18）。一份重播步驟、資料當輸入、多執行緒、ψ 層逐列
# 需要 lumos 的副本（lumos_unit_marginal_data()，還沒進 repo）。只支援解的 embedding。多組節點時不用逐列算法
# 回傳的物件和 R 版的用法相同：eval(par)、se(par)，有 ψ 時是 Laplace 過的目標
# embed = "learned"：每個單位的中心與尺度是參數，回傳的 eval(par, emb, grad) 和 R 引擎學的版本相同，可以交給 advb_optim()
advb_engine_cpp <- function(lj, data, d, nodes, par, psi = character(), chunk = 2000L, prior = NULL, threads = 1L, rows = TRUE,
                            embed = c("solved", "learned"), allow_unbounded = FALSE) {
  embed <- match.arg(embed)
  if (embed == "learned") {
    if (length(psi)) stop("advb: the psi layer needs solved embeddings", call. = FALSE)
    advb_guard_learned(nodes, allow_unbounded)
  }
  chunk <- advb_chunk_size(chunk)
  advb_check_data(data)
  um <- lumos::lumos_unit_marginal_data
  # 多組節點（ELBO、IWAE）：節點排成一組接一組，C++ 端先在組內 logsumexp，再用 wm 加權。需要有 wm 引數的 lumos 副本
  several <- nodes$M > 1L
  if (several && !("wm" %in% names(formals(um)))) stop("advb: this lumos takes one node set (M = 1) only", call. = FALSE)
  th <- setdiff(names(par), psi)
  like_p <- par[th]
  like_s <- par[psi]
  vec <- function(lst) if (length(lst)) torch_cat(lapply(unname(lst), \(t) t$reshape(-1L))) else torch_zeros(0L, dtype = dt64())
  # 在重播步驟裡把向量拆回具名的張量。大小是參數的大小，和人數無關
  unvec <- function(v, like) {
    out <- list()
    at <- 0L
    for (nm in names(like)) {
      k <- like[[nm]]$numel()
      out[[nm]] <- v$narrow(1L, at + 1L, k)$reshape(like[[nm]]$shape)
      at <- at + k
    }
    out
  }
  nd <- names(data)
  # lj 是 list 時一個潛在類別一個函數：每個類別各自解眾數、各自放節點（需要接受 list 的 lumos 副本）
  ljs <- if (is.function(lj)) list(lj) else lj
  if (length(ljs) > 1L && embed == "learned") stop("advb: latent classes need solved embeddings", call. = FALSE)
  flats <- lapply(ljs, \(l) function(p, s, u, ...) l(c(unvec(p, like_p), unvec(s, like_s)), u$permute(c(2L, 1L, 3L)), stats::setNames(list(...), nd)))
  flat <- if (length(flats) == 1L) flats[[1L]] else flats
  extra <- if (!is.null(prior)) function(p, s) prior(c(unvec(p, like_p), unvec(s, like_s)))
  # 共用節點：[d, Q] 與 [Q]。每個單位各自的節點：[N, d, Q] 與 [N, Q]（需要收這種形狀的 lumos 副本）
  shift <- NULL
  if (isTRUE(nodes$per_unit) && advb_nodes_n(nodes) != data[[1L]]$shape[1L]) {
    stop("advb: per-unit nodes were made for ", advb_nodes_n(nodes), " units, the data have ", data[[1L]]$shape[1L], call. = FALSE)
  }
  # 平移的節點表：有 shift 引數的 lumos 副本每塊自己算節點。沒有的話在這裡整份算出來
  if (isTRUE(nodes$lazy) && !("shift" %in% names(formals(um)))) nodes <- advb_nodes_at(nodes)
  if (isTRUE(nodes$lazy)) {
    zq <- nodes$base$t()$contiguous()
    lw <- torch_full(nodes$M * nodes$K, -log(nodes$K), dtype = dt64())
    shift <- nodes$shift$contiguous()
  } else if (isTRUE(nodes$per_unit)) {
    nu <- data[[1L]]$shape[1L]
    zq <- nodes$z$reshape(c(nu, nodes$M * nodes$K, nodes$d))$transpose(2L, 3L)$contiguous()
    lw <- nodes$logw$reshape(c(nu, nodes$M * nodes$K))$contiguous()
  } else {
    zq <- nodes$z$reshape(c(nodes$M * nodes$K, nodes$d))$t()$contiguous()
    lw <- nodes$logw$reshape(-1L)
  }
  args <- list(flat, data, zq, lw, vec(like_p), if (length(psi)) vec(like_s), chunk = chunk, extra = extra, threads = threads, rows = rows)
  if (several) args$wm <- nodes$wm
  if (!is.null(shift)) {
    args$shift <- shift
    if ("shift_scale" %in% names(formals(um))) args$shift_scale <- nodes$scale %||% 1
  }
  f <- do.call(um, args)
  num <- function(t) as.numeric(t$detach())
  q <- length(advb_pack(like_s))
  out <- list(psi = psi, th = th, backend = "lumos_cpp", objective = nodes$objective)
  if (embed == "learned") {
    out$embed <- "learned"
    out$eval <- function(par, emb = NULL, grad = TRUE) {
      r <- f(if (grad) "learned" else "learned_f", vec(par[th]), M = list(emb$m, emb$s))
      list(f = num(r[[1L]]), g_par = if (grad) advb_unpack(num(r[[2L]]), like_p), g_emb = if (grad) list(m = r[[3L]], s = r[[4L]]))
    }
    return(out)
  }
  if (!q) {
    out$eval <- function(par, grad = TRUE) {
      p <- vec(par[th])
      if (grad) {
        r <- f("fgp", p)
        list(f = num(r[[1L]]), g = num(r[[2L]]))
      } else {
        list(f = num(f("f", p)[[1L]]), g = NULL)
      }
    }
    # fixed = TRUE：節點固定、逐列的 Hessian（需要有 "hess_fixed" 模式的 lumos 副本。做不到的塊自動退回一般算法）
    # 較新的副本另外回傳「用了節點固定算法的塊數、總塊數」，由 hess_used() 取得（上一次 fixed = TRUE 的呼叫）
    used <- NULL
    out$hess <- function(par, fixed = FALSE) {
      r <- f(if (fixed) "hess_fixed" else "hess", vec(par[th]))
      used <<- if (fixed && length(r) > 1L) as.numeric(r[[2L]])
      r[[1L]]
    }
    out$hess_used <- function() used
    out$um_fn <- f
    out$vec <- vec
    out$like_p <- like_p
    out$like_s <- like_s
    return(out)
  }
  # ψ 層：和 R/psi.R 同一個算法，導數由 C++ 的模式給；H 非正定時以特徵值絕對值修正確保下降方向
  out$eval <- function(par, grad = TRUE) {
    p <- vec(par[th])
    s <- vec(par[psi])
    r <- f("fgh", p, s)
    for (it in 1:50) {
      H <- 0.5 * (r[[3L]] + r[[3L]]$t())
      ch <- linalg_cholesky_ex(H)
      step <- if (as.integer(ch$info$item()) == 0L) {
        -torch_cholesky_solve(r[[2L]]$unsqueeze(2L), ch$L)$squeeze(2L)
      } else {
        eg <- linalg_eigh(H)
        lam <- eg[[1L]]$abs()$clamp(min = 1e-6)
        -torch_matmul(eg[[2L]], torch_matmul(eg[[2L]]$t(), r[[2L]]$unsqueeze(2L)) / lam$unsqueeze(2L))$squeeze(2L)
      }
      al <- 1
      repeat {
        rc <- tryCatch(f("fgh", p, s + al * step), error = \(e) NULL)
        if (!is.null(rc) && is.finite(num(rc[[1L]])) && num(rc[[1L]]) <= num(r[[1L]]) + 1e-10) break
        al <- al * 0.5
        if (al < 1e-6) stop("advb: the inner solve for psi could not decrease the objective", call. = FALSE)
      }
      s <- s + al * step
      r <- rc
      if (max(abs(num(step)) * al) < 1e-8) break
    }
    g_end <- max(abs(num(r[[2L]])))
    h_sc <- 1 + max(abs(num(r[[3L]])))
    if (!is.finite(g_end) || g_end > 1e-4 * h_sc) {
      stop(sprintf("advb: the inner solve for psi did not converge in 50 steps (max |gradient| %.2e)", g_end), call. = FALSE)
    }
    H <- 0.5 * (r[[3L]] + r[[3L]]$t())
    ch <- linalg_cholesky_ex(H)
    if (as.integer(ch$info$item()) != 0L) stop("advb: the psi Hessian is not positive definite", call. = FALSE)
    L <- ch$L
    par[psi] <- advb_unpack(num(s), like_s)
    res <- list(f = num(r[[1L]]) + num(L$diag()$log()$sum()) - 0.5 * q * log(2 * pi), par = par, H = H, inner_iter = it, g_psi_max = g_end)
    if (!grad) return(res)
    W <- torch_cholesky_inverse(L)
    a <- f("outer", p, s, W)
    v <- torch_matmul(W, a[[2L]])
    res$g <- num(a[[1L]] - f("cross", p, s, v)[[1L]])
    res
  }
  out$um_fn <- f
  out$vec <- vec
  out$like_p <- like_p
  out$like_s <- like_s
  out
}

# optim 走非 ψ 的參數，給 C++ 引擎用（有沒有 ψ 都可以）；支援下界 lower、上界 upper 與 free 遮罩（FALSE 固定在 par 的值）
advb_optim_cpp <- function(eng, par, maxit = 500L, on_eval = NULL, lower = -Inf, upper = Inf, free = NULL) {
  x0 <- advb_pack(par[eng$th])
  P <- length(x0)
  if (is.null(free)) free <- rep(TRUE, P)
  if (length(free) != P) stop("advb: `free` must match the number of outer parameters", call. = FALSE)
  lo <- if (is.null(lower) || length(lower) == 0L) rep(-Inf, P) else rep_len(as.numeric(lower), P)
  hi <- if (is.null(upper) || length(upper) == 0L) rep(Inf, P) else rep_len(as.numeric(upper), P)
  if (any(!free) && (any(x0[!free] < lo[!free]) || any(x0[!free] > hi[!free]))) {
    stop("advb: fixed parameter value lies outside the parameter bounds [lower, upper]", call. = FALSE)
  }
  idx_f <- which(free)
  full <- function(z) replace(x0, idx_f, z)
  st <- new.env()
  st$par <- par
  both <- function(x) {
    if (!identical(x, st$x)) {
      cur <- st$par
      cur[eng$th] <- advb_unpack(x, par[eng$th])
      r <- eng$eval(cur)
      st$x <- x
      st$r <- r
      if (!is.null(r$par)) st$par <- r$par else st$par <- cur
      st$n <- (if (is.null(st$n)) 0L else st$n) + 1L
      if (!is.null(on_eval)) on_eval(r$f, st$n)
    }
    st$r
  }
  # 確保自由參數起點落在 [lo, hi] 內
  x0_f <- pmin(pmax(x0[idx_f], lo[idx_f]), hi[idx_f])
  o <- optim(x0_f, \(z) both(full(z))$f, \(z) both(full(z))$g[idx_f], method = "L-BFGS-B",
    lower = lo[idx_f], upper = hi[idx_f], control = list(maxit = maxit, factr = 1e5))
  both(full(o$par))
  list(par = st$par, value = o$value, convergence = o$convergence, counts = o$counts, H = st$r$H, emb = NULL)
}
