# exp-advb ψ 層原型（2026-12-18）。ψ 是跨單位共用的潛在變項（例如當成隨機效果的題目參數）
#
# g(θ, ψ) = 引擎的目標（各單位的負邊際對數概似相加）加先驗項。ψ 用 Laplace 積掉：
#   obj(θ) = g(θ, ψ̂) + ½ log|H| − (q / 2) log 2π，ψ̂ = argmin_ψ g，H = ∂²g/∂ψ²
# 導數全部用自動微分，逐塊算。|H| 是各塊相加之後才取行列式，所以分三趟：
#   第 1 趟：累加 H，取 W = H⁻¹
#   第 2 趟：每塊算 y + ½⟨W, H_塊⟩ 對 θ 與 ψ 的梯度（log|H| 的微分是 tr(H⁻¹ dH)，可以逐塊加）
#   第 3 趟：ψ̂ 隨 θ 移動的那一項，−(∂²g/∂θ∂ψ) H⁻¹ ∂_ψ(½ log|H|)，是一個 Hessian 乘向量
# psi：par 裡屬於 ψ 的名稱

# hess = "exact"：H 是 g 的真正二階導數，每塊對 ψ 的每個元素各做一次穿過整張圖（解眾數、求積）的反向
# hess = "fixed"：節點固定時的 H，= −Σ_單位 { E[曲率] + Cov[梯度] }，期望與共變數是對節點取（權重是後驗權重）
#   反向只穿過 lj 本身，不穿過解眾數與求積。節點仍留在圖裡，所以三階導數照樣由自動微分給
#   這是 lumos 的 fixed_hess 的做法。lumos 的 rows_hess 另外利用「一列資料只讀少數幾個 ψ」，那要切計算圖，這裡沒有
advb_psi <- function(eng, psi, hess = c("exact", "fixed")) {
  hess <- match.arg(hess)
  if (hess == "fixed" && eng$nodes$M != 1L) stop("advb: hess = \"fixed\" needs one node set (M = 1)", call. = FALSE)
  flat <- function(g) torch_cat(lapply(g, \(t) t$reshape(-1L)))
  rows <- function(g, x, graph) torch_stack(lapply(seq_len(g$shape[1L]), \(i) flat(advb_grad(g[i], x, graph = graph))))
  # 固定節點的 H（一塊）。x：節點 [n, S, d]。graph = TRUE 時結果留在圖裡
  # 用一個全零的 δ 加在 ψ 上：對 δ 微分只會穿過 lj，不會穿過後驗權重與節點
  fixed_h <- function(p, cx, x, graph) {
    ps <- p[psi]
    q <- sum(vapply(ps, \(t) t$numel(), 0))
    dl <- torch_zeros(q, dtype = dt64())$requires_grad_(TRUE)
    pd <- p
    at <- 0L
    for (nm in psi) {
      k <- ps[[nm]]$numel()
      pd[[nm]] <- ps[[nm]] + dl$narrow(1L, at + 1L, k)$reshape(ps[[nm]]$shape)
      at <- at + k
    }
    pk <- nnf_softmax(cx$ell(p, x) + cx$lw, dim = 2L)
    if (!graph) pk <- pk$detach()
    ell <- cx$ell(pd, x)
    w <- torch_ones_like(ell)$requires_grad_(TRUE)
    g <- advb_grad((ell * w)$sum(), list(dl), graph = TRUE)[[1L]]
    G <- torch_stack(lapply(seq_len(q), \(i) advb_grad(g[i], list(w), graph = graph)[[1L]]), dim = 3L)
    gb <- (pk$unsqueeze(3L) * G)$sum(dim = 2L)
    cov <- torch_einsum("ns,nsa,nsb->ab", list(pk, G, G)) - torch_matmul(gb$t(), gb)
    gs <- advb_grad((ell * pk)$sum(), list(dl), graph = TRUE)[[1L]]
    -(rows(gs, list(dl), graph) + cov)
  }
  # 值、對 ψ 的梯度、H（d = 0 時優先走 lumos C++ Hessian，q = 900 僅 ~0.15 s）
  gh <- function(par) {
    if (is.function(eng$fgh_psi)) return(eng$fgh_psi(par, psi))
    eng$pass(par, function(y, p, cx) {
      ps <- unname(p[psi])
      g <- flat(advb_grad(y, ps, graph = TRUE))
      H <- if (hess == "exact" || is.null(cx)) rows(g, ps, FALSE) else fixed_h(p, cx, cx$x()$detach(), FALSE)
      list(f = y, g = g, H = H)
    })
  }
  put <- function(par, x) {
    out <- advb_unpack(x, par[psi])
    par[psi] <- out
    par
  }
  # 內層：對 ψ 做有回溯的 Newton；H 非正定時以特徵值絕對值修正確保為下降方向
  inner <- function(par, tol = 1e-8, max_iter = 50L) {
    r <- gh(par)
    for (it in seq_len(max_iter)) {
      H <- 0.5 * (r$H + r$H$t())
      ch <- linalg_cholesky_ex(H)
      step <- if (as.integer(ch$info$item()) == 0L) {
        -as.numeric(torch_cholesky_solve(r$g$unsqueeze(2L), ch$L)$squeeze(2L))
      } else {
        eg <- linalg_eigh(H)
        lam <- eg[[1L]]$abs()$clamp(min = 1e-6)
        -as.numeric(torch_matmul(eg[[2L]], torch_matmul(eg[[2L]]$t(), r$g$unsqueeze(2L)) / lam$unsqueeze(2L))$squeeze(2L))
      }
      x <- advb_pack(par[psi])
      al <- 1
      repeat {
        cand <- put(par, x + al * step)
        rc <- tryCatch(gh(cand), error = \(e) NULL)
        if (!is.null(rc) && is.finite(as.numeric(rc$f$item())) && as.numeric(rc$f$item()) <= as.numeric(r$f$item()) + 1e-10) break
        al <- al * 0.5
        if (al < 1e-6) stop("advb: the inner solve for psi could not decrease the objective", call. = FALSE)
      }
      par <- cand
      r <- rc
      if (max(abs(al * step)) < tol) break
    }
    g_end <- as.numeric(r$g$abs()$max()$item())
    h_sc <- 1 + as.numeric(r$H$abs()$max()$item())
    if (!is.finite(g_end) || g_end > 1e-4 * h_sc) {
      stop(sprintf("advb: the inner solve for psi did not converge in %d steps (max |gradient| %.2e)", max_iter, g_end), call. = FALSE)
    }
    list(par = par, r = r, iter = it)
  }
  # 外層目標與對 θ 的梯度。par 裡的 ψ 當起點
  eval <- function(par, grad = TRUE) {
    s <- inner(par)
    par <- s$par
    H <- 0.5 * (s$r$H + s$r$H$t())
    ch <- linalg_cholesky_ex(H)
    if (as.integer(ch$info$item()) != 0L) stop("advb: the psi Hessian is not positive definite", call. = FALSE)
    q <- H$shape[1L]
    f <- as.numeric(s$r$f$item()) + as.numeric(ch$L$diag()$log()$sum()$item()) - 0.5 * q * log(2 * pi)
    out <- list(f = f, par = par, H = H, inner_iter = s$iter, g_psi_max = as.numeric(s$r$g$abs()$max()$item()))
    if (!grad) return(out)
    W <- torch_cholesky_inverse(ch$L)
    if (is.function(eng$laplace_grad)) {
      g_fast <- tryCatch(eng$laplace_grad(par, psi, W), error = \(e) NULL)
      if (!is.null(g_fast) && all(is.finite(g_fast))) {
        out$g <- g_fast
        return(out)
      }
    }
    th <- setdiff(names(par), psi)
    a <- eng$pass(par, function(y, p, cx) {
      ps <- unname(p[psi])
      Hc <- if (hess == "exact" || is.null(cx)) rows(flat(advb_grad(y, ps, graph = TRUE)), ps, TRUE) else fixed_h(p, cx, cx$x(), TRUE)
      tot <- y + 0.5 * (W * Hc)$sum()
      list(th = flat(advb_grad(tot, unname(p[th]))), ps = flat(advb_grad(0.5 * (W * Hc)$sum(), ps)))
    })
    v <- torch_matmul(W, a$ps)
    b <- eng$pass(par, function(y, p, cx) {
      g <- flat(advb_grad(y, unname(p[psi]), graph = TRUE))
      list(th = flat(advb_grad((g * v)$sum(), unname(p[th]))))
    })
    out$g <- as.numeric(a$th - b$th)
    out
  }
  list(eval = eval, inner = inner, gh = gh, psi = psi, hess = hess)
}

# 擬合：optim 走 θ，ψ 每次從上一次的解出發
advb_psi_fit <- function(lay, par, maxit = 200L) {
  th <- setdiff(names(par), lay$psi)
  st <- new.env()
  st$par <- par
  both <- function(x) {
    if (!identical(x, st$x)) {
      cur <- st$par
      cur[th] <- advb_unpack(x, par[th])
      r <- lay$eval(cur)
      st$x <- x
      st$r <- r
      st$par <- r$par
    }
    st$r
  }
  o <- optim(advb_pack(par[th]), \(x) both(x)$f, \(x) both(x)$g, method = "L-BFGS-B", control = list(maxit = maxit, factr = 1e5))
  r <- both(o$par)
  list(par = r$par, value = o$value, convergence = o$convergence, counts = o$counts, H = r$H)
}
