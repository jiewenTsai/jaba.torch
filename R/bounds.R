# 外層參數的界限（lower =、upper =、uniform()）。
# 不含 Jacobian 的眾數：參數在界限內最佳化，估計值可以停在界限上（gen_bounds() 給 lumos 的 lower、upper）。
# 含 Jacobian 的目標（抽樣用）：換到沒有界限的尺度 z，x = lo + exp(z)、hi - exp(z) 或 lo + (hi - lo) plogis(z)。
# 抽樣就不會碰到界限

# 每個變數一組遮罩；沒有界限的變數不列
unbound_spec <- function(par, lower, upper, outer, meta) {
  at <- 0L
  out <- list()
  for (v in outer) {
    n <- par[[v]]$numel()
    lo <- unname(lower[at + seq_len(n)])
    hi <- unname(upper[at + seq_len(n)])
    at <- at + n
    # log、logit 尺度上的 lower = 0、upper = 1 已經由變換守住
    if (meta[[v]]$kind %in% c("log", "logit")) lo[lo <= log(1.1e-8)] <- -Inf
    if (meta[[v]]$kind == "logit") hi[hi >= -log(1.1e-8)] <- Inf
    if (!any(is.finite(c(lo, hi)))) next
    kind <- ifelse(is.finite(lo), ifelse(is.finite(hi), "both", "low"), ifelse(is.finite(hi), "high", "none"))
    w <- ifelse(kind == "both", hi - lo, 1)
    base <- ifelse(kind %in% c("both", "low"), lo, ifelse(kind == "high", hi, 0))
    out[[v]] <- list(kind = kind, lo = lo, hi = hi, base = tt(base), w = tt(w), none = tt(1 * (kind == "none")),
      e = tt(ifelse(kind == "low", 1, ifelse(kind == "high", -1, 0))), both = tt(1 * (kind == "both")), logw = tt(log(w)))
  }
  out
}
# z -> x，與 log|dx/dz| 的總和
unbound_forward <- function(sp, z) {
  ez <- (z * sp$e$abs())$exp()
  x <- sp$base + sp$none * z + sp$e * ez + sp$both * sp$w * torch::torch_sigmoid(z)
  jac <- (sp$e$abs() * z + sp$both * (sp$logw - torch::nnf_softplus(z) - torch::nnf_softplus(z$neg())))$sum()
  list(x = x, jac = jac)
}
# x -> z。clip：起點往界限內移
unbound_inverse <- function(sp, x, clip = FALSE) {
  z <- x
  for (i in which(!is.na(x) & sp$kind != "none")) {
    lo <- sp$lo[i]
    hi <- sp$hi[i]
    if (clip) {
      m <- if (sp$kind[i] == "both") 0.1 * (hi - lo) else 0.1
      x[i] <- min(max(x[i], lo + m), hi - m)
    }
    z[i] <- switch(sp$kind[i], low = log(x[i] - lo), high = log(hi - x[i]), both = stats::qlogis((x[i] - lo) / (hi - lo)))
  }
  z
}
gen_unbound <- function(gm) {
  outer <- setdiff(names(gm$par), gm$psi)
  sp <- unbound_spec(gm$par, gm$lower, gm$upper, outer, gm$fixed_meta)
  gm$lower[] <- -Inf
  gm$upper[] <- Inf
  if (!length(sp)) return(gm)
  bounded <- function(par) {
    for (v in names(sp)) par[[v]] <- unbound_forward(sp[[v]], par[[v]]$reshape(-1L))$x$reshape(par[[v]]$shape)
    par
  }
  lj0 <- gm$lj
  prior0 <- gm$prior
  stacked0 <- gm$prior_stacked
  nat0 <- gm$transform$to_natural
  unc0 <- gm$transform$to_unconstrained
  wrap <- function(f) {
    force(f)
    function(par, u, dat) f(bounded(par), u, dat)
  }
  gm$lj <- if (is.function(lj0)) wrap(lj0) else if (is.list(lj0)) lapply(lj0, wrap)
  gm$prior <- function(par) {
    out <- prior0(bounded(par))
    for (v in names(sp)) out <- out - unbound_forward(sp[[v]], par[[v]]$reshape(-1L))$jac
    out
  }
  rows0 <- gm$outer_rows
  if (is.function(rows0)) gm$outer_rows <- function(par) rows0(bounded(par))
  # 疊 S 組抽樣點的目標是 S 組的和：界限的 Jacobian 也要算 S 次
  if (is.function(stacked0)) gm$prior_stacked <- function(S) {
    f <- stacked0(S)
    function(par) {
      out <- f(bounded(par))
      for (v in names(sp)) out <- out - unbound_forward(sp[[v]], par[[v]]$reshape(-1L))$jac * S
      out
    }
  }
  gm$transform$to_natural <- function(par) nat0(bounded(par))
  gm$transform$to_unconstrained <- function(fixed) {
    out <- unc0(fixed)
    for (v in intersect(names(out), names(sp))) {
      x <- out[[v]]
      bad <- !is.na(x) & (x <= sp[[v]]$lo | x >= sp[[v]]$hi)
      if (any(bad)) stop(sprintf("jaba: fixed$%s lies outside the bounds of its prior", v), call. = FALSE)
      out[[v]] <- unbound_inverse(sp[[v]], x)
    }
    out
  }
  for (v in names(sp)) {
    x <- as.numeric(gm$par[[v]]$reshape(-1L))
    gm$par[[v]] <- tt(unbound_inverse(sp[[v]], x, clip = TRUE))$reshape(gm$par[[v]]$shape)
  }
  gm$bounded <- bounded
  gm
}

# 正定矩陣的反矩陣，先縮放成對角線是 1：共變量的單位很大時（年份、收入），原來的矩陣看起來像不正定，solve() 也會停下。
# 不正定時 NULL。門檻和 lumos 的 um_flat_tol 相同
pd_inverse <- function(H, tol = 1e-13) {
  H <- 0.5 * (H + t(H))
  d <- diag(H)
  if (!all(is.finite(H)) || any(d <= 0)) return(NULL)
  s <- 1 / sqrt(d)
  e <- eigen(H * outer(s, s), symmetric = TRUE)
  if (min(e$values) <= tol) return(NULL)
  B <- s * e$vectors
  B %*% (t(B) / e$values)
}

# 估計值停在界限上的參數：目標在那裡的梯度不是 0，曲率的反矩陣不是它的變異數。它的 SE 記成 0（固定在界限上），
# 其他參數的共變異數改成以它們為條件的。原來的矩陣留在 records$vcov_free
# V = H^-1 時，條件公式就是拿掉那些參數再求反矩陣。三明治 H^-1 B H^-1 不是：lumos 直接用其餘參數的 H 與 B 算好，
# 界限上的參數在 vcov 裡已經是 0，這裡不再動它
jaba_bound_se <- function(fit, warn = TRUE, caller = "jaba_fit") {
  md <- fit$spec$module
  psi <- fit$spec$psi %||% character()
  th <- setdiff(names(fit$par), psi)
  x <- lumos_pack(fit$par[th])
  lo <- md$lower
  hi <- md$upper
  if (length(lo) != length(x) || length(hi) != length(x)) return(fit)
  free <- !(fit$records$fixed_mask %||% rep(FALSE, length(x)))
  # CVI 的外層解法在步長小於 tol_p 時停：離界限不到這個距離，就分不出是不是在界限上
  # 界限很窄時（每秒的斜率，uniform(-1e-7, 1e-7)）看它的寬度
  tol <- if (identical(fit$spec$psi_method, "cvi")) (fit$spec$cvi$tol_p %||% 5e-4) * pmax(1, abs(x)) else 1e-7 * pmin(pmax(1, abs(x)), hi - lo)
  act <- which(free & ((is.finite(lo) & x <= lo + tol) | (is.finite(hi) & x >= hi - tol)))
  nm <- casewise_labels(md, th, vapply(fit$par, \(t) as.integer(t$numel()), integer(1)))
  k <- length(x)
  V <- fit$vcov
  if (length(act)) {
    sandwich <- identical(fit$records$se_kind, "sandwich")
    if (sandwich) {
      V2 <- V
    } else if (!is.null(V)) {
      keep <- setdiff(seq_len(nrow(V)), act)
      # 已經當成已知的（jaba_cut() 裡估計成 0 的 SD，變異數是 0）不用再以它為條件
      on <- act[diag(V)[act] > 0]
      V2 <- matrix(0, nrow(V), ncol(V), dimnames = dimnames(V))
      if (length(keep)) {
        V2[keep, keep] <- V[keep, keep]
        if (length(on)) V2[keep, keep] <- V[keep, keep] - V[keep, on, drop = FALSE] %*% pd_inverse(V[on, on, drop = FALSE]) %*% V[on, keep, drop = FALSE]
      }
      fit$records$vcov_free <- V
    } else {
      # 只因為界限上的參數而不正定：拿掉它們再試
      H <- fit$hessian
      V2 <- NULL
      i_free <- which(free)
      if (!length(psi) && identical(fit$spec$objective, "mml") && is.matrix(H) && nrow(H) == length(i_free) && all(is.finite(H))) {
        r <- !i_free %in% act
        Vr <- if (any(r)) pd_inverse(H[r, r, drop = FALSE])
        if (!is.null(Vr)) {
          V2 <- matrix(0, k, k)
          V2[i_free[r], i_free[r]] <- Vr
        }
      }
    }
    if (!is.null(V2)) {
      fit$vcov <- V2
      nm_all <- names(fit$se) %||% unlist(lapply(th, \(v) rep(v, fit$par[[v]]$numel())))
      fit$se <- stats::setNames(sqrt(pmax(diag(V2), 0)), nm_all[seq_len(nrow(V2))])
    }
    fit$records$at_bound <- nm[act]
    if (warn) {
      shown <- paste0(paste(sprintf("`%s`", utils::head(nm[act], 6L)), collapse = ", "), if (length(act) > 6L) sprintf(" and %d more", length(act) - 6L))
      # 完全沒有標準誤時（lumos 另外說了原因）不提其他參數的標準誤
      warning(sprintf("%s: the estimate of %s lies on a bound of its prior. %sFor intervals sample the posterior with jaba_draws()", caller, shown,
        if (is.null(fit$vcov)) "" else "It has no standard error (shown as 0), and the other standard errors take it as fixed there. "), call. = FALSE)
    }
  }
  if (!is.null(fit$vcov)) {
    s <- sqrt(pmax(diag(fit$vcov)[seq_len(k)], 0)) * stats::qnorm(0.975)
    near <- setdiff(which(free & ((is.finite(lo) & x - s < lo) | (is.finite(hi) & x + s > hi))), act)
    if (length(near)) fit$records$near_bound <- nm[near]
  }
  fit
}
