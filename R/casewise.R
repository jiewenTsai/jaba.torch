# 每個單位的對數概似、score 與 IPC；score-based 檢定、IPC 迴歸與 DIF 樹（E30、D17）
# 做法同 jaba.rtmb 的 jaba_casewise()：在估計值解出每個單位潛在變項的眾數與曲率，適應性 Gauss-Hermite 節點
# 固定在那裡，每個單位的邊際對數概似對外層參數的 Jacobian 用前向 AD 一次求出（lumos_jacfwd）

#' Per-unit log-likelihoods, scores and individual parameter contributions
#'
#' For a maximum likelihood or MAP fit of [jaba_fit()] whose units are independent given the
#' parameters (latent variables integrated with `quadrature()`; `laplace()` layers and crossed or higher-level latent variables are not supported), `jaba_casewise()`
#' returns each unit's marginal log-likelihood \eqn{\ell_i}, its scores \eqn{s_i = \partial
#' \ell_i / \partial\beta} on the unconstrained scale of the fit (`names(fit$par)`), the
#' individual parameter contributions and the posterior means and SDs of the latent variables.
#'
#' The latent variables are integrated by adaptive Gauss-Hermite quadrature at each unit's mode,
#' with `points` per dimension, whatever the fit used.
#'
#' **MAP fits.** At a MAP estimate the scores do not sum to zero but to minus the gradient of the
#' log prior. The centred scores \eqn{\tilde s_i = s_i - \bar s} (Debelak, Pawel, Strobl &
#' Merkle, 2022), which equal \eqn{s_i} plus each unit's share of the prior gradient, are used
#' by [jaba_score_test()], [jaba_ipcr()] and [jaba_dif_tree()]. For a maximum likelihood fit
#' (`method = "mml"`) they are the scores themselves, unless some observations belong to no unit.
#'
#' **Observations that belong to no unit**, such as `z ~ normal(m, 1)` with an `m` that the units read too. They
#' are not in `loglik`. Their scores are in `scores_outside`, one row for each observation. The scores of the units
#' then do not sum to zero, so the scores are centred.
#'
#' @param fit A fit of [jaba_fit()] with `method = "map"` or `"mml"`.
#' @param points Gauss-Hermite points per latent dimension; `NULL` uses 21, 11, 7 and 5 for 1,
#'   2, 3 and more dimensions.
#' @param chunk Units per block (memory).
#' @return A list: `loglik` (per unit), `loglik_total`, `loglik_fit` (minus the objective of the
#'   fit when it has no prior), `scores`, `scores_centred` (units x parameters), `scores_outside`
#'   (observations that belong to no unit x parameters, or `NULL`), `ipc`
#'   (\eqn{\hat\beta + n H^{-1}\tilde s_i}, with \eqn{H} the Hessian of the objective; `NULL`
#'   without it), `eap` and `post_sd` (units x latent dimensions), `points`, `bayes`.
#' @references Debelak, R., Pawel, S., Strobl, C., & Merkle, E. C. (2022). Score-based
#'   measurement invariance checks for Bayesian maximum-a-posteriori estimates in item response
#'   theory. *British Journal of Mathematical and Statistical Psychology, 75*(3), 728-752.
#'   \doi{10.1111/bmsp.12275}
#' @export
jaba_casewise <- function(fit, points = NULL, chunk = 4096L) {
  mod <- casewise_module(fit)
  d <- mod$d
  points <- as.integer(points %||% c(21L, 11L, 7L, 5L)[min(d, 4L)])
  par <- lapply(fit$par, \(t) t$detach())
  nm <- names(par)
  shp <- lapply(par, \(t) t$shape)
  len <- vapply(par, \(t) as.integer(t$numel()), 1L)
  unflat <- function(v) {
    out <- list()
    o <- 0L
    for (k in nm) {
      out[[k]] <- v[(o + 1L):(o + len[[k]])]$reshape(shp[[k]])
      o <- o + len[[k]]
    }
    out
  }
  pv <- torch::torch_cat(lapply(par, \(t) t$reshape(-1)))
  gq <- lumos::lumos_ghq_nd(d, points)
  dt <- pv$dtype
  z <- torch_tensor(gq$nodes, dtype = dt)$clone()   # d = 1: an n x 1 matrix is borrowed, not copied
  lw <- torch_tensor(log(gq$weights) + 0.5 * rowSums(gq$nodes^2) + 0.5 * d * log(2 * pi), dtype = dt)
  n <- as.integer(mod$n_unit)
  blocks <- split(seq_len(n), ceiling(seq_len(n) / max(1L, as.integer(chunk))))
  res <- lapply(blocks, function(idx) {
    dat <- lapply(mod$data, \(t) t[idx, ..])
    lj1 <- function(u) mod$lj(par, u$unsqueeze(2), dat)$squeeze(2)
    hfun <- casewise_unit_hessian(\(x) lj1(x)$sum())
    u0 <- casewise_start(mod, par, dat, z, length(idx), d, dt)
    u <- casewise_modes(lj1, hfun, length(idx), d, dt, u0 = u0)
    Hm <- -hfun(u)
    bad <- as.logical(torch::linalg_cholesky_ex(Hm)[[2]]$ne(0)$cpu())
    if (any(bad)) {
      stop(sprintf("jaba_casewise: for %d of %d units the mode found is not a maximum of the log density", sum(bad), length(bad)),
        call. = FALSE)
    }
    L <- torch::linalg_cholesky(torch::linalg_inv(Hm))
    x <- u$unsqueeze(2) + torch::torch_einsum("nij,qj->nqi", list(L, z))
    ldet <- torch::torch_logdet(L)
    lv <- function(v) torch::torch_logsumexp(mod$lj(unflat(v), x, dat) + lw, dim = 2) + ldet
    S <- casewise_jacobian(lv, pv)
    torch::with_no_grad({
      lq <- mod$lj(par, x, dat) + lw
      w <- torch::nnf_softmax(lq, dim = 2)$unsqueeze(3)
      m1 <- (w * x)$sum(2)
      m2 <- (w * (x - m1$unsqueeze(2))$square())$sum(2)   # 中心化的二階動差（|平均| 遠大於 SD 時不相消）
    })
    list(loglik = as.numeric(lv(pv)), scores = as.matrix(S), eap = as.matrix(m1),
      post_sd = sqrt(pmax(as.matrix(m2), 0)))
  })
  lab <- casewise_labels(mod, nm, len)
  S <- do.call(rbind, lapply(res, `[[`, "scores"))
  colnames(S) <- lab
  loglik <- unlist(lapply(res, `[[`, "loglik"), use.names = FALSE)
  bayes <- isTRUE(mod$bayes)
  # 不屬於任何單位的資料列也提供分數：單位的分數加起來就不是 0，檢定用置中的
  So <- if (is.function(mod$outer_rows)) {
    as.matrix(casewise_jacobian(\(v) mod$outer_rows(unflat(v)), pv))
  }
  if (!is.null(So)) dimnames(So) <- list(mod$outer_rows_of, lab)
  Sc <- if (bayes || !is.null(So)) sweep(S, 2, colMeans(S)) else S
  H <- fit$hessian
  ipc <- NULL
  if (!is.null(H) && all(dim(H) == ncol(S)) && all(is.finite(H))) {
    Hi <- pd_inverse(H)
    if (!is.null(Hi)) ipc <- sweep(n * Sc %*% Hi, 2, as.numeric(pv), `+`)
    if (!is.null(ipc)) colnames(ipc) <- lab
  }
  list(loglik = loglik, loglik_total = sum(loglik), loglik_fit = if (!bayes) -fit$value else NA_real_,
    scores = S, scores_centred = Sc, scores_outside = So, ipc = ipc,
    eap = do.call(rbind, lapply(res, `[[`, "eap")), post_sd = do.call(rbind, lapply(res, `[[`, "post_sd")),
    points = points, bayes = bayes)
}

# 只接受單位彼此獨立、潛在變項連續的 SEAD 擬合
casewise_module <- function(fit) {
  if (!inherits(fit, "lumos_fit")) stop("jaba_casewise: `fit` must be a fit of jaba_fit()", call. = FALSE)
  sp <- fit$spec
  if (!identical(sp$embedding, "solved") || !identical(sp$objective, "mml")) {
    stop("jaba_casewise: needs a fit with method = \"map\" or \"mml\"", call. = FALSE)
  }
  mod <- sp$module
  if (length(mod$psi)) {
    stop("jaba_casewise: the units are not independent given the parameters (crossed or higher-level latent variables)",
      call. = FALSE)
  }
  if (!is.numeric(mod$d) || mod$d < 1L) stop("jaba_casewise: the model has no latent variable per unit", call. = FALSE)
  if (!is.function(mod$lj)) stop("jaba_casewise: the module has no per-unit log density", call. = FALSE)
  if (!is.null(mod$unit_held) && any(rowSums(mod$unit_held$free) == 0)) {
    stop("jaba_casewise: fix() holds the latent variable of some units, and this engine computes no scores for them. ",
      "Fit the model without fix(), or without these units", call. = FALSE)
  }
  mod
}

# 未受限向量每個元素的標籤。一個變數要估計的元素（種類是 "outer"，fix() 固定的不是）和它的未受限元素一樣多時用
# 模組的自然尺度名稱（a[3]、b[item08]），否則（lkj_corr、dirichlet）照順序編號
casewise_labels <- function(mod, nm, len) {
  lab <- mod$transform$names[mod$transform$kinds == "outer"]
  of <- sub("\\[.*", "", lab)
  unlist(lapply(nm, \(k) {
    own <- lab[of == k]
    if (length(own) == len[[k]]) own else if (len[[k]] == 1L) k else sprintf("%s[%d]", k, seq_len(len[[k]]))
  }), use.names = FALSE)
}

# fix() 固定了元素的模式：lumos 的結果用使用者的元素編號（Hessian 的列名），ψ 層固定的元素沒有不確定性
jaba_held_fit <- function(fit, gm) {
  if (!is.list(gm) || !length(gm$held_notes)) return(fit)
  psi <- gm$psi %||% character()
  th <- setdiff(names(fit$par), psi)
  len <- vapply(fit$par, \(t) as.integer(t$numel()), integer(1))
  lab <- casewise_labels(gm, th, len)
  free <- !(fit$records$fixed_mask %||% rep(FALSE, length(lab)))
  if (!is.null(fit$hessian) && nrow(fit$hessian) == sum(free)) {
    if (length(fit$records$raw_units)) fit$records$raw_units <- lab[free][match(fit$records$raw_units, rownames(fit$hessian))]
    dimnames(fit$hessian) <- list(lab[free], lab[free])
  }
  if (length(fit$records$fixed)) fit$records$fixed <- lab[!free]
  fit$units <- jaba_held_units(fit$units, gm$unit_held)
  class(fit) <- unique(c("jaba_held_fit", class(fit)))
  at <- jaba_held_psi(gm, len)
  if (!length(at)) return(fit)
  if (length(fit$records$cvi$psi_sd)) fit$records$cvi$psi_sd[at] <- 0
  k <- sum(len[th])
  if (!is.null(fit$vcov) && nrow(fit$vcov) > k) {
    fit$vcov[k + at, ] <- 0
    fit$vcov[, k + at] <- 0
    if (length(fit$se) == nrow(fit$vcov)) fit$se[k + at] <- 0
  }
  fit
}
#' @export
nobs.jaba_held_fit <- function(object, type = c("auto", "units", "rows"), ...) {
  n <- object$spec$module$n_held
  if (match.arg(type) == "auto" && length(n) && n > 0L) n else NextMethod()
}
# 單位層的結果（每個單位一列）放回變數的位置：固定的元素是固定值，SD 0
jaba_held_units <- function(units, at) {
  if (is.null(units) || is.null(at)) return(units)
  place <- function(x, fill) {
    x <- if (inherits(x, "torch_tensor")) as.matrix(x$cpu()) else as.matrix(x)
    out <- fill
    out[at$free] <- x[at$cell]
    out
  }
  zero <- 0 * at$value
  for (nm in intersect(names(units), c("mean", "sd", "sd_plugin"))) {
    was <- inherits(units[[nm]], "torch_tensor")
    out <- place(units[[nm]], if (nm == "mean") at$value else zero)
    units[[nm]] <- if (was) tt(out) else out
  }
  if (is.array(units$draws)) {
    dr <- aperm(array(at$value, c(dim(at$value), dim(units$draws)[1L])), c(3L, 1L, 2L))
    cell <- which(at$free, arr.ind = TRUE)
    for (i in seq_len(nrow(cell))) dr[, cell[i, 1L], cell[i, 2L]] <- units$draws[, at$cell[i, 1L], at$cell[i, 2L]]
    units$draws <- dr
  }
  if (!is.null(units$accept)) {
    a <- rep(NA_real_, nrow(at$value))
    a[row(at$value)[at$free]] <- units$accept[at$cell[, 1L]]
    units$accept <- a
  }
  units
}
# lumos_draws() 的結果：單位照位置，ψ 層固定的元素是固定值
jaba_held_draws <- function(out, fit) {
  gm <- fit$spec$module
  if (!is.list(gm) || !length(gm$held_notes) || is.null(out$units)) return(out)
  out$units <- jaba_held_units(out$units, gm$unit_held)
  at <- jaba_held_psi(gm, vapply(fit$par, \(t) as.integer(t$numel()), integer(1)))
  if (length(at) && !is.null(out$units$psi_draws)) {
    x <- unlist(lapply(fit$par[gm$psi], as.numeric), use.names = FALSE)[at]
    out$units$psi_draws[, at] <- rep(x, each = nrow(out$units$psi_draws))
    out$units$psi_mean[at] <- x
    out$units$psi_sd[at] <- 0
  }
  out
}
# jaba_profile() 的參數：有固定元素的變數，lumos 只看自由的元素。位置與名稱照整個變數
jaba_held_index <- function(fit, par, index) {
  md <- fit$spec$module
  if (!is.list(md) || !is.character(par) || length(par) != 1L) return(NULL)
  base <- if (par %in% names(md$fixed_meta)) par else sub("\\[.*$", "", par)
  h <- md$fixed_meta[[base]]$held
  if (is.null(h) || !md$fixed_meta[[base]]$kind %in% c("identity", "log", "logit")) return(NULL)
  lab <- md$transform$names[sub("\\[.*", "", md$transform$names) == base]
  if (!identical(par, base)) index <- if (par %in% lab) match(par, lab) else as.integer(sub("^.+\\[([0-9]+)\\]$", "\\1", par))
  if (length(index) != 1L || is.na(index) || index < 1L || index > length(h)) {
    stop(sprintf("jaba_profile: `%s` has %d elements; `index` is a position in it", base, length(h)), call. = FALSE)
  }
  if (!is.na(h[index])) stop(sprintf("jaba_profile: `%s` is held by fix(), so it has no profile", lab[index]), call. = FALSE)
  free <- which(is.na(h))
  nat0 <- md$transform$to_natural
  it <- tl(free)
  fit$spec$module$transform$to_natural <- function(par) {
    out <- nat0(par)
    out[[base]] <- out[[base]]$reshape(-1L)$index_select(1L, it)
    out
  }
  list(fit = fit, par = base, index = match(index, free), label = lab[index])
}
# ψ 層固定的元素在 ψ 向量裡的位置
jaba_held_psi <- function(gm, len) {
  psi <- gm$psi %||% character()
  off <- cumsum(c(0L, len[psi]))
  as.integer(unlist(lapply(seq_along(psi), \(i) if (length(h <- gm$psi_held[[psi[i]]])) off[i] + h)))
}

# 起點：0 和標準常態求積節點裡對數密度最高的一點（多峰的單位，例如 3PL，從 0 出發可能停在錯的峰或鞍點）
casewise_start <- function(mod, par, dat, z, n, d, dt) {
  torch::with_no_grad({
    pts <- torch::torch_cat(list(torch::torch_zeros(1, d, dtype = dt), z), dim = 1L)
    x <- pts$unsqueeze(1)$expand(c(n, pts$size(1), d))
    lq <- mod$lj(par, x, dat)
    lq <- torch::torch_where(torch::torch_isfinite(lq), lq, torch::torch_full_like(lq, -Inf))
    k <- lq$argmax(dim = 2)
    pts[k, ]$reshape(c(n, d))
  })
}

# 每個單位的眾數：Newton 法。-H 不正定（離開凹區）時用特徵值絕對值修正方向；步長減半到每個單位的對數密度不降，
# 減半 30 次仍不行的單位這一步不動
casewise_modes <- function(lj1, hfun, n, d, dt, maxit = 50L, tol = 1e-9, u0 = NULL) {
  u <- if (is.null(u0)) torch::torch_zeros(n, d, dtype = dt) else u0$detach()
  f0 <- torch::with_no_grad(lj1(u))
  for (it in seq_len(maxit)) {
    ur <- u$detach()$requires_grad_(TRUE)
    g <- torch::autograd_grad(lj1(ur)$sum(), ur)[[1]]
    Hn <- -hfun(u)
    Hn <- 0.5 * (Hn + Hn$transpose(2, 3))
    eg <- torch::linalg_eigh(Hn)
    lam <- eg[[1]]$abs()$clamp(min = 1e-6)
    V <- eg[[2]]
    step <- torch::torch_matmul(V, torch::torch_matmul(V$transpose(2, 3), g$unsqueeze(3)) / lam$unsqueeze(3))$squeeze(3)
    t <- torch::torch_ones(n, 1, dtype = dt)
    for (h in 1:30) {
      un <- u + t * step
      fn <- torch::with_no_grad(lj1(un))
      bad <- (fn < f0 - 1e-12) | !torch::torch_isfinite(fn)
      if (!as.logical(bad$any())) break
      t <- torch::torch_where(bad$unsqueeze(2), t / 2, t)
    }
    if (as.logical(bad$any())) {
      t <- torch::torch_where(bad$unsqueeze(2), torch::torch_zeros_like(t), t)
      un <- u + t * step
      fn <- torch::torch_where(bad, f0, fn)
    }
    u <- un$detach()
    f0 <- fn
    if (as.numeric((t * step)$abs()$max()) < tol) break
  }
  if (!as.logical(torch::torch_isfinite(u)$all())) stop("jaba_casewise: a unit has no finite mode", call. = FALSE)
  u
}

#' Score-based tests of parameter invariance
#'
#' Tests whether the parameters of a [jaba_fit()] fit change along a unit-level moderator (DIF,
#' measurement invariance): the unit scores ([jaba_casewise()], centred for a MAP fit) are ordered
#' by the moderator, decorrelated with their pooled covariance and cumulated, and the process is
#' compared with a Brownian bridge (Merkle & Zeileis, 2013; for MAP, Debelak et al., 2022).
#'
#' @param fit A fit of [jaba_fit()] (see [jaba_casewise()]).
#' @param moderator One value per unit: numeric, factor or ordered factor.
#' @param parameters `NULL` (all) or a regular expression on, or indices of, the parameter labels.
#' @param test `"auto"`: double maximum (`"DM"`) for a numeric moderator, `"maxLMo"` for an
#'   ordered factor, the Lagrange multiplier test (`"LM"`) for a factor; or one of `"DM"`,
#'   `"CvM"`, `"maxLM"`, `"LM"`, `"maxLMo"`.
#' @param by_item Also test the parameters of each item (labels with the same last index, such
#'   as `a[3]` and `b[3]`) separately.
#' @param casewise Optional result of [jaba_casewise()].
#' @return A data frame: `parameters`, `test`, `statistic`, `p_value` (and `p_holm` with
#'   `by_item = TRUE`).
#' @references Merkle, E. C., & Zeileis, A. (2013). Tests of measurement invariance without
#'   subgroups: A generalization of classical methods. *Psychometrika, 78*, 59-82.
#' @export
jaba_score_test <- function(fit, moderator, parameters = NULL, test = "auto", by_item = FALSE, casewise = NULL) {
  if (!requireNamespace("strucchange", quietly = TRUE)) stop("jaba_score_test() needs the 'strucchange' package", call. = FALSE)
  cw <- casewise %||% jaba_casewise(fit)
  S <- cw$scores_centred
  if (length(moderator) != nrow(S)) {
    stop(sprintf("jaba_score_test: `moderator` has %d values, the model has %d units", length(moderator), nrow(S)), call. = FALSE)
  }
  if (anyNA(moderator)) stop("jaba_score_test: `moderator` has missing values", call. = FALSE)
  if (is.character(moderator) || is.logical(moderator)) moderator <- factor(moderator)
  cols <- casewise_columns(parameters, colnames(S))
  test <- if (identical(test, "auto")) {
    if (is.ordered(moderator)) "maxLMo" else if (is.factor(moderator)) "LM" else "DM"
  } else {
    match.arg(test, c("DM", "CvM", "maxLM", "LM", "maxLMo"))
  }
  one <- function(j) {
    r <- casewise_bb(S, moderator, test, j)
    data.frame(parameters = paste(colnames(S)[j], collapse = " "), test = test, statistic = r[[1]], p_value = r[[2]])
  }
  out <- one(cols)
  if (isTRUE(by_item)) {
    item <- sub("^.*[[,]\\s*([0-9]+)\\]$", "\\1", colnames(S)[cols])
    has <- grepl("\\]$", colnames(S)[cols])
    groups <- split(cols[has], factor(item[has], levels = unique(item[has])))
    it <- do.call(rbind, lapply(groups, one))
    it$p_holm <- stats::p.adjust(it$p_value, "holm")
    out$p_holm <- NA_real_
    out <- rbind(out, it)
  }
  rownames(out) <- NULL
  out
}

casewise_bb <- function(S, z, test, parm) {
  obj <- structure(list(S = S), class = "jaba_scores")
  gp <- strucchange::gefp(obj, fit = NULL, scores = function(x, ...) x$S, order.by = z, parm = parm, sandwich = FALSE)
  fun <- switch(test,
    DM = strucchange::maxBB,
    CvM = strucchange::meanL2BB,
    maxLM = strucchange::supLM(0.1),
    LM = strucchange::catL2BB(gp),
    maxLMo = strucchange::ordL2BB(gp)
  )
  r <- suppressWarnings(strucchange::sctest(gp, functional = fun))
  c(unname(r$statistic), unname(r$p.value))
}

#' @export
coef.jaba_scores <- function(object, ...) stats::setNames(rep(0, ncol(object$S)), colnames(object$S))

casewise_columns <- function(parameters, labels) {
  if (is.null(parameters)) return(seq_along(labels))
  if (is.numeric(parameters)) return(as.integer(parameters))
  j <- which(labels %in% parameters)
  if (!length(j)) j <- grep(paste(parameters, collapse = "|"), labels)
  if (!length(j)) stop("no parameter matches `parameters`; the labels are ", paste(labels, collapse = ", "), call. = FALSE)
  j
}

#' Individual parameter contribution regression
#'
#' Each unit's contribution to the estimates ([jaba_casewise()], `ipc`) regressed on unit
#' covariates (Arnold, Oberski, Brandmaier & Voelkle, 2020): a slope that differs from zero says
#' the parameter varies with that covariate. The parameters are on the unconstrained scale of
#' the fit. IPCs are a one-step linearization, so the slopes are attenuated towards zero.
#'
#' @param fit A fit of [jaba_fit()] (see [jaba_casewise()]).
#' @param covariates A data frame (or vector) with one row per unit.
#' @param parameters `NULL` (all) or a regular expression on, or indices of, the parameter labels.
#' @param se `"model"`: ordinary least squares standard errors; `"HC3"`: heteroskedasticity-consistent.
#' @param casewise Optional result of [jaba_casewise()].
#' @return A data frame with one row per parameter and term: `estimate`, `se`, `statistic`, `p_value`.
#' @references Arnold, M., Oberski, D. L., Brandmaier, A. M., & Voelkle, M. C. (2020).
#'   Identifying heterogeneity in dynamic panel models with individual parameter contribution
#'   regression. *Structural Equation Modeling, 27*, 613-628. \doi{10.1080/10705511.2019.1667240}
#' @export
jaba_ipcr <- function(fit, covariates, parameters = NULL, se = c("model", "HC3"), casewise = NULL) {
  se <- match.arg(se)
  cw <- casewise %||% jaba_casewise(fit)
  ipc <- cw$ipc
  if (is.null(ipc)) stop("jaba_ipcr: the fit has no Hessian; refit with se = TRUE", call. = FALSE)
  covariates <- as.data.frame(covariates)
  if (nrow(covariates) != nrow(ipc)) {
    stop(sprintf("jaba_ipcr: `covariates` has %d rows, the model has %d units", nrow(covariates), nrow(ipc)), call. = FALSE)
  }
  cols <- casewise_columns(parameters, colnames(ipc))
  out <- lapply(cols, \(j) {
    d <- covariates
    d$.ipc <- ipc[, j]
    m <- stats::lm(.ipc ~ ., data = d)
    co <- summary(m)$coefficients
    if (se == "HC3") {
      # 共線的欄位 lm 已經估成 NA：拿掉。槓桿值 1 的單位殘差恆為 0，貢獻記 0（不是 0 / 0）
      X <- stats::model.matrix(m)[, !is.na(stats::coef(m)), drop = FALSE]
      h <- stats::hatvalues(m)
      r <- stats::residuals(m)
      r3 <- ifelse(h >= 1 - 1e-10, 0, r / (1 - h))
      XtXi <- solve(crossprod(X))
      V <- XtXi %*% crossprod(X * r3) %*% XtXi
      co[, 2] <- sqrt(diag(V))[rownames(co)]
      co[, 3] <- co[, 1] / co[, 2]
      co[, 4] <- 2 * stats::pt(abs(co[, 3]), m$df.residual, lower.tail = FALSE)
    }
    data.frame(parameter = colnames(ipc)[j], term = rownames(co), estimate = co[, 1], se = co[, 2],
      statistic = co[, 3], p_value = co[, 4], row.names = NULL)
  })
  do.call(rbind, out)
}

#' DIF trees: model-based recursive partitioning of a jaba fit
#'
#' Splits the units by the partitioning variables whose score-based test ([jaba_score_test()])
#' is significant, refitting the model in each node (`partykit::mob()`), as `psychotree::raschtree()`
#' and the DIF trees of Strobl, Kopf and Zeileis (2015) do. Each node is fitted with the method of
#' `fit` (MAP by default, with centred scores).
#'
#' **Impact.** Groups that differ in ability are not DIF, but in a model with `theta ~ normal(0, 1)` a
#' difference in the mean of `theta` moves every difficulty, and the tests report it as DIF. With
#' `impact = TRUE` the mean of the latent variable is regressed on the partitioning variables
#' (`theta ~ normal(z * gamma, 1)`): one coefficient per level of a factor or quantile group but the first, one
#' slope for a variable kept numeric. The regression is estimated again in every node, with the coefficients
#' that a node cannot tell apart (for example of a variable that is constant there) set to 0. Only the mean is
#' adjusted, not the variance: groups that differ much in spread can still split a tree without DIF. The tests
#' along an adjusted variable are somewhat conservative. The model is refitted once for the root. This needs univariate `normal()`
#' `quadrature()` latent variables; for others write the regression into the model and leave its coefficients out
#' with `parameters`.
#'
#' @param fit A fit of [jaba_fit()] (see [jaba_casewise()]).
#' @param partition A data frame of unit-level partitioning variables (one row per unit).
#' @param parameters Parameters whose invariance is tested: `NULL` (all) or a regular expression.
#' @param impact `TRUE`: adjust for differences in the latent mean along all partitioning variables; or the names of
#'   some of them; `FALSE`: no adjustment. See **Impact**.
#' @param nbins Numeric partitioning variables are cut into `nbins` quantile groups (an ordered
#'   factor): the candidate split points drop from n - 1 to `nbins` - 1. `NULL` keeps them numeric.
#' @param ordinal Test for ordered factors (including the binned numeric variables), passed to
#'   [partykit::mob_control()]: `"max"` (default, the maxLMo test, sensitive to a step change)
#'   and `"L2"` use the order of the levels, `"chisq"`
#'   treats them as unordered (its degrees of freedom grow with the number of levels times the
#'   number of parameters, which costs power).
#' @param alpha,minsize,maxdepth See [partykit::mob_control()]; `minsize` defaults to 10 times
#'   the number of parameters.
#' @param points,threads Passed to [jaba_casewise()] and the node fits.
#' @return A `modelparty` object (partykit).
#' @export
jaba_dif_tree <- function(fit, partition, parameters = NULL, impact = TRUE, nbins = 10L, ordinal = c("max", "L2", "chisq"),
                          alpha = 0.05, minsize = NULL, maxdepth = Inf, points = NULL, threads = 1L) {
  ordinal <- match.arg(ordinal)
  if (!requireNamespace("partykit", quietly = TRUE)) stop("jaba_dif_tree() needs the 'partykit' package", call. = FALSE)
  mod <- casewise_module(fit)
  n <- as.integer(mod$n_unit)
  partition <- as.data.frame(partition)
  if (nrow(partition) != n) {
    stop(sprintf("jaba_dif_tree: `partition` has %d rows, the model has %d units", nrow(partition), n), call. = FALSE)
  }
  if (!is.null(nbins)) {
    for (v in names(partition)) if (is.numeric(partition[[v]])) {
      br <- unique(stats::quantile(partition[[v]], seq(0, 1, length.out = nbins + 1L), names = FALSE))
      partition[[v]] <- cut(partition[[v]], br, include.lowest = TRUE, ordered_result = TRUE, dig.lab = 3)
    }
  }
  method <- if (isTRUE(mod$bayes)) "map" else "mml"
  Z <- NULL
  vars <- if (isTRUE(impact)) names(partition) else if (is.character(impact)) impact
  if (length(vars)) {
    if (!all(vars %in% names(partition))) stop("jaba_dif_tree: `impact` names a variable that is not in `partition`", call. = FALSE)
    Z <- casewise_impact_design(partition[vars])
    fit <- casewise_impact_fit(fit, Z, method, threads)
    mod <- casewise_module(fit)
  }
  lab <- casewise_labels(mod, names(fit$par), vapply(fit$par, \(t) as.integer(t$numel()), 1L))
  cols <- setdiff(casewise_columns(parameters, lab), which(startsWith(lab, "jaba_impact_")))
  fit_node <- function(y, x, start = NULL, weights = NULL, offset = NULL, ..., estfun = FALSE, object = FALSE) {
    idx <- as.integer(y)
    f <- if (length(idx) == n && identical(idx, seq_len(n))) fit else casewise_refit(fit, idx, method, threads, Z)
    cw <- if (estfun) jaba_casewise(f, points = points)
    pv <- unlist(lapply(f$par, as.numeric))
    names(pv) <- lab
    list(coefficients = pv[cols], objfun = f$value, estfun = if (estfun) cw$scores_centred[, cols, drop = FALSE],
      object = if (object) f)
  }
  d <- partition
  d$.unit <- seq_len(n)
  fml <- stats::as.formula(paste(".unit ~ 1 |", paste(sprintf("`%s`", names(partition)), collapse = " + ")))
  ctrl <- partykit::mob_control(alpha = alpha, minsize = minsize %||% (10L * length(cols)), maxdepth = maxdepth,
    ordinal = ordinal)
  partykit::mob(fml, data = d, fit = fit_node, control = ctrl)
}

# 潛在平均迴歸的設計矩陣 [單位, 係數]：因子（含分箱後的數值變數）用虛擬變數，數值變數標準化後一欄
casewise_impact_design <- function(x) {
  cols <- lapply(names(x), \(v) {
    u <- x[[v]]
    if (is.numeric(u)) {
      s <- stats::sd(u)
      return(matrix(if (is.finite(s) && s > 0) (u - mean(u)) / s else 0, dimnames = list(NULL, v)))
    }
    u <- droplevels(factor(u, ordered = FALSE))
    if (nlevels(u) < 2L) return(NULL)
    m <- outer(as.integer(u), seq_len(nlevels(u))[-1L], `==`) * 1
    colnames(m) <- paste0(v, "=", levels(u)[-1L])
    m
  })
  Z <- do.call(cbind, cols)
  if (is.null(Z)) return(NULL)
  if (anyNA(Z)) stop("jaba_dif_tree: `impact` needs partitioning variables without missing values", call. = FALSE)
  Z
}

# 在模式的語法上把每個 theta ~ normal(m, s) |> quadrature() 改成 theta ~ normal(m + g1 * z1 + ..., s)。
# 引擎不必知道 impact：係數就是一般的外層參數
casewise_impact_model <- function(model, k) {
  why <- paste("jaba_dif_tree: `impact` needs univariate normal() latent variables with quadrature(); write the latent",
    "regression into the model, or use impact = FALSE")
  st <- as.list(model$expr)
  priors <- list()
  n_lat <- 0L
  into <- function(r, add) {   # r：可能包著 quadrature()、fix() 等的分配呼叫
    if (is.call(r) && is.name(r[[1L]]) && !is.null(jaba.ir::dsl_dists[[as.character(r[[1L]])]])) {
      if (!identical(r[[1L]], as.name("normal")) || length(r) < 3L) stop(why, call. = FALSE)
      nm <- names(r) %||% rep("", length(r))
      i <- if ("mu" %in% nm) match("mu", nm) else if ("mean" %in% nm) match("mean", nm) else which(nm == "")[2L]
      r[[i]] <- call("+", r[[i]], add)
      return(r)
    }
    r[[2L]] <- into(r[[2L]], add)
    r
  }
  for (j in seq_along(st)) {
    s <- st[[j]]
    if (!is.call(s) || !identical(s[[1L]], as.name("~")) || !is.name(s[[2L]])) next
    how <- jaba_unpipe(s[[3L]])$how
    if (!identical(how, "quadrature")) next
    n_lat <- n_lat + 1L
    g <- sprintf("jaba_impact_%d_%d", n_lat, seq_len(k))
    add <- Reduce(\(a, b) call("+", a, b), Map(\(a, z) call("*", as.name(a), as.name(z)), g, sprintf("jaba_impact_z%d", seq_len(k))))
    s[[3L]] <- into(s[[3L]], call("(", add))
    st[[j]] <- s
    priors <- c(priors, lapply(g, \(a) call("~", as.name(a), quote(normal(0, 5)))))
  }
  if (n_lat == 0L) stop(why, call. = FALSE)
  model$expr <- as.call(c(st[1L], priors, st[-1L]))
  model
}

casewise_impact_fit <- function(fit, Z, method, threads) {
  jc <- fit$jaba_call
  if (is.null(Z)) return(fit)
  if (is.null(jc) || !inherits(jc$model, "jaba_dsl")) {
    stop("jaba_dif_tree: `impact` needs a fit of a jaba_model(); write the latent regression into the model, or use impact = FALSE",
      call. = FALSE)
  }
  zs <- stats::setNames(lapply(seq_len(ncol(Z)), \(j) Z[, j]), sprintf("jaba_impact_z%d", seq_len(ncol(Z))))
  args <- c(list(casewise_impact_model(jc$model, ncol(Z)), c(as.list(jc$data), zs), method = method, se = FALSE, checks = FALSE,
    threads = threads, points = jc$points, seed = jc$seed %||% 1L, maxit = jc$maxit %||% 500L, inits = jc$inits %||% list(),
    coords = jc$coords, fixed = jc$fixed), if (method == "map") jc$map)
  suppressWarnings(suppressMessages(do.call(jaba_fit, args)))
}

# 同一個模組、只取部分單位重新擬合（模組的資料張量一個單位一列；先驗與單位數無關）
# Z：impact 的設計矩陣。節點裡分不出來的欄（常數，或和其他欄共線）係數固定在 0
casewise_refit <- function(fit, idx, method, threads, Z = NULL) {
  mod <- fit$spec$module
  sub <- mod
  sub$data <- lapply(mod$data, \(t) t[idx, ..])
  sub$n_unit <- length(idx)
  jc <- fit$jaba_call %||% list()
  fixed <- jc$fixed
  if (!is.null(Z)) {
    q <- qr(cbind(1, Z[idx, , drop = FALSE]))
    out <- q$pivot[-seq_len(q$rank)] - 1L
    nm <- names(fit$par)
    drop <- nm[startsWith(nm, "jaba_impact_") & sub("^.*_", "", nm) %in% as.character(out)]
    fixed <- c(fixed, stats::setNames(rep(list(0), length(drop)), drop))
  }
  suppressWarnings(suppressMessages(jaba_fit(sub, fixed = if (length(fixed)) fixed, method = method, se = FALSE, checks = FALSE, threads = threads,
    points = jc$points, seed = jc$seed %||% 1L, maxit = jc$maxit %||% 500L)))
}

# 兩個導數：有 C++ 引擎時用 lumos 的批次版本，沒有引擎時（Windows）用 R torch 的反向 AD，一次一個方向，值相同但較慢
casewise_unit_hessian <- function(fsum, engine = lumos::lumos_ad_available()) {
  if (engine) return(lumos::lumos_unit_hessian(fsum))
  function(X) {
    torch::with_enable_grad({
      Xr <- X$detach()$requires_grad_(TRUE)
      g <- torch::autograd_grad(fsum(Xr), Xr, create_graph = TRUE)[[1]]
      h <- lapply(seq_len(X$size(2)), \(j) torch::autograd_grad(g[, j]$sum(), Xr, retain_graph = TRUE)[[1]])
    })
    torch::torch_stack(h, dim = 2L)$detach()
  }
}

# fn：向量 v（長 q）→ 每個單位一個值（長 n）。回傳 n x q。w 是假想的權重：g = J'w 對 w 是線性的，g_j 對 w 的梯度就是 J 的第 j 欄
casewise_jacobian <- function(fn, v, engine = lumos::lumos_ad_available()) {
  if (engine) return(lumos::lumos_jacfwd(fn)(v))
  torch::with_enable_grad({
    vr <- v$detach()$clone()$requires_grad_(TRUE)
    y <- fn(vr)
    # rows that no parameter reaches, such as fixed elements that count as data under a prior without unknown parameters
    if (!y$requires_grad) return(torch::torch_zeros(c(y$numel(), vr$numel()), dtype = vr$dtype, device = vr$device))
    w <- torch::torch_zeros_like(y)$detach()$requires_grad_(TRUE)
    g <- torch::autograd_grad(y, vr, grad_outputs = w, create_graph = TRUE)[[1]]
    cols <- lapply(seq_len(vr$numel()), \(j) torch::autograd_grad(g[j], w, retain_graph = TRUE)[[1]])
  })
  torch::torch_stack(cols, dim = 2L)$detach()
}
