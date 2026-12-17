# 外部生態橋接（loo / coda / posterior / strucchange）與 INLA 風格 CPO 診斷
# 僅實作資料轉出介面與外部套件沒有的 INLA CPO，不重複造輪子

# 內部工具：取得 jaba_torch_fit 對應的逐單位邊際對數概似張量函數 unit_ll_t(p_t)
torch_fit_unit_ll_fn <- function(fit, points = NULL, for_score = FALSE) {
  if (isTRUE(for_score) && !is.null(fit$unit_score_fn)) {
    return(fit$unit_score_fn)
  }
  if (!is.null(fit$objective) && is.function(fit$objective$env$unit_ll_draw)) {
    # torch_laplace_quad：逐單位對數概似以共用的 Laplace 變數為條件，只給 jaba_log_lik() 用（見 lq_attach_unit_ll()）
    stop(paste0("torch_fit_unit_ll_fn: with laplace() on top of integrate() (backend torch_laplace_quad) the units ",
      "share the laplace() variables, so per-unit scores are not independent; jaba_log_lik() and jaba_cpo() work, ",
      "unit scores do not"), call. = FALSE)
  }
  if (!is.null(fit$objective) && !is.null(fit$objective$env$unit_ll_t)) {
    return(fit$objective$env$unit_ll_t)
  }
  if (!is.null(fit$unit_ll_t)) {
    return(fit$unit_ll_t)
  }
  if (!is.null(fit$program)) {
    prog <- fit$program
    lay <- prog$meta$ir$layer$vars
    if (length(lay$random) > 0L && length(lay$sr) == 0L) {
      lap_obj <- torch_laplace_prog_obj(prog, he_mode = "none")
      if (!is.null(lap_obj$env$unit_ll_t)) return(lap_obj$env$unit_ll_t)
      stop("torch_fit_unit_ll_fn: crossed/non-block Laplace fit does not decompose into independent units", call. = FALSE)
    }
    if (length(lay$sr) > 0L) {
      q_obj <- torch_quad_obj(prog, points = points, adaptive = TRUE, he_mode = "none")
      return(q_obj$env$unit_ll_t)
    }
    if (length(lay$marginalize) > 0L) {
      return(torch_enum_obj(prog, he_mode = "none")$env$unit_ll_t)
    }
    return(torch_outer_obj(prog, he_mode = "none")$env$unit_ll_t)
  }
  stop("torch_fit_unit_ll_fn: fit does not expose a unit log-likelihood evaluator", call. = FALSE)
}

#' @export
vcov.jaba_torch_fit <- function(object, ...) {
  object$vcov
}

# 外層的重要性抽樣（torch_draws(source = "sir") 與 jaba_fit(method = "elgm", control = list(outer_is = M)) 共用）。
# 提議：50% 常態 + 50% 對偶 t_6 的防禦混合，以 mu 為中心、L 為共變異的 Cholesky 因子；2 * M_half 個點（後半是前半的對偶）。
# 落在 lower/upper 外或 fn 報錯的點權重為 0（-Inf）。回傳 draws（M x d）與 log_w = -fn - log q
outer_is_draws <- function(fn, mu, L, M_half, lower, upper, nu = 6.0) {
  d <- length(mu)
  M <- 2L * M_half
  Z_half <- matrix(stats::rnorm(M_half * d), nrow = M_half, ncol = d)
  Z_all <- rbind(Z_half, -Z_half)
  chi_draws <- rep(1.0, M)
  # 前半中的偶數列與對偶後半配對產生對偶 Student-t_6 提議（50% 常態 + 50% t_6 防禦混合）
  t_sel <- seq.int(2L, M_half, by = 2L)
  if (length(t_sel) > 0L) {
    sc_t <- sqrt(nu / stats::rchisq(length(t_sel), df = nu))
    chi_draws[t_sel] <- sc_t
    chi_draws[M_half + t_sel] <- sc_t
  }
  Z_prop <- Z_all * chi_draws
  prop_mat <- sweep(Z_prop %*% t(L), 2L, mu, "+")
  nll <- rep(Inf, M)
  for (m in seq_len(M)) {
    th_m <- prop_mat[m, ]
    if (any(th_m <= lower | th_m >= upper)) next
    nll_m <- tryCatch(as.numeric(fn(th_m)), error = function(e) Inf)
    if (is.finite(nll_m)) nll[m] <- nll_m
  }
  log_q <- outer_is_logq(prop_mat, mu, L, nu)
  log_w <- ifelse(is.finite(nll), -nll - log_q, -Inf)
  list(draws = prop_mat, log_w = log_w, nll = nll)
}

# 防禦混合提議（50% N(mu, LL') + 50% t_nu(mu, LL')）在 X 每一列的對數密度
outer_is_logq <- function(X, mu, L, nu = 6.0) {
  d <- length(mu)
  Z <- t(backsolve(L, t(X) - mu, upper.tri = FALSE))
  q2 <- rowSums(Z * Z)
  log_det_L <- sum(log(abs(diag(L))))
  lp_n <- -0.5 * d * log(2 * pi) - log_det_L - 0.5 * q2
  lp_t <- lgamma(0.5 * (nu + d)) - lgamma(0.5 * nu) - 0.5 * d * log(nu * pi) - log_det_L -
    0.5 * (nu + d) * log1p(q2 / nu)
  mx <- pmax(lp_n, lp_t)
  log(0.5) + mx + log(exp(lp_n - mx) + exp(lp_t - mx))
}

# 自適應多重重要性抽樣（AMIS；Cornuet et al. 2012）。第 1 輪用 (mu, L)；之後每輪用到目前為止所有樣本的
# PSIS 加權平均與共變異當新的中心與尺度。權重用確定性混合：q_mix(x) = 各輪提議的平均（每輪抽數相同），
# 所以每一輪的樣本都留著用。旗艦型 c：以眾數與 H^-1 為提議時 k̂ 0.42，SD 卻比 NUTS 小 6–26%；
# 提議換成 NUTS 的平均與共變異後只小 4–8%（2026-12-15）。k̂ 低不代表提議涵蓋了尾巴，所以要讓提議跟著樣本調整
# 新的共變異乘上 inflate（預設 1.5）：只用幾百個有效樣本估的共變異偏窄，權重尾巴變重。兩個小模型各 10 個種子：
# 不放大時 k̂ 有 5/20 次超過 0.67，放大 1.5 倍後 1/20，k̂ 中位數從 0.4–0.6 降到負值，平均與 SD 的 RMSE 不變或更小
outer_is_amis <- function(fn, mu, L, M, rounds, lower, upper, nu = 6.0, inflate = 1.5) {
  d <- length(mu)
  rounds <- max(1L, as.integer(rounds))
  M_half <- max(10L, as.integer(ceiling(M / (2 * rounds))))
  props <- list()
  X <- NULL
  nll <- NULL
  trace <- data.frame(round = integer(), pareto_k = numeric(), ess = numeric(), updated = logical())
  lw <- NULL
  for (r in seq_len(rounds)) {
    props[[r]] <- list(mu = mu, L = L)
    dr <- outer_is_draws(fn, mu, L, M_half, lower, upper, nu)
    X <- rbind(X, dr$draws)
    nll <- c(nll, dr$nll)
    lq <- vapply(props, function(pr) outer_is_logq(X, pr$mu, pr$L, nu), numeric(nrow(X)))
    lq <- matrix(lq, nrow = nrow(X))
    mx <- apply(lq, 1L, max)
    log_qmix <- mx + log(rowMeans(exp(lq - mx)))
    lw <- ifelse(is.finite(nll), -nll - log_qmix, -Inf)
    updated <- FALSE
    k_r <- NA_real_
    ess_r <- NA_real_
    if (sum(is.finite(lw)) >= 10L) {
      ps <- jaba_psis(lw)
      k_r <- ps$pareto_k[1L]
      ess_r <- ps$n_eff[1L]
      if (r < rounds && is.finite(ess_r) && ess_r >= 2 * d) {
        w <- exp(ps$log_weights[, 1L])
        w[!is.finite(w)] <- 0
        w <- w / sum(w)
        m_new <- as.numeric(crossprod(w, X))
        Xc <- sweep(X, 2L, m_new, "-")
        V_new <- crossprod(Xc * sqrt(w))
        V_new <- 0.5 * (V_new + t(V_new))
        L_new <- tryCatch(t(chol(inflate * V_new)), error = function(e) NULL)
        if (!is.null(L_new) && all(is.finite(L_new))) {
          mu <- m_new
          L <- L_new
          updated <- TRUE
        }
      }
    }
    trace <- rbind(trace, data.frame(round = r, pareto_k = k_r, ess = ess_r, updated = updated))
  }
  list(draws = X, log_w = lw, nll = nll, trace = trace, final_mu = mu, final_L = L)
}

# jaba_fit(method = "elgm", control = list(outer_is = M)) 的檢查：外層 IS 對 ELGM 的平均、SD、log_ml。
# M 是總抽數（一半常態、一半對偶 t_6，見 outer_is_draws）。門檻：平均差 0.1 個 ELGM SD、SD 比 0.9 到 1.1、log_ml 差 0.1。
# k̂ 超過門檻時 IS 本身不可靠（提議的尾巴不夠），只回報「無法判斷」，不拿它的數字去說 ELGM 錯
elgm_outer_is_check <- function(fn, mode, H, M, lower, upper, elgm_mean, elgm_sd, elgm_log_ml, par_names = NULL,
                                tol_mean = 0.1, tol_sd = 0.1, tol_log_ml = 0.1, rounds = 3L) {
  d <- length(mode)
  M_half <- max(10L, as.integer(ceiling(M / 2)))
  H <- 0.5 * (H + t(H))
  V <- tryCatch(solve(H), error = function(e) NULL)
  L <- if (is.null(V)) NULL else tryCatch(t(chol(0.5 * (V + t(V)))), error = function(e) NULL)
  if (is.null(L)) {
    ev <- eigen(H, symmetric = TRUE)
    L <- ev$vectors %*% diag(1 / sqrt(pmax(ev$values, 1e-8)), d)
  }
  ois <- if (rounds <= 1L) outer_is_draws(fn, mode, L, M_half, lower, upper) else
    outer_is_amis(fn, mode, L, M, rounds, lower, upper)
  lw <- ois$log_w
  n_ok <- sum(is.finite(lw))
  if (n_ok < 10L) {
    warning(sprintf("jaba_fit(method = \"elgm\"): outer_is: only %d of %d draws gave a finite objective; no check",
      n_ok, length(lw)), call. = FALSE)
    return(list(M = length(lw), n_finite = n_ok, verdict = "failed"))
  }
  ps <- jaba_psis(lw)
  w <- exp(ps$log_weights[, 1L])
  w[!is.finite(w)] <- 0
  w <- w / sum(w)
  X <- ois$draws
  is_mean <- as.numeric(crossprod(w, X))
  is_sd <- sqrt(pmax(as.numeric(crossprod(w, sweep(X, 2L, is_mean, "-")^2)), 0))
  top <- max(lw[is.finite(lw)])
  log_ml_is <- top + log(sum(exp(lw[is.finite(lw)] - top))) - log(length(lw))
  z_diff <- (elgm_mean - is_mean) / is_sd
  sd_ratio <- elgm_sd / is_sd
  nm <- make.unique(par_names %||% paste0("p", seq_len(d)), sep = "_")
  names(is_mean) <- names(is_sd) <- names(z_diff) <- names(sd_ratio) <- nm
  k <- ps$pareto_k[1L]
  dlm <- elgm_log_ml - log_ml_is
  reliable <- is.finite(k) && k <= ps$k_threshold
  off <- reliable && (max(abs(z_diff), na.rm = TRUE) > tol_mean || any(abs(sd_ratio - 1) > tol_sd, na.rm = TRUE) ||
    (is.finite(dlm) && abs(dlm) > tol_log_ml))
  verdict <- if (!reliable) "inconclusive" else if (off) "elgm_off" else "agrees"
  if (identical(verdict, "inconclusive")) {
    warning(sprintf(paste0("jaba_fit(method = \"elgm\"): outer_is: Pareto k-hat = %.2f (> %.2f, ESS %.0f of %d), so ",
      "importance sampling cannot check ELGM here; the outer posterior is far from the Gaussian/t proposal. ",
      "Full MCMC is the reference for this model"), k, ps$k_threshold, ps$n_eff[1L], length(lw)), call. = FALSE)
  } else if (identical(verdict, "elgm_off")) {
    j <- which.max(abs(z_diff))
    warning(sprintf(paste0("jaba_fit(method = \"elgm\"): outer_is (k-hat %.2f, ESS %.0f) differs from ELGM: means by up ",
      "to %.2f SD (%s), SD ratio ELGM/IS %.2f to %.2f, log_ml by %.3f. The IS summaries are in ",
      "fit$elgm_diag$outer_is; raise k or use torch_draws(source = \"sir\")"),
      k, ps$n_eff[1L], abs(z_diff[j]), nm[j], min(sd_ratio, na.rm = TRUE), max(sd_ratio, na.rm = TRUE), dlm),
      call. = FALSE)
  }
  list(M = length(lw), n_finite = n_ok, pareto_k = k, k_threshold = ps$k_threshold, ess = ps$n_eff[1L],
    mean = is_mean, sd = is_sd, z_diff = z_diff, sd_ratio = sd_ratio, log_ml = log_ml_is, log_ml_diff = dlm,
    verdict = verdict, rounds = max(1L, as.integer(rounds)), trace = ois$trace)
}

#' Draw outer parameter samples from a `jaba_torch_fit` for coda / posterior / bayesplot
#'
#' Samples from the posterior Gaussian approximation (centered at ELGM mean or
#' MAP/ML/GVA mode with covariance `fit$vcov`, including Schur-complement SE for GVA),
#' resamples from ELGM quadrature nodes when `source = "quad"`, or runs defensive
#' 50/50 Gaussian + Student-\eqn{t_6} antithetic Sampling-Importance Resampling
#' with ESS and Pareto-\eqn{\hat k} tail diagnostics when `source = "sir"`.
#'
#' @param fit A `jaba_torch_fit` returned by [jaba_fit()] or [jaba_gva()].
#' @param S Number of posterior draws. Default `1000L`.
#' @param seed Optional integer random seed.
#' @param format Output format: `"matrix"` (default), `"mcmc"` (via `coda::as.mcmc`),
#'   or `"draws_matrix"` (via `posterior::as_draws_matrix`).
#' @param source Sampling source: `"auto"` (Gaussian from `vcov`), `"vcov"`, `"quad"` (ELGM nodes),
#'   or `"sir"` (defensive 50/50 Gaussian + \eqn{t_6} importance resampling).
#' @return An `S x P` matrix, `coda::mcmc`, or `posterior::draws_matrix`. When `source = "sir"`,
#'   attaches attributes `"ess"` and `"pareto_k"`.
#' @export
torch_draws <- function(fit, S = 1000L, seed = NULL,
                        format = c("matrix", "mcmc", "draws_matrix"),
                        source = c("auto", "vcov", "quad", "sir")) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("torch_draws: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  format <- match.arg(format)
  source <- match.arg(source)
  S <- as.integer(S)
  if (!is.null(seed)) {
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      get(".Random.seed", envir = .GlobalEnv)
    } else {
      NULL
    }
    on.exit({
      if (is.null(old_seed)) {
        if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
      } else {
        assign(".Random.seed", old_seed, envir = .GlobalEnv)
      }
    }, add = TRUE)
    set.seed(seed)
  }

  par_nms <- names(fit$par)
  d <- length(fit$par)
  if (is.null(par_nms) || any(!nzchar(par_nms))) par_nms <- paste0("p", seq_len(d))
  col_nms <- make.unique(par_nms, sep = "_")

  sir_ess <- NULL
  sir_k <- NULL
  if (source == "quad" && !is.null(fit$quad) && !is.null(fit$quad$nodesandweights)) {
    nw <- fit$quad$nodesandweights
    w <- pmax(0, nw$weights * exp(nw$logpost - (fit$quad$lognormconst %||% fit$log_normconst)))
    w <- w / sum(w)
    th_mat <- as.matrix(nw[, paste0("theta", seq_len(d)), drop = FALSE])
    id_lo <- fit$objective$lower %||% rep(-Inf, d)
    id_hi <- fit$objective$upper %||% rep(Inf, d)
    if (any(is.finite(id_lo) | is.finite(id_hi))) {
      tr_u <- outer_transform(id_lo, id_hi)
      th_mat <- t(apply(th_mat, 1L, tr_u$to_x))
      if (d == 1L) th_mat <- matrix(th_mat, ncol = 1L)
    }
    idx <- sample.int(nrow(th_mat), size = S, replace = TRUE, prob = w)
    mat <- th_mat[idx, , drop = FALSE]
  } else {
    # ELGM auto-psi 的列附在外層列之後（fit$auto_psi），這裡只取外層的 d 列
    mu <- if (!is.null(fit$summary$mean) && all(is.finite(fit$summary$mean[seq_len(d)]))) {
      as.numeric(fit$summary$mean[seq_len(d)])
    } else {
      as.numeric(fit$par)
    }
    V <- fit$vcov
    if (is.null(V) || any(!is.finite(V))) {
      stop("torch_draws: finite `vcov` matrix is required for Gaussian/SIR draws", call. = FALSE)
    }
    V <- 0.5 * (V + t(V))
    L <- tryCatch(t(chol(V)), error = function(e) {
      warning("torch_draws: `vcov` is not strictly positive definite; projecting negative eigenvalues to 1e-10",
        call. = FALSE)
      ev <- eigen(V, symmetric = TRUE)
      ev$vectors %*% diag(sqrt(pmax(ev$values, 1e-10)), d)
    })
    if (source == "sir") {
      if (is.null(fit$objective) || !is.function(fit$objective$fn)) {
        stop("torch_draws(source = \"sir\"): requires `fit$objective$fn` to evaluate target log-posterior", call. = FALSE)
      }
      M_half <- max(250L, as.integer(ceiling(1.5 * S)))
      M <- 2L * M_half
      ois <- outer_is_draws(fit$objective$fn, mu, L, M_half, fit$objective$lower %||% rep(-Inf, d),
        fit$objective$upper %||% rep(Inf, d))
      prop_mat <- ois$draws
      log_w <- ois$log_w
      if (!any(is.finite(log_w))) {
        stop("torch_draws(source = \"sir\"): all defensive proposal draws evaluated to non-finite target density",
          call. = FALSE)
      }
      # PSIS（jaba_psis()，優先 loo::psis()）：k̂ 診斷，並用平滑後的權重重抽
      ps_sir <- jaba_psis(log_w)
      sir_k <- ps_sir$pareto_k
      if (is.finite(sir_k) && sir_k > ps_sir$k_threshold) {
        warning(sprintf("torch_draws(source = \"sir\"): Pareto k-hat = %.2f (> %.2f); posterior tails may be heavier than the defensive t_6 mixture",
          sir_k, ps_sir$k_threshold), call. = FALSE)
      }
      w_sir <- exp(ps_sir$log_weights[, 1L])
      w_sir[!is.finite(w_sir)] <- 0
      w_sir <- w_sir / sum(w_sir)
      sir_ess <- ps_sir$n_eff
      idx_sir <- sample.int(M, size = S, replace = TRUE, prob = w_sir)
      mat <- prop_mat[idx_sir, , drop = FALSE]
    } else {
      Z <- matrix(stats::rnorm(S * d), nrow = S, ncol = d)
      mat <- sweep(Z %*% t(L), 2L, mu, "+")
    }
  }
  colnames(mat) <- col_nms
  # ELGM 自動移進 ψ 的參數：source = "quad" 時在同一個格點上抽（保留和外層的相依）；其他來源依格點權重另抽一個
  # 格點，和外層抽樣獨立（近似）
  if (length(fit$auto_psi_nodes) > 0L && !is.null(fit$quad$nodesandweights)) {
    nw_a <- fit$quad$nodesandweights
    w_a <- pmax(0, nw_a$weights * exp(nw_a$logpost - (fit$quad$lognormconst %||% fit$log_normconst)))
    idx_a <- if (source == "quad" && exists("idx", inherits = FALSE)) idx else
      sample.int(nrow(nw_a), size = S, replace = TRUE, prob = w_a / sum(w_a))
    mat <- cbind(mat, auto_psi_draw(fit$auto_psi_nodes, idx_a))
  }
  if (!is.null(sir_ess)) {
    attr(mat, "ess") <- sir_ess
    attr(mat, "pareto_k") <- sir_k
  }

  if (format == "mcmc") {
    if (!requireNamespace("coda", quietly = TRUE)) {
      stop("torch_draws(format = \"mcmc\"): package `coda` is not installed", call. = FALSE)
    }
    return(coda::as.mcmc(mat))
  }
  if (format == "draws_matrix") {
    if (!requireNamespace("posterior", quietly = TRUE)) {
      stop("torch_draws(format = \"draws_matrix\"): package `posterior` is not installed", call. = FALSE)
    }
    return(posterior::as_draws_matrix(mat))
  }
  mat
}

#' Compute `S x N_unit` pointwise marginal log-likelihood matrix for `loo::loo()` / `loo::waic()`
#'
#' A unit is an `|> integrate()` unit (for example a person) or a block of the Laplace layer. With
#' `|> laplace()` on top of `|> integrate()` (backend `"torch_laplace_quad"`) the Laplace variables
#' \eqn{b} are shared by the units, so row \eqn{s} conditions on them: \eqn{\psi_s} comes from
#' [torch_draws()], \eqn{b_s \mid \psi_s \sim N(\hat b(\psi_s), H(\psi_s)^{-1})} from the inner Laplace
#' approximation, and entry \eqn{(s, u)} is \eqn{\log p(y_u \mid \psi_s, b_s)} with the unit's
#' `integrate()` variables integrated out. Leave-one-out then predicts a new unit with the same
#' shared effects (for example a new person answering the same items). Laplace elements that belong
#' to a single unit, and observations outside every `integrate()` unit, give an error.
#'
#' Crossed `|> laplace()` designs (backend `"torch_laplace_schur"`, for example students crossed with
#' teachers) follow the same definition. The unit is the small-block side of the Schur partition
#' (`fit$objective$laplace_schur$p_vars`, usually the students). The other
#' side (the teachers) is shared and conditioned on: \eqn{v_s \sim N(\hat v, S^{-1})} with \eqn{S}
#' the Schur complement of the joint Laplace Hessian, and each unit's own effects are integrated by
#' adaptive Gauss-Hermite quadrature with the same number of points as `integrate()` uses by
#' default (`attr(result, "unit_integration")` says which).
#'
#' @param fit A `jaba_torch_fit` object.
#' @param S Number of parameter draws (ignored if `draws` is supplied). Default `500L`.
#' @param seed Optional integer random seed.
#' @param draws Optional `S x P` parameter matrix from [torch_draws()].
#' @param points Quadrature points per dimension when evaluating a GVA fit. Default `NULL`: the points
#'   declared in `integrate(points = )`, or the default rule an ML fit of the same model uses, so ML and GVA
#'   fits of one model can be compared directly. For a model whose only latent layer is `|> integrate()`, a
#'   GVA fit is evaluated by adaptive Gauss-Hermite quadrature with these points, centred at the modes at the
#'   estimate (as ML fits use their own objective). A GVA fit with `|> laplace()` or `|> enumerate()` layers
#'   still uses importance sampling from the variational distribution fixed at the estimate (16 antithetic
#'   draws by default, `n_mc`); this is less accurate at draws away from the estimate, and a message says so.
#' @return Numeric matrix of dimension `S x N_unit`, ready for `loo::loo()` and `loo::waic()`.
#' @export
jaba_log_lik <- function(fit, S = 500L, seed = NULL, draws = NULL, points = NULL) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_log_lik: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  ll_draw <- if (!is.null(fit$objective)) fit$objective$env$unit_ll_draw else NULL
  if (is.null(ll_draw) && !is.null(lq_schur_info(fit))) ll_draw <- lq_schur_unit_ll(fit)
  unit_ll_t <- if (is.function(ll_draw)) NULL else log_lik_quad_fn(fit, points)
  if (is.null(unit_ll_t) && is.null(ll_draw)) {
    # GVA 有 laplace() 或 enumerate()：仍用固定在 ψ̂ 的變分 q 做重要性抽樣（review_r9 §1.3），說清楚
    if (identical(fit$method, "gva")) {
      message(paste0("jaba_log_lik: this GVA fit has laplace() or enumerate() layers, so per-unit log-likelihoods use ",
        "importance sampling from the variational distribution fixed at the estimate (n_mc draws), not quadrature ",
        "at each draw; values at draws far from the estimate are less accurate"))
    }
    unit_ll_t <- torch_fit_unit_ll_fn(fit, points = points)
  }
  n_out <- if (!is.null(fit$objective)) fit$objective$env$n_outer_obs %||% 0L else 0L
  if (is.null(ll_draw) && n_out > 0L) {
    stop(sprintf(paste0("jaba_log_lik: %d observed values are not inside any %s unit, so a per-unit ",
      "log-likelihood would leave them out"), n_out, if (is.null(fit$objective$env$quad_info)) "laplace()" else "integrate()"),
      call. = FALSE)
  }
  if (is.null(draws)) {
    draws <- torch_draws(fit, S = S, seed = seed, format = "matrix")
  }
  draws <- as.matrix(draws)
  S_eff <- nrow(draws)
  if (is.function(ll_draw)) {
    # torch_laplace_quad：每一列再抽一組 b | ψ ~ N(b̂(ψ), H(ψ)⁻¹)，以 (ψ, b) 為條件算各單位的 log p(y_u | ψ, b)
    if (!is.null(seed)) local_seed(seed + 1L)
    rows <- lapply(seq_len(S_eff), \(s) ll_draw(as.numeric(draws[s, ]), draw = TRUE))
    out <- do.call(rbind, rows)
    # 沒有觀測的單位（例如交叉設計裡沒有修任何課的學生）：ll 恆為 0（差在捨入誤差），對 loo 沒有資訊（Pareto k 會是 Inf），拿掉
    n_obs <- attr(ll_draw, "unit_n_obs") %||% fit$objective$env$unit_n_obs
    empty <- if (length(n_obs) == ncol(out)) which(n_obs == 0L) else integer()
    if (length(empty) > 0L) {
      message(sprintf("jaba_log_lik: dropped %d unit(s) with no observations (their log-likelihood is 0)", length(empty)))
      out <- out[, -empty, drop = FALSE]
    }
    attr(out, "empty_units") <- empty
    attr(out, "unit_integration") <- attr(ll_draw, "unit_integration")
    cs <- attr(ll_draw, "centre_shift")
    if (!is.null(cs)) {
      attr(out, "centre_shift") <- cs
      if (is.finite(cs) && cs > 0.25) {
        warning(sprintf(paste0("jaba_log_lik: the shared effects are drawn around the joint Laplace mode, which is %.2f ",
          "SD away from their mode after the units are integrated exactly (> 0.25); the log-likelihood draws may be ",
          "off-centre. Consider |> integrate() for the unit-side effects"), cs), call. = FALSE)
      }
    }
    return(out)
  }
  ll1 <- torch::with_no_grad({
    as.numeric(unit_ll_t(tt(as.numeric(draws[1L, ])))$to(device = "cpu"))
  })
  n_u <- length(ll1)
  out <- matrix(NA_real_, nrow = S_eff, ncol = n_u)
  out[1L, ] <- ll1
  if (S_eff > 1L) {
    torch::with_no_grad({
      for (s in seq.int(2L, S_eff)) {
        out[s, ] <- as.numeric(unit_ll_t(tt(as.numeric(draws[s, ])))$to(device = "cpu"))
      }
    })
  }
  out
}

#' INLA-style Conditional Predictive Ordinate (CPO) and LPML for `jaba_torch_fit`
#'
#' Computes leave-one-unit-out predictive ordinates via importance weighting
#' \eqn{\mathrm{CPO}_i = \big(\frac{1}{S}\sum_s \exp(-\ell_{si})\big)^{-1}},
#' Log Pseudo-Marginal Likelihood (\eqn{\mathrm{LPML} = \sum_i \log \mathrm{CPO}_i}),
#' and max-weight dominance `failure` flags (values > 0.1 indicate high-leverage units).
#'
#' @param fit A `jaba_torch_fit` object.
#' @param S Number of parameter draws (ignored if `log_lik` is supplied). Default `500L`.
#' @param seed Optional integer random seed.
#' @param log_lik Optional `S x N_unit` matrix from [jaba_log_lik()].
#' @param points Passed to [jaba_log_lik()]. Default `NULL` (the model's `integrate()` points).
#' @return A list of class `jaba_cpo` with elements `cpo`, `log_cpo`, `lpml`, and `failure`.
#' @export
jaba_cpo <- function(fit, S = 500L, seed = NULL, log_lik = NULL, points = NULL) {
  if (is.null(log_lik)) {
    log_lik <- jaba_log_lik(fit, S = S, seed = seed, points = points)
  }
  S_eff <- nrow(log_lik)
  neg_ll <- -log_lik
  m <- apply(neg_ll, 2L, max)
  w_mat <- exp(sweep(neg_ll, 2L, m, "-"))
  w_sum <- colSums(w_mat)
  log_cpo <- -(m + log(w_sum) - log(S_eff))
  failure <- apply(w_mat, 2L, max) / w_sum
  structure(list(
    cpo = exp(log_cpo),
    log_cpo = log_cpo,
    lpml = sum(log_cpo),
    failure = failure
  ), class = "jaba_cpo")
}

#' @export
print.jaba_cpo <- function(x, ...) {
  cat(sprintf("jaba_cpo: N = %d units, LPML = %.4f, flagged (failure > 0.1) = %d\n",
    length(x$cpo), x$lpml, sum(x$failure > 0.1, na.rm = TRUE)))
  invisible(x)
}

#' Compute `N_unit x P` per-unit score matrix for `strucchange::gefp()` / score-based invariance tests
#'
#' @param fit A `jaba_torch_fit` object.
#' @param par Optional parameter vector at which to evaluate scores. Defaults to `fit$par`.
#' @param points Quadrature points per dimension when the scores need a fresh quadrature object. Default `NULL`:
#'   the model's `integrate()` points, as in [jaba_log_lik()].
#' @return Numeric matrix of dimension `N_unit x P`, ready for `strucchange::gefp()`.
#' @export
jaba_scores <- function(fit, par = fit$par, points = NULL) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_scores: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  p_num <- unname(as.numeric(par))
  d <- length(p_num)
  par_nms <- names(fit$par)
  # 優先使用單次反向傳播參數複製（TE46）快速通道（torch_elgm_obj / torch_outer_obj / jaba_gva）！
  S_fast <- if (!is.null(fit$objective) && is.function(fit$objective$scores)) fit$objective$scores(p_num)
  # 通用 Laplace 的 scores() 回傳 NULL（沒有參數複製通道），這時改用 unit_ll_t（P4a；之前快速樣板替它算，沒被發現）
  if (!is.null(S_fast)) {
    if (!is.null(par_nms) && length(par_nms) == ncol(S_fast)) {
      colnames(S_fast) <- make.unique(par_nms, sep = "_")
    }
    return(S_fast)
  }
  unit_ll_t <- torch_fit_unit_ll_fn(fit, points = points, for_score = TRUE)
  p_t <- tt(p_num)$requires_grad_(TRUE)
  ll_u <- unit_ll_t(p_t)
  n_u <- as.integer(ll_u$numel())
  # 逐單位梯度：每批 256 個單位一次批次反傳（one-hot 餘切向量，lumos_batched_grad）
  S_mat <- matrix(0, nrow = n_u, ncol = d)
  ll_flat <- ll_u$reshape(c(-1L))
  starts <- seq(1L, n_u, by = 256L)
  for (st in starts) {
    rows <- st:min(n_u, st + 255L)
    E_r <- matrix(0, length(rows), n_u)
    E_r[cbind(seq_along(rows), rows)] <- 1
    E <- torch::torch_tensor(E_r, dtype = ll_flat$dtype, device = ll_flat$device)
    G <- lumos::lumos_batched_grad(ll_flat, p_t, E, retain_graph = TRUE)
    S_mat[rows, ] <- as.matrix(G$detach()$to(device = "cpu"))
  }
  if (!is.null(par_nms) && length(par_nms) == d) {
    colnames(S_mat) <- make.unique(par_nms, sep = "_")
  }
  S_mat
}

#' Score (Lagrange Multiplier / Modification Index) test without refitting the alternative model
#'
#' Evaluates the gradient and Hessian of `model_alt` at the nested `fit_null`
#' parameter vector (with newly freed parameters initialized to 0 or `par_map`),
#' returning the omnibus LM statistic and per-parameter 1-df Modification Indices.
#'
#' @param fit_null A converged `jaba_torch_fit` for the restricted (null) model.
#' @param model_alt A [jaba_model()] blueprint for the unrestricted (alternative) model.
#' @param data Named list or data.frame of data.
#' @param par_map Optional named numeric vector giving null values for parameters newly
#'   introduced in `model_alt` (default `0`).
#' @param ... Additional arguments passed to [as_objective()].
#' @return A list of class `jaba_score_test` with `statistic`, `df`, `p_value`, `mi`
#'   (1-df modification indices for each freed parameter), `grad`, and `freed`.
#' @export
jaba_score_test <- function(fit_null, model_alt, data, par_map = NULL, ...) {
  if (!inherits(fit_null, "jaba_torch_fit")) {
    stop("jaba_score_test: `fit_null` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  bayes <- !identical(fit_null$method, "ml")
  obj_alt <- as_objective(model_alt, data = data, bayes = bayes, he_mode = "auto", ...)
  p_alt_nms <- make.unique(names(obj_alt$par), sep = "_")
  p_null_nms <- make.unique(names(fit_null$par), sep = "_")

  # 依 (變數名稱, 元素索引 free_elem_idx) 精確配對，支援矩陣中段解除 fix()，並將固定值透過對應轉換映回無約束尺度
  prog_alt <- obj_alt$env$program
  prog_null <- if (!is.null(fit_null$objective)) fit_null$objective$env$program else fit_null$program
  ent_alt <- prog_alt$meta$phi_entries %||% list()
  ent_null <- if (!is.null(prog_null)) (prog_null$meta$phi_entries %||% list()) else list()
  tr_alt <- prog_alt$meta$ir$layer$transform %||% list()

  make_elem_keys <- function(par_vec, entries) {
    nms <- names(par_vec)
    keys <- character(length(par_vec))
    for (v in unique(nms)) {
      pos_v <- which(nms == v)
      ev <- entries[[v]]
      if (!is.null(ev) && !is.null(ev$free_elem_idx) && length(ev$free_elem_idx) == length(pos_v)) {
        keys[pos_v] <- paste0(v, "@", ev$free_elem_idx)
      } else {
        keys[pos_v] <- paste0(v, "#", seq_along(pos_v))
      }
    }
    keys
  }

  keys_alt <- make_elem_keys(obj_alt$par, ent_alt)
  keys_null <- make_elem_keys(fit_null$par, ent_null)

  psi0 <- rep(NA_real_, length(p_alt_nms))
  names(psi0) <- p_alt_nms
  m_idx <- match(keys_alt, keys_null)
  is_matched <- !is.na(m_idx)
  psi0[is_matched] <- unname(fit_null$par[m_idx[is_matched]])

  # 未在 fit_null$par 自由參數中的新釋放參數：先查 par_map，再查 fit_null$report 的固定值，最後依轉換檢查預設虛無值
  for (j in which(!is_matched)) {
    nm_u <- p_alt_nms[j]
    v_raw <- names(obj_alt$par)[j]
    if (!is.null(par_map) && nm_u %in% names(par_map)) {
      psi0[j] <- par_map[[nm_u]]
      next
    }
    if (!is.null(par_map) && v_raw %in% names(par_map) && length(par_map[[v_raw]]) == 1L) {
      psi0[j] <- par_map[[v_raw]]
      next
    }
    # 若為 fit_null 中被 |> fix() 固定的同一變數元素，取出固定原尺度值並轉換到 par 尺度
    k_str <- keys_alt[j]
    if (grepl("@", k_str, fixed = TRUE) && !is.null(fit_null$report[[v_raw]])) {
      el_id <- as.integer(sub("^.*@", "", k_str))
      rep_v <- as.numeric(fit_null$report[[v_raw]])
      if (el_id >= 1L && el_id <= length(rep_v) && is.finite(rep_v[el_id])) {
        kind_v <- tr_alt[[v_raw]]$kind %||% "identity"
        val_fix <- rep_v[el_id]
        if (identical(kind_v, "identity")) {
          psi0[j] <- val_fix
          next
        } else if (identical(kind_v, "log") && val_fix > 0) {
          psi0[j] <- log(val_fix)
          next
        } else if (identical(kind_v, "logit") && val_fix > 0 && val_fix < 1) {
          psi0[j] <- stats::qlogis(val_fix)
          next
        }
      }
    }
    kind_v <- tr_alt[[v_raw]]$kind %||% "identity"
    if (identical(kind_v, "log")) {
      stop(sprintf("jaba_score_test: newly freed parameter `%s` uses a `log` transform (testing 0 is on the boundary, while 0 on log-scale means exp(0) = 1); specify its log-scale null value in `par_map`",
        nm_u), call. = FALSE)
    }
    psi0[j] <- 0
  }

  matched <- p_alt_nms[is_matched]
  freed <- p_alt_nms[!is_matched]

  g <- as.numeric(obj_alt$gr(unname(psi0)))
  names(g) <- p_alt_nms
  H <- if (!is.null(obj_alt$he)) obj_alt$he(unname(psi0)) else lumos_fd_hessian_central(obj_alt$gr, unname(psi0))
  H <- 0.5 * (H + t(H))
  ev <- eigen(H, symmetric = TRUE, only.values = TRUE)$values
  if (all(is.finite(ev)) && min(ev) > 1e-8 * max(1, max(abs(ev)))) {
    I_mat <- H
    info_type <- "hessian"
  } else if (!is.null(obj_alt$env$unit_ll_t)) {
    warning("jaba_score_test: observed Hessian at null is not positive definite; falling back to outer-product-of-gradients (OPG) information",
      call. = FALSE)
    p_t <- tt(unname(psi0))$requires_grad_(TRUE)
    ll_u <- obj_alt$env$unit_ll_t(p_t)
    n_u <- as.integer(ll_u$numel())
    S_mat <- matrix(0, nrow = n_u, ncol = length(g))
    for (ii in seq_len(n_u)) {
      g_i <- torch::autograd_grad(ll_u[ii], p_t, retain_graph = (ii < n_u), allow_unused = TRUE)[[1L]]
      if (!is.null(g_i) && !torch::is_undefined_tensor(g_i)) {
        S_mat[ii, ] <- as.numeric(g_i$detach()$to(device = "cpu"))
      }
    }
    I_mat <- crossprod(S_mat)
    # 若 bayes = TRUE，梯度 g 含先驗與 Jacobian，OPG 亦須加上負對數先驗（= 總目標 + sum(unit_ll)）之曲率以保持分子分母一致
    if (bayes) {
      gr_prior <- function(p_vec) {
        pt2 <- tt(unname(as.numeric(p_vec)))$requires_grad_(TRUE)
        nll_tot <- obj_alt$env$program$eval_total
        # 直接由 obj_alt$gr 與 -sum(unit_ll) 梯度相減取得精確外層先驗+Jacobian 梯度
        ll_sum <- torch::torch_sum(obj_alt$env$unit_ll_t(pt2))
        g_lik <- as.numeric(torch::autograd_grad(ll_sum, pt2)[[1L]]$to(device = "cpu"))
        as.numeric(obj_alt$gr(p_vec)) + g_lik
      }
      H_prior <- lumos_fd_hessian_central(gr_prior, unname(psi0))
      H_prior <- 0.5 * (H_prior + t(H_prior))
      ev_pr <- eigen(H_prior, symmetric = TRUE)
      H_pr_psd <- ev_pr$vectors %*% diag(pmax(ev_pr$values, 0), length(g)) %*% t(ev_pr$vectors)
      I_mat <- I_mat + H_pr_psd
    }
    info_type <- "opg"
  } else {
    warning("jaba_score_test: observed Hessian at null is not positive definite and unit scores are unavailable; regularizing eigenvalues",
      call. = FALSE)
    eig <- eigen(H, symmetric = TRUE)
    I_mat <- eig$vectors %*% diag(pmax(eig$values, 1e-6), length(g)) %*% t(eig$vectors)
    info_type <- "hessian_pd"
  }
  V <- tryCatch(solve(I_mat), error = function(e) {
    eig <- eigen(I_mat, symmetric = TRUE)
    eig$vectors %*% diag(1 / pmax(eig$values, 1e-8), length(g)) %*% t(eig$vectors)
  })
  lm_stat <- max(0, as.numeric(crossprod(g, V %*% g)))
  df <- max(1L, length(freed))
  p_val <- stats::pchisq(lm_stat, df = df, lower.tail = FALSE)

  # 精確 1-df Schur 補數 Modification Index（每次僅釋放單一參數 k，其餘新參數維持固定在虛無值；對齊 lavaan::modindices）
  idx_0 <- which(is_matched)
  idx_f <- which(!is_matched)
  mi <- numeric(0)
  epc <- numeric(0)
  if (length(idx_f) > 0L) {
    mi_vals <- numeric(length(idx_f))
    epc_vals <- numeric(length(idx_f))
    I00_inv <- if (length(idx_0) > 0L) {
      I00 <- I_mat[idx_0, idx_0, drop = FALSE]
      tryCatch(solve(I00), error = function(e) {
        eg0 <- eigen(I00, symmetric = TRUE)
        eg0$vectors %*% diag(1 / pmax(eg0$values, 1e-8), length(idx_0)) %*% t(eg0$vectors)
      })
    } else {
      NULL
    }
    g0_inv <- if (!is.null(I00_inv)) as.numeric(I00_inv %*% g[idx_0]) else NULL
    g0_quad <- if (!is.null(g0_inv)) as.numeric(sum(g[idx_0] * g0_inv)) else 0.0
    for (kk in seq_along(idx_f)) {
      k <- idx_f[kk]
      if (!is.null(I00_inv)) {
        Ik0 <- I_mat[k, idx_0, drop = FALSE]
        schur_k <- as.numeric(I_mat[k, k] - Ik0 %*% I00_inv %*% t(Ik0))
        gk_eff <- g[k] - as.numeric(Ik0 %*% g0_inv)
      } else {
        schur_k <- as.numeric(I_mat[k, k])
        gk_eff <- g[k]
      }
      if (is.finite(schur_k) && schur_k > 1e-12) {
        mi_vals[kk] <- max(0, g0_quad + (gk_eff^2) / schur_k)
        epc_vals[kk] <- -gk_eff / schur_k
      } else {
        mi_vals[kk] <- NA_real_
        epc_vals[kk] <- NA_real_
      }
    }
    mi <- stats::setNames(mi_vals, p_alt_nms[idx_f])
    epc <- stats::setNames(epc_vals, p_alt_nms[idx_f])
  }

  structure(list(
    statistic = lm_stat,
    df = df,
    p_value = p_val,
    mi = mi,
    epc = epc,
    info_type = info_type,
    grad = g,
    freed = freed
  ), class = "jaba_score_test")
}

#' @export
print.jaba_score_test <- function(x, ...) {
  cat(sprintf("jaba_score_test (LM): stat = %.4f, df = %d, p = %.4g\n",
    x$statistic, x$df, x$p_value))
  if (length(x$mi) > 0L) {
    cat("  1-df Modification Indices:\n")
    print(round(x$mi, 4))
  }
  invisible(x)
}

#' Bayes Factor comparison between two `method = "elgm"` fits
#'
#' Computes \eqn{\log \mathrm{BF}_{12} = \log p(y \mid M_1) - \log p(y \mid M_2)},
#' \eqn{\mathrm{BF}_{12} = \exp(\log \mathrm{BF}_{12})}, equal-prior posterior model
#' probabilities, and Kass & Raftery (1995) evidence classification. Fails fast
#' if either fit was not estimated with `method = "elgm"` or has `NA` marginal
#' likelihood due to improper priors (`flat` / `half_flat`).
#'
#' @param fit1,fit2 Two `jaba_torch_fit` objects estimated with `method = "elgm"`.
#' @return A list of class `jaba_bf` with `log_bf`, `bf`, `prob1`, `prob2`, `log_ml1`, `log_ml2`, and `evidence`.
#' @export
jaba_bf <- function(fit1, fit2) {
  if (!inherits(fit1, "jaba_torch_fit") || !inherits(fit2, "jaba_torch_fit")) {
    stop("jaba_bf: `fit1` and `fit2` must both be `jaba_torch_fit` objects", call. = FALSE)
  }
  if (!identical(fit1$method, "elgm") || !identical(fit2$method, "elgm")) {
    stop("jaba_bf: Bayes factors require both models to be fitted with `method = \"elgm\"`", call. = FALSE)
  }
  lml1 <- fit1$log_ml %||% fit1$log_normconst
  lml2 <- fit2$log_ml %||% fit2$log_normconst
  if (is.null(lml1) || !is.finite(lml1) || is.null(lml2) || !is.finite(lml2)) {
    stop("jaba_bf: finite marginal log-likelihood `log_ml` is unavailable (models with improper `flat()`/`half_flat()` priors cannot be compared via Bayes factors)",
      call. = FALSE)
  }
  log_bf <- as.numeric(lml1 - lml2)
  bf <- if (log_bf > 700) Inf else if (log_bf < -700) 0 else exp(log_bf)
  m_l <- max(lml1, lml2)
  p1 <- exp(lml1 - m_l) / (exp(lml1 - m_l) + exp(lml2 - m_l))
  p2 <- 1 - p1
  abs_2lbf <- 2 * abs(log_bf)
  strength <- if (abs_2lbf < 2) {
    "negligible"
  } else if (abs_2lbf < 6) {
    "positive"
  } else if (abs_2lbf < 10) {
    "strong"
  } else {
    "very strong"
  }
  favor <- if (log_bf >= 0) "fit1" else "fit2"
  structure(list(
    log_bf = log_bf,
    bf = bf,
    two_log_bf = 2 * log_bf,
    prob1 = p1,
    prob2 = p2,
    log_ml1 = lml1,
    log_ml2 = lml2,
    favor = favor,
    evidence = sprintf("%s evidence for %s", strength, favor)
  ), class = "jaba_bf")
}

#' @export
print.jaba_bf <- function(x, ...) {
  cat(sprintf("jaba_bf: log(BF_12) = %.4f (2*log BF = %.2f), BF_12 = %.4g [%s]\n",
    x$log_bf, x$two_log_bf, x$bf, x$evidence))
  cat(sprintf("  P(M1 | y) = %.4f, P(M2 | y) = %.4f (equal model priors)\n", x$prob1, x$prob2))
  invisible(x)
}

#' Leave-One-Out Probability Integral Transform (LOO-PIT) calibration diagnostic
#'
#' Computes leave-one-unit-out importance-weighted predictive CDF values
#' (Czado, Gneiting & Held 2009 randomized/mid-PIT for discrete responses;
#' exact predictive CDF for continuous responses) to check model calibration
#' against \eqn{\mathrm{Uniform}(0, 1)}.
#'
#' @param fit A `jaba_torch_fit` object.
#' @param S Number of posterior parameter draws. Default `400L`.
#' @param seed Optional integer random seed.
#' @param randomized Logical; use randomized PIT for discrete outcomes so exact
#'   null distribution is \eqn{\mathrm{Uniform}(0, 1)}? Default `TRUE` (when `FALSE`, uses deterministic mid-PIT).
#' @param log_lik Optional `S x N_unit` matrix from [jaba_log_lik()].
#' @return A list of class `jaba_pit` with `pit`, `ks_stat`, `ks_p_value`, `mean`, `sd`, and `randomized`.
#' @export
jaba_pit <- function(fit, S = 400L, seed = NULL, randomized = TRUE, log_lik = NULL) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_pit: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  if (!is.null(seed)) {
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      get(".Random.seed", envir = .GlobalEnv)
    } else {
      NULL
    }
    on.exit({
      if (is.null(old_seed)) {
        if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
      } else {
        assign(".Random.seed", old_seed, envir = .GlobalEnv)
      }
    }, add = TRUE)
    set.seed(seed)
  }
  draws <- torch_draws(fit, S = S, format = "matrix")
  if (is.null(log_lik)) {
    log_lik <- jaba_log_lik(fit, draws = draws)
  }
  S_eff <- nrow(log_lik)
  n_u <- ncol(log_lik)
  neg_ll <- -log_lik
  m_col <- apply(neg_ll, 2L, max)
  w_loo <- exp(sweep(neg_ll, 2L, m_col, "-"))
  w_loo <- sweep(w_loo, 2L, colSums(w_loo), "/")

  prog <- if (!is.null(fit$objective)) fit$objective$env$program else fit$program
  ir <- if (!is.null(prog)) prog$meta$ir else NULL
  obs_decls <- if (!is.null(ir)) {
    Filter(\(dd) identical(dd$type, "stoch") && isTRUE(ir$vars[[dd$target]]$data) && !identical(dd$dist, "dinterval"), ir$decls)
  } else {
    list()
  }

  # 若為單變量外層模式（無潛在層、單一觀測宣告且列數 == n_u），精確計算每一列觀測在各抽樣下的預測 CDF F(y_i | theta^(s))
  pit_vals <- NULL
  lay_vars <- if (!is.null(ir)) ir$layer$vars else list()
  is_outer_only <- !is.null(ir) &&
    length(lay_vars$random) == 0L &&
    length(lay_vars$sr) == 0L &&
    length(lay_vars$marginalize) == 0L &&
    length(obs_decls) == 1L &&
    obs_decls[[1L]]$n_rows == n_u

  if (is_outer_only) {
    od <- obs_decls[[1L]]
    y_obs <- as.numeric(ir$inputs[[od$target]] %||% ir$values[[od$target]])
    u_jit <- if (isTRUE(randomized)) stats::runif(n_u) else rep(0.5, n_u)
    steps <- prog$meta$steps
    obs_sp_idx <- which(vapply(steps, \(sp) identical(sp$target, od$target) && identical(sp$type, "stoch"), logical(1)))[1L]
    if (!is.na(obs_sp_idx)) {
      sp_obs <- steps[[obs_sp_idx]]
      pre_steps <- if (obs_sp_idx > 1L) steps[seq_len(obs_sp_idx - 1L)] else list()
      cdf_mat <- matrix(NA_real_, nrow = S_eff, ncol = n_u)
      eval_arg_num <- function(expr, ve) {
        v <- eval(expr, envir = ve)
        if (inherits(v, "jtp_arr")) v <- v$t
        if (is_t(v)) as.numeric(v$detach()$to(device = "cpu")) else as.numeric(v)
      }
      torch::with_no_grad({
        for (s in seq_len(S_eff)) {
          up_s <- prog$unpack(tt(as.numeric(draws[s, ])))
          ve <- new.env(parent = prog$meta$static_parent)
          for (v in names(up_s$ph)) ve[[v]] <- jtp_arr(up_s$ph[[v]], ir$vars[[v]]$dims %||% length(ir$values[[v]]))
          for (psp in pre_steps) {
            if (identical(psp$type, "determ")) torch_prog_eval_step(psp, ve, prog$meta$dists, ir)
          }
          av <- lapply(sp_obs$args, eval_arg_num, ve = ve)
          dn <- sp_obs$dist
          cdf_s <- switch(dn,
            dnorm = stats::pnorm(y_obs, mean = av$mean %||% av[[1L]], sd = av$sd %||% av[[2L]]),
            dlnorm = stats::plnorm(y_obs, meanlog = av$meanlog %||% av[[1L]], sdlog = av$sdlog %||% av[[2L]]),
            dexp = stats::pexp(y_obs, rate = av$rate %||% av[[1L]]),
            dgamma = stats::pgamma(y_obs, shape = av$shape %||% av[[1L]], scale = av$scale %||% av[[2L]]),
            dbeta = stats::pbeta(y_obs, shape1 = av$shape1 %||% av[[1L]], shape2 = av$shape2 %||% av[[2L]]),
            dweib = stats::pweibull(y_obs, shape = av$shape %||% av[[1L]], scale = av$scale %||% av[[2L]]),
            dunif = stats::punif(y_obs, min = av$min %||% av[[1L]], max = av$max %||% av[[2L]]),
            dt = {
              df_v <- av$df %||% av[[1L]]
              mu_v <- av$mu %||% av[[2L]]
              sg_v <- av$sigma %||% av[[3L]]
              stats::pt((y_obs - mu_v) / sg_v, df = df_v)
            },
            dbern_logit = {
              p1 <- stats::plogis(av$eta %||% av[[1L]])
              ifelse(y_obs == 0, u_jit * (1 - p1), (1 - p1) + u_jit * p1)
            },
            dbern_probit = {
              p1 <- stats::pnorm(av$eta %||% av[[1L]])
              ifelse(y_obs == 0, u_jit * (1 - p1), (1 - p1) + u_jit * p1)
            },
            dbern = {
              p1 <- av$prob %||% av[[1L]]
              ifelse(y_obs == 0, u_jit * (1 - p1), (1 - p1) + u_jit * p1)
            },
            dpois_log = {
              lam <- exp(av$eta %||% av[[1L]])
              stats::ppois(y_obs - 1, lam) + u_jit * stats::dpois(y_obs, lam)
            },
            dpois = {
              lam <- av$lambda %||% av[[1L]]
              stats::ppois(y_obs - 1, lam) + u_jit * stats::dpois(y_obs, lam)
            },
            dbin_logit = {
              sz <- av$size %||% av[[1L]]
              p1 <- stats::plogis(av$eta %||% av[[2L]])
              stats::pbinom(y_obs - 1, size = sz, prob = p1) + u_jit * stats::dbinom(y_obs, size = sz, prob = p1)
            },
            dnbinom = {
              mu_nb <- av$mu %||% av[[1L]]
              sz_nb <- av$size %||% av[[2L]]
              stats::pnbinom(y_obs - 1, size = sz_nb, mu = mu_nb) + u_jit * stats::dnbinom(y_obs, size = sz_nb, mu = mu_nb)
            },
            NULL
          )
          if (is.null(cdf_s)) break
          cdf_mat[s, ] <- pmin(pmax(cdf_s, 0), 1)
        }
      })
      if (!anyNA(cdf_mat)) {
        pit_vals <- colSums(w_loo * cdf_mat)
      }
    }
  }

  # 一般階層／潛在模式：以單位層級 LOO 預測對數概似之重複抽樣預測偏差分位（posterior predictive deviance rank）評估校準
  pit_kind <- "cdf"
  if (is.null(pit_vals)) {
    pit_kind <- "loo_deviance_rank"
    # 各單位對數概似在後驗抽樣間之 LOO 自正規化基準排名：偵測系統性離群與過度/不足離散單位
    ll_mean <- colSums(w_loo * log_lik)
    ecdf_ll <- stats::ecdf(ll_mean)
    u_jit <- if (isTRUE(randomized)) (stats::runif(n_u) - 0.5) / n_u else 0
    pit_vals <- pmin(pmax(ecdf_ll(ll_mean) - 0.5 / n_u + u_jit, 1e-6), 1 - 1e-6)
  }

  ks <- suppressWarnings(stats::ks.test(pit_vals, "punif", 0, 1))
  structure(list(
    pit = as.numeric(pit_vals),
    kind = pit_kind,
    randomized = isTRUE(randomized),
    mean = mean(pit_vals),
    sd = stats::sd(pit_vals),
    ks_stat = unname(ks$statistic),
    ks_p_value = ks$p.value
  ), class = "jaba_pit")
}

#' @export
print.jaba_pit <- function(x, ...) {
  cat(sprintf("jaba_pit (%s): N = %d, mean = %.3f (target 0.500), SD = %.3f (target 0.289), KS = %.4f (p = %.4g)\n",
    x$kind, length(x$pit), x$mean, x$sd, x$ks_stat, x$ks_p_value))
  invisible(x)
}

#' Importance-sampling check of the inner Laplace approximation
#'
#' At the fitted outer parameters, draws the latent variables of each unit from its Laplace
#' approximation (or a defensive Gaussian / \eqn{t_6} mixture), computes log importance ratios
#' \eqn{\log p(y_u, z_s \mid \hat\theta) - \log q_u(z_s)}, and passes the draws-by-units matrix to
#' [jaba_psis()]. Reports one Pareto \eqn{\hat{k}} per unit and the importance-sampling correction
#' \eqn{\Delta} to the Laplace log marginal likelihood with its Monte Carlo SE.
#'
#' Available for the block-diagonal torch Laplace backend (independent units) and for `|> laplace()`
#' on top of `|> integrate()` (backend `"torch_laplace_quad"`), where the whole Laplace layer is one
#' importance-sampling problem (one Pareto \eqn{\hat{k}}). For crossed designs (backend
#' `"torch_laplace_schur"`) the small-block side is integrated by Gauss-Hermite quadrature and the shared
#' side by importance sampling, and \eqn{\Delta} is taken against the fitted joint Laplace value;
#' `delta_inner_layer` is the part that comes from the small-block side.
#'
#' @param fit A `jaba_torch_fit` from [jaba_fit()] with a `laplace()` layer.
#' @param S Number of draws per unit.
#' @param proposal `"defensive_t6"` (default) or `"gaussian"`.
#' @param seed Random seed for the draws.
#' @param shift If `TRUE`, also report how far the correction would move the estimates: the corrected
#'   objective is \eqn{-\log p - \Delta(\phi)}, so one Newton step moves \eqn{\hat\phi} by
#'   \eqn{V \nabla\Delta}, with `V = fit$vcov`. \eqn{\nabla\Delta} is a central difference (step 0.05 SE) with the
#'   same seed at every point; this costs `2 * length(fit$par)` more checks. Adds `grad_delta`, `shift` and
#'   `shift_sd` (shift in SE units).
#' @param shift_tol With `shift = TRUE`, `advise` is also `TRUE` when any `|shift_sd|` exceeds this (default 0.1).
#' @return A list of class `jaba_laplace_check` with `delta`, `delta_se`, `delta_unit`, `pareto_k`,
#'   `n_eff`, `k_threshold`, `n_high_k`, and `advise` (`TRUE` when any \eqn{\hat{k}} is above the
#'   threshold or \eqn{|\Delta| > 2} SE, or with `shift = TRUE` when the shift exceeds `shift_tol` SE).
#' @export
jaba_laplace_check <- function(fit, S = 200L, proposal = c("defensive_t6", "gaussian"), seed = 20261213L,
                               shift = FALSE, shift_tol = 0.1) {
  proposal <- match.arg(proposal)
  r <- laplace_check_at(fit, S = S, proposal = proposal, seed = seed)
  if (isTRUE(shift)) {
    sh <- laplace_check_shift(fit, r$delta, S = S, proposal = proposal, seed = seed)
    r[names(sh)] <- sh
    r$shift_tol <- shift_tol
    r$advise <- isTRUE(r$advise) || isTRUE(any(abs(r$shift_sd) > shift_tol))
  }
  r
}

# 在 fit$par 做一次 IS 檢查（三種後端：塊對角、integrate 上的 laplace、交叉）
laplace_check_at <- function(fit, S, proposal, seed) {
  ob <- fit$objective
  if (is.function(ob$env$laplace_is_check)) {
    r <- ob$env$laplace_is_check(as.numeric(fit$par), S = S, proposal = proposal, seed = seed)
    r$n_high_k <- sum(r$pareto_k > r$k_threshold, na.rm = TRUE)
    r$advise <- r$n_high_k > 0L || abs(r$delta) > 2 * r$delta_se
    class(r) <- "jaba_laplace_check"
    return(r)
  }
  if (!is.null(lq_schur_info(fit))) {
    r <- lq_schur_is_check(fit, S = S, proposal = proposal, seed = seed)
    r$n_high_k <- sum(r$pareto_k > r$k_threshold, na.rm = TRUE)
    r$advise <- r$n_high_k > 0L || abs(r$delta) > 2 * r$delta_se
    tot <- abs(r$delta_inner_layer) + abs(r$delta_shared_layer)
    r$dominant_layer <- if (abs(r$delta_inner_layer) >= abs(r$delta_shared_layer)) "unit" else "shared"
    r$dominant_share <- if (tot > 0) max(abs(r$delta_inner_layer), abs(r$delta_shared_layer)) / tot else NA_real_
    r$suggest_integrate <- if (isTRUE(r$advise) && r$dominant_layer == "unit") r$layer_vars$unit else character()
    class(r) <- "jaba_laplace_check"
    return(r)
  }
  inner_obj <- ob
  if (!is.function(inner_obj$is_check)) {
    stop(sprintf("jaba_laplace_check: not available for the %s backend (needs a block-diagonal Laplace layer)",
      fit$backend %||% "current"), call. = FALSE)
  }
  r <- inner_obj$is_check(as.numeric(fit$par), S = S, proposal = proposal, seed = seed)
  r$n_high_k <- sum(r$pareto_k > r$k_threshold, na.rm = TRUE)
  r$advise <- r$n_high_k > 0L || abs(r$delta) > 2 * r$delta_se
  class(r) <- "jaba_laplace_check"
  r
}

# IS 修正會讓估計值移多少（TE80、TD52；和 quad_stability_check 的位移同一個想法）。修正後的目標是 nll − Δ(φ)，
# 在估計值上梯度多了 −∇Δ，一步 Newton 走 δ = V ∇Δ（V 是 fit$vcov）。∇Δ 用中央差分，每一點用同一個種子
# （共同亂數，Δ 是 φ 的平滑函數），步長 h_j = 0.05 SE_j。成本是 2d 次 IS 檢查
laplace_check_shift <- function(fit, delta0, S, proposal, seed, h_frac = 0.05) {
  V <- fit$vcov
  p0 <- fit$par
  d <- length(p0)
  if (is.null(V) || any(!is.finite(V)) || d == 0L) {
    warning("jaba_laplace_check(shift = TRUE): the fit has no finite vcov; no shift reported", call. = FALSE)
    return(list(shift = NULL, shift_sd = NULL))
  }
  se <- sqrt(pmax(diag(V), 0))
  at <- function(p) {
    f2 <- fit
    f2$par <- stats::setNames(p, names(p0))
    laplace_check_at(f2, S = S, proposal = proposal, seed = seed)$delta
  }
  g <- numeric(d)
  for (j in seq_len(d)) {
    h <- h_frac * max(se[j], 1e-6)
    e <- replace(numeric(d), j, h)
    g[j] <- (at(as.numeric(p0) + e) - at(as.numeric(p0) - e)) / (2 * h)
  }
  # 求了 2d 次之後把物件的內層狀態放回估計值（IS 檢查會移動內層眾數的快取）
  invisible(laplace_check_at(fit, S = S, proposal = proposal, seed = seed))
  nm <- make.unique(names(p0) %||% paste0("p", seq_len(d)), sep = "_")
  sh <- as.numeric(V %*% g)
  names(g) <- names(sh) <- nm
  list(grad_delta = g, shift = sh, shift_sd = stats::setNames(sh / se, nm), shift_h_frac = h_frac)
}

#' @export
print.jaba_laplace_check <- function(x, ...) {
  cat(sprintf("Laplace IS check (%d draws per unit, %s proposal, PSIS via %s)\n", x$S, x$proposal, x$engine))
  cat(sprintf("  correction to log p(y | theta): %.4f (MC SE %.4f)\n", x$delta, x$delta_se))
  cat(sprintf("  Pareto k: max %.2f, %d of %d units above %.2f\n", max(x$pareto_k, na.rm = TRUE), x$n_high_k,
    length(x$pareto_k), x$k_threshold))
  if (!is.null(x$delta_inner_layer)) {
    cat(sprintf("  from the unit side (%s): %.4f; from the shared side (%s): %.4f\n",
      paste(x$layer_vars$unit, collapse = ", "), x$delta_inner_layer,
      paste(x$layer_vars$shared, collapse = ", "), x$delta_shared_layer))
  }
  if (!is.null(x$shift_sd)) {
    j <- which.max(abs(x$shift_sd))
    cat(sprintf("  the correction would move the estimates by up to %.2f SE (%s); threshold %.2f\n",
      abs(x$shift_sd[j]), names(x$shift_sd)[j], x$shift_tol))
  }
  if (isTRUE(x$advise)) {
    if (!is.null(x$delta_inner_layer) && abs(x$delta_inner_layer) >= abs(x$delta_shared_layer)) {
      cat(sprintf("  -> %.0f%% of the correction comes from the unit side; consider `%s |> integrate()` instead of |> laplace()\n",
        100 * abs(x$delta_inner_layer) / (abs(x$delta_inner_layer) + abs(x$delta_shared_layer)),
        paste(x$layer_vars$unit, collapse = "`, `")))
    } else if (!is.null(x$delta_inner_layer)) {
      cat(sprintf("  -> %.0f%% of the correction comes from the shared side (%s); an IS correction or MCMC is needed there\n",
        100 * abs(x$delta_shared_layer) / (abs(x$delta_inner_layer) + abs(x$delta_shared_layer)),
        paste(x$layer_vars$shared, collapse = ", ")))
    } else {
      cat("  -> the Laplace layer may be inaccurate here; consider quadrature() or an IS correction\n")
    }
  }
  invisible(x)
}

# GVA 擬合、潛在層只有 integrate()：log p(y_u | ψ_s) 用 `points` 點的 AGHQ，中心固定在 ψ̂ 的眾數，
# 和 ML 擬合用自己的目標函數（中心凍結在 ψ̂）同一個規則（第九輪）。以前 GVA 用固定在 ψ̂ 的變分 q 做重要性抽樣，
# 抽樣離 ψ̂ 遠時每人差到 1.7，`points` 也被忽略
log_lik_quad_fn <- function(fit, points) {
  if (!identical(fit$method, "gva") || is.null(fit$program$meta$ir$layer)) return(NULL)
  lay <- fit$program$meta$ir$layer$vars
  if (length(lay$sr) == 0L || length(lay$random) > 0L || length(lay$marginalize) > 0L) return(NULL)
  q_obj <- torch_quad_obj(fit$program, points = points, adaptive = TRUE, he_mode = "none")
  q_obj$refresh_centers(as.numeric(fit$par))
  q_obj$env$unit_ll_t
}
