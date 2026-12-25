# PSIS 診斷的統一入口（2026-12-13，P0-1）
#
# 所有重要性抽樣的診斷（外層 SIR、ψ 層 IS-Laplace、之後的內層 IS 與 GVA 檢查）都走這裡，優先交給
# loo::psis()（Vehtari et al., Pareto smoothed importance sampling），讓 k̂ 的門檻、平滑權重與 ESS 和 Stan
# 生態一致。沒有安裝 loo 時退回 posterior::pareto_khat()，兩者都沒有時才用內建的 Zhang & Stephens 估計。
#
# log_ratios 可以是長度 S 的向量，也可以是 S × B 矩陣：每一欄是一個區塊（例如一位受試者），各自得到一個 k̂。
# 高維潛在向量要照結構切成低維區塊再送進來：整個 J + K 維一起抽時 k̂ 幾乎一定大於 0.7，量到的是
# 「這次抽樣不可靠」，不是「Laplace 不準」。

#' Pareto smoothed importance sampling diagnostics
#'
#' Computes Pareto \eqn{\hat{k}}, smoothed importance weights and effective sample sizes for one or
#' more sets of log importance ratios, using [loo::psis()] when the `loo` package is installed.
#'
#' **When it applies.** No fit of this package calls it: `jaba_fit()` and `jaba_draws()` do not use importance weights
#' that need smoothing. Use it when you have draws from one distribution and want expectations under another, and can
#' compute both log densities for every draw: `log_ratios` is then the log density of the target minus that of the
#' distribution the draws came from. Examples are draws from a normal approximation at the mode (`coef()`, `vcov()`) to
#' be reweighted to the posterior, or posterior draws to be reweighted to a posterior without one person. A
#' \eqn{\hat{k}} above `k_threshold` says that the reweighted results are not reliable; it does not say how accurate the
#' approximation is for its own purpose. For high-dimensional latent vectors, give one column per independent block
#' (for example per person), not one ratio for the whole vector.
#'
#' @param log_ratios Numeric vector of length `S`, or an `S x B` matrix with one column per block
#'   (for example one column per person). Non-finite values count as zero weight.
#' @param r_eff Relative efficiency of the draws (1 for independent draws), recycled over blocks.
#' @return A list with `pareto_k` (length `B`), `n_eff` (length `B`), `log_weights` (`S x B`,
#'   normalized per column), `k_threshold` (\eqn{\min(1 - 1/\log_{10} S, 0.7)}), `S`, and
#'   `engine` (`"loo"`, `"posterior"` or `"internal"`).
#' @export
jaba_psis <- function(log_ratios, r_eff = 1) {
  lr <- as.matrix(log_ratios)
  storage.mode(lr) <- "double"
  lr[is.na(lr)] <- -Inf
  if (any(lr == Inf)) stop("jaba_psis: a log ratio is +Inf (a draw with infinite weight)", call. = FALSE)
  S <- nrow(lr)
  B <- ncol(lr)
  if (S < 10L) stop("jaba_psis: need at least 10 draws", call. = FALSE)
  k_threshold <- min(1 - 1 / log10(S), 0.7)
  norm_lw <- function(lw) {
    top <- max(lw)
    if (!is.finite(top)) return(rep(-Inf, length(lw)))
    lw - (top + log(sum(exp(lw - top))))
  }
  if (requireNamespace("loo", quietly = TRUE)) {
    ps <- suppressWarnings(loo::psis(lr, r_eff = rep_len(r_eff, B), cores = 1L))
    k <- as.numeric(loo::pareto_k_values(ps))
    lw <- matrix(stats::weights(ps, log = TRUE, normalize = TRUE), S, B)
    n_eff <- as.numeric(loo::psis_n_eff_values(ps))
    engine <- "loo"
  } else {
    lw <- apply(lr, 2L, norm_lw)
    lw <- matrix(lw, S, B)
    n_eff <- apply(lw, 2L, \(l) 1 / sum(exp(2 * l)))
    if (requireNamespace("posterior", quietly = TRUE)) {
      k <- apply(lr, 2L, \(l) {
        f <- is.finite(l)
        if (sum(f) < 10L) return(NA_real_)
        suppressWarnings(posterior::pareto_khat(exp(l[f] - max(l[f])), tail = "right"))
      })
      engine <- "posterior"
    } else {
      k <- apply(lr, 2L, \(l) pareto_k(l[is.finite(l)]))
      engine <- "internal"
    }
  }
  list(pareto_k = as.numeric(k), n_eff = as.numeric(n_eff), log_weights = lw,
    k_threshold = k_threshold, S = S, engine = engine)
}

# jaba_psis() 在沒有 loo 與 posterior 時的備援（平時不用）。
# PSIS 的 Pareto k：最大的 M = min(0.2 S, 3 sqrt(S)) 個權重，超過門檻的部分配廣義 Pareto 分配
# （Zhang & Stephens, 2009 的估計，加上 Vehtari et al., 2024 的弱資訊修正 (M k + 5) / (M + 10)）
pareto_k <- function(lw) {
  n <- length(lw)
  m <- ceiling(min(0.2 * n, 3 * sqrt(n)))
  if (n < 10 || m < 5) return(NA_real_)
  lw <- sort(lw - max(lw))
  cutoff <- lw[n - m]
  x <- exp(lw[(n - m + 1):n]) - exp(cutoff)
  if (all(x <= 0)) return(NA_real_)
  x <- sort(x)
  n_x <- length(x)
  n_grid <- 30 + floor(sqrt(n_x))
  jj <- seq_len(n_grid)
  xstar <- x[floor(n_x / 4 + 0.5)]
  theta <- 1 / x[n_x] + (1 - sqrt(n_grid / (jj - 0.5))) / 3 / xstar
  prof <- vapply(theta, \(th) {
    k <- mean(log1p(-th * x))
    log(-th / k) - k - 1
  }, numeric(1))
  l_theta <- n_x * prof
  w_theta <- exp(l_theta - max(l_theta))
  w_theta <- w_theta / sum(w_theta)
  theta_hat <- sum(theta * w_theta)
  k <- mean(log1p(-theta_hat * x))
  (n_x * k + 10 * 0.5) / (n_x + 10)
}
