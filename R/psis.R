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
