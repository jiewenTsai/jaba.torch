# 三步法（Vermunt 2010）的第二步：從第一步（只有測量模型的 LCA）的後驗類別機率指派類別並算分類誤差矩陣

#' Classify units after a latent class fit (step 2 of the three-step approach)
#'
#' Takes a fit with one `|> enumerate()` categorical latent variable (a latent class measurement model),
#' or a two-step `cut()` fit (its stage-1 fit is used), assigns each unit to its modal class
#' \eqn{W_i = \arg\max_c P(X = c \mid Y_i)} and computes the classification error matrix
#' \deqn{d_{cs} = P(W = s \mid X = c) = \sum_i P(X = c \mid Y_i) 1\{W_i = s\} / \sum_i P(X = c \mid Y_i).}
#' The third step (bias-adjusted ML, Vermunt 2010) is an ordinary model with `dmat` and `W` as data:
#' `cls ~ categorical(logit = ...) |> enumerate()` and `W ~ categorical(dmat[cls, ])`. Its standard errors
#' treat `dmat` as known (Bakk, Oberski & Vermunt 2014 propagate its uncertainty; `vcov` is returned for
#' that). The BCH weighting (Bolck, Croon & Hagenaars 2004) needs negative case weights and is not
#' available; the two-step `cut()` estimator (Bakk & Kuha 2018) is the recommended alternative.
#'
#' @param fit A `jaba_torch_fit` with one `|> enumerate()` latent variable, or a `jaba_torch_cut` fit.
#' @return A list with `W` (integer modal class per unit), `dmat` (`K x K`, row `c` is
#'   \eqn{P(W = \cdot \mid X = c)}), `post` (`N x K` posterior class probabilities), `entropy_r2`,
#'   `par` and `vcov` of the measurement fit.
#' @export
jaba_lca_classify <- function(fit) {
  if (inherits(fit, "jaba_torch_cut")) fit <- fit$modular$stage1
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_lca_classify: `fit` must be a `jaba_torch_fit` (a latent class fit) or a `jaba_torch_cut` fit", call. = FALSE)
  }
  post <- fit$report$post_class
  if (is.null(post) || !is.matrix(post) || ncol(post) < 2L) {
    stop(paste0("jaba_lca_classify: `fit` has no posterior class probabilities; it needs one categorical latent ",
      "variable with |> enumerate() (a latent class model)"), call. = FALSE)
  }
  K <- ncol(post)
  N <- nrow(post)
  W <- max.col(post, ties.method = "first")
  hard <- matrix(0, N, K)
  hard[cbind(seq_len(N), W)] <- 1
  dmat <- crossprod(post, hard) / colSums(post)
  ent <- -sum(post * log(pmax(post, 1e-300)))
  list(W = as.integer(W), dmat = unname(dmat), post = post, entropy_r2 = 1 - ent / (N * log(K)),
    par = fit$par, vcov = fit$vcov)
}
