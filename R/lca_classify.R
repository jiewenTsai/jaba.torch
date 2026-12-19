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
#' @param fit A `jaba_torch_fit` with `|> enumerate()` latent variable(s), or a `jaba_torch_cut` fit.
#' @param var Optional character name of a specific `|> enumerate()` variable when the model has multiple
#'   discrete latent variables (e.g. two-level hierarchical LCA or independent multi-factor LCA).
#' @return A list with `W` (integer modal class vector, or `N x T` integer matrix for `markov()` LTA),
#'   `dmat` (`K x K`, row `c` is \eqn{P(W = \cdot \mid X = c)}), `post` (posterior class probabilities),
#'   `entropy_r2`, `par` and `vcov` of the measurement fit (or a named list of such lists when `fit` has
#'   multiple independent `|> enumerate()` variables and `var` is `NULL`).
#' @export
jaba_lca_classify <- function(fit, var = NULL) {
  if (inherits(fit, "jaba_torch_cut")) fit <- fit$modular$stage1
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_lca_classify: `fit` must be a `jaba_torch_fit` (a latent class fit) or a `jaba_torch_cut` fit", call. = FALSE)
  }
  classify_one <- function(post_arr) {
    if (length(dim(post_arr)) == 3L) {
      d3 <- dim(post_arr)
      K <- d3[3L]
      if (K < 2L) stop("jaba_lca_classify: need at least 2 classes", call. = FALSE)
      P2 <- matrix(post_arr, nrow = d3[1L] * d3[2L], ncol = K)
      N <- nrow(P2)
      W_flat <- max.col(P2, ties.method = "first")
      W <- matrix(as.integer(W_flat), nrow = d3[1L], ncol = d3[2L])
      hard <- matrix(0, N, K)
      hard[cbind(seq_len(N), W_flat)] <- 1
      dmat <- crossprod(P2, hard) / colSums(P2)
      ent <- -sum(P2 * log(pmax(P2, 1e-300)))
      return(list(W = W, dmat = unname(dmat), post = post_arr, entropy_r2 = 1 - ent / (N * log(K)),
        par = fit$par, vcov = fit$vcov))
    }
    if (!is.matrix(post_arr) || ncol(post_arr) < 2L) {
      stop(paste0("jaba_lca_classify: `fit` has no posterior class probabilities; it needs a categorical latent ",
        "variable with |> enumerate() (a latent class model)"), call. = FALSE)
    }
    K <- ncol(post_arr)
    N <- nrow(post_arr)
    W <- max.col(post_arr, ties.method = "first")
    hard <- matrix(0, N, K)
    hard[cbind(seq_len(N), W)] <- 1
    dmat <- crossprod(post_arr, hard) / colSums(post_arr)
    ent <- -sum(post_arr * log(pmax(post_arr, 1e-300)))
    list(W = as.integer(W), dmat = unname(dmat), post = post_arr, entropy_r2 = 1 - ent / (N * log(K)),
      par = fit$par, vcov = fit$vcov)
  }

  if (!is.null(var)) {
    if (!is.character(var) || length(var) != 1L || !nzchar(var)) {
      stop("jaba_lca_classify: `var` must be a single non-empty variable name", call. = FALSE)
    }
    pc_map <- fit$report$post_class_all
    if (is.null(pc_map) && is.list(fit$report$post_class)) pc_map <- fit$report$post_class
    if (!is.null(pc_map) && var %in% names(pc_map)) {
      return(classify_one(pc_map[[var]]))
    }
    stop(sprintf("jaba_lca_classify: discrete latent variable `%s` not found in `fit$report`", var), call. = FALSE)
  }

  post <- fit$report$post_class
  if (is.list(post) && !is.data.frame(post)) {
    if (length(post) == 0L) {
      stop("jaba_lca_classify: `fit` has no posterior class probabilities", call. = FALSE)
    }
    return(lapply(post, classify_one))
  }
  if (is.null(post)) {
    stop(paste0("jaba_lca_classify: `fit` has no posterior class probabilities; it needs one categorical latent ",
      "variable with |> enumerate() (a latent class model)"), call. = FALSE)
  }
  classify_one(post)
}
