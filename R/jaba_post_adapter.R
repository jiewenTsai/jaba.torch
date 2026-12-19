# Layer 3 配接層（jaba_elgm / jaba_cut_bayes / jaba_smi → Layer 2 jaba_posterior）
# 將此檔獨立於 R/torch_post.R，以確保 Layer 2（torch_internal / torch_densities / torch_post）
# 對 jaba 內部契約零相依，可隨時抽離為獨立 R 套件。

elgm_nodes_and_weights <- function(fit) {
  model <- fit$model
  tr <- outer_transform(model$lower, model$upper)
  nw <- if (inherits(fit$quad, "aghq")) aghq::get_nodesandweights(fit$quad) else fit$quad$nodesandweights
  d_phi <- length(model$obj$par)
  theta_cols <- grep("^theta", names(nw))
  if (length(theta_cols) == 0L) theta_cols <- seq_len(d_phi)
  u_mat <- as.matrix(nw[, theta_cols, drop = FALSE])
  n_g <- nrow(u_mat)
  phi_mat <- matrix(0, nrow = n_g, ncol = d_phi)
  for (g in seq_len(n_g)) {
    phi_mat[g, ] <- tr$to_x(as.numeric(u_mat[g, ]))
  }
  lw <- log(abs(nw$weights)) + nw$logpost_normalized
  sg <- sign(nw$weights)
  ok <- is.finite(lw) & is.finite(sg) & (abs(nw$weights) > 0)
  top <- max(lw[ok])
  w_raw <- numeric(n_g)
  w_raw[ok] <- sg[ok] * exp(lw[ok] - top)
  w_norm <- w_raw / sum(w_raw)
  list(phi_nodes = phi_mat, w = w_norm)
}

post_sir_weights <- function(w) {
  w_num <- as.numeric(w)
  if (length(w_num) == 0L || all(is.finite(w_num) & w_num >= 0)) return(NULL)
  wp <- ifelse(is.finite(w_num) & w_num > 0, w_num, 0)
  s <- sum(wp)
  if (is.finite(s) && s > 0) wp / s else rep(1 / length(w_num), length(w_num))
}

jaba_post_from_cut <- function(fit) {
  md <- fit$modular
  if (!identical(md$method, "cut_elgm_deterministic")) {
    stop("jaba_post: `jaba_cut_bayes` must be fitted with `cut(mode = \"deterministic\")`", call. = FALSE)
  }
  lumos_posterior(
    phi_nodes = md$cond_mean,
    phi_weights = md$w1,
    phi_names = md$par_names,
    phi_scales = lapply(seq_along(md$par_names), function(j) md$cond_sd[, j]),
    sir_weights = post_sir_weights(md$w1)
  )
}

jaba_post_from_smi <- function(fit, eta) {
  if (!is.numeric(eta) || length(eta) != 1L || !is.finite(eta) || eta < 0 || eta > 1) {
    stop("jaba_post: `eta` must be a single number in [0, 1]", call. = FALSE)
  }
  md <- fit$fit$modular
  hit <- which(abs(fit$eta - eta) < 1e-12)
  w_eta <- if (length(hit) > 0L) {
    fit$weights[hit[1L], ]
  } else if (eta == 0) {
    md$w1 / sum(md$w1)
  } else {
    smi_reweight_logz(md$w1, smi_log_ml_matrix(md, eta)[1L, ])
  }
  lumos_posterior(
    phi_nodes = md$cond_mean,
    phi_weights = w_eta,
    phi_names = md$par_names,
    phi_scales = lapply(seq_along(md$par_names), function(j) md$cond_sd[, j]),
    sir_weights = post_sir_weights(w_eta)
  )
}

#' Convert an ELGM, deterministic Cut, or SMI fit into a `lumos` posterior distribution object
#'
#' @param fit A `jaba_torch_fit` (`method = "elgm"`), `jaba_torch_cut` (`cut(mode = "deterministic")`),
#'   `jaba_smi`, `jaba_bayes`, or `jaba_cut_bayes` object.
#' @param include_latent Logical; include latent/random factors in the posterior object? Default `FALSE`.
#' @param tmc Logical; apply 3rd-order TMC mean shift to latent factors when `include_latent = TRUE`? Default `FALSE`.
#' @param eta Optional scalar SMI learning rate in `[0, 1]` when `fit` is a `jaba_smi` object.
#' @return A `jaba_posterior` (`lumos` distribution) supporting `$sample()`, `$log_prob()`, `$cdf()`, `$icdf()`, and `$marginal()`.
#' @export
jaba_post <- function(fit, include_latent = FALSE, tmc = FALSE, eta = NULL) {
  if (inherits(fit, "jaba_torch_cut") || inherits(fit, "jaba_cut_bayes")) {
    return(jaba_post_from_cut(fit))
  }
  if (inherits(fit, "jaba_smi")) {
    return(jaba_post_from_smi(fit, eta = eta %||% fit$eta[1L]))
  }
  if (inherits(fit, "jaba_torch_fit") && !inherits(fit, "jaba_bayes")) {
    has_quad_nw <- identical(fit$method, "elgm") && !is.null(fit$quad$nodesandweights)
    has_mcmc_dm <- identical(fit$method, "elgm") && !is.null(fit$mcmc$draws_mat)
    if (!has_quad_nw && !has_mcmc_dm) {
      stop("jaba_post: pure-torch `jaba_torch_fit` requires `method = \"elgm\"` / `\"mala\"` (or deterministic `cut()` / `jaba_smi()`)",
        call. = FALSE)
    }
    d_phi <- length(fit$par)
    if (has_mcmc_dm) {
      phi_mat <- fit$mcmc$draws_mat
      if (isTRUE(include_latent) && nrow(phi_mat) > 250L) {
        idx_sub <- unique(round(seq(1, nrow(phi_mat), length.out = 250L)))
        phi_mat <- phi_mat[idx_sub, , drop = FALSE]
      }
      w_norm <- rep(1 / nrow(phi_mat), nrow(phi_mat))
    } else {
      nw <- fit$quad$nodesandweights
      raw_lnc <- fit$quad$lognormconst %||% fit$log_normconst
      w_norm <- nw$weights * exp(nw$logpost - raw_lnc)
      w_norm <- w_norm / sum(w_norm)
      u_mat <- as.matrix(nw[, paste0("theta", seq_len(d_phi)), drop = FALSE])
      id_lo <- fit$objective$lower %||% rep(-Inf, d_phi)
      id_hi <- fit$objective$upper %||% rep(Inf, d_phi)
      phi_mat <- if (any(is.finite(id_lo) | is.finite(id_hi))) {
        tr_u <- outer_transform(id_lo, id_hi)
        xm <- t(apply(u_mat, 1L, tr_u$to_x))
        if (d_phi == 1L) matrix(xm, ncol = 1L) else xm
      } else {
        u_mat
      }
    }
    phi_names <- make.unique(names(fit$par), sep = "_")
    psi_names <- character(0)
    psi_locs <- NULL
    psi_scales <- NULL
    if (isTRUE(include_latent) && !is.null(fit$objective) && is.function(fit$objective$report)) {
      rep0 <- fit$objective$report(phi_mat[1L, ])
      if (!is.null(rep0$mode) && is.list(rep0$mode)) {
        psi_names <- names(rep0$mode)
        n_g <- nrow(phi_mat)
        psi_locs <- lapply(psi_names, \(nm) matrix(0, nrow = length(rep0$mode[[nm]]), ncol = n_g))
        names(psi_locs) <- psi_names
        psi_scales <- lapply(psi_names, \(nm) matrix(1e-3, nrow = length(rep0$mode[[nm]]), ncol = n_g))
        names(psi_scales) <- psi_names
        for (g in seq_len(n_g)) {
          rg <- fit$objective$report(phi_mat[g, ])
          src_m <- if (isTRUE(tmc) && !is.null(rg$tmc_mean)) rg$tmc_mean else rg$mode
          for (nm in psi_names) {
            psi_locs[[nm]][, g] <- as.numeric(src_m[[nm]])
            if (!is.null(rg$sd[[nm]])) psi_scales[[nm]][, g] <- pmax(as.numeric(rg$sd[[nm]]), 1e-6)
          }
        }
      }
    }
    return(lumos_posterior(
      phi_nodes = phi_mat,
      phi_weights = w_norm,
      phi_names = phi_names,
      psi_names = psi_names,
      psi_locs = psi_locs,
      psi_scales = psi_scales,
      sir_weights = post_sir_weights(w_norm)
    ))
  }
  if (!inherits(fit, "jaba_bayes") || is.null(fit$quad)) {
    stop("jaba_post: requires a `jaba_bayes` (from `jaba_elgm()`), `jaba_cut_bayes`, or `jaba_smi` result",
      call. = FALSE)
  }
  if (isTRUE(tmc) && !isTRUE(include_latent)) {
    stop("jaba_post: `tmc = TRUE` requires `include_latent = TRUE`", call. = FALSE)
  }
  model <- fit$model
  nw_info <- elgm_nodes_and_weights(fit)
  phi_mat <- nw_info$phi_nodes
  w_norm <- nw_info$w
  d_phi <- ncol(phi_mat)
  n_g <- nrow(phi_mat)

  phi_names <- fit$summary$par %||% names(model$obj$par) %||% paste0("phi", seq_len(d_phi))
  phi_scales <- if (isTRUE(fit$k == 1L) && !is.null(fit$summary$sd)) as.list(fit$summary$sd) else NULL
  phi_eval_mat <- phi_mat
  if (isTRUE(fit$k == 1L) && n_g == 1L && !is.null(fit$summary$mean) && all(is.finite(fit$summary$mean))) {
    phi_mat[1L, ] <- as.numeric(fit$summary$mean)
  }

  psi_names <- character(0)
  psi_locs <- NULL
  psi_scales <- NULL
  if (isTRUE(include_latent)) {
    rnd <- model$layers$random
    if (length(rnd) == 0L) {
      stop("jaba_post: `include_latent = TRUE` requires a Laplace random-effects layer", call. = FALSE)
    }
    obj_use <- model$obj
    tmb_use <- model$tmb_obj %||% model$obj
    use_tmc <- isTRUE(tmc)
    if (use_tmc && !is.function(obj_use$env$tmc_shift)) {
      stop("jaba_post: `tmc = TRUE` requires a torch Laplace backend (laplace_engine = \"torch\")", call. = FALSE)
    }
    psi_names <- as.character(rnd)
    psi_locs <- stats::setNames(vector("list", length(psi_names)), psi_names)
    psi_scales <- stats::setNames(vector("list", length(psi_names)), psi_names)
    for (nm in psi_names) {
      n_el <- length(model$idx[[nm]])
      psi_locs[[nm]] <- matrix(0, nrow = n_el, ncol = n_g)
      psi_scales[[nm]] <- matrix(0, nrow = n_el, ncol = n_g)
    }
    for (g in seq_len(n_g)) {
      phi_g <- as.numeric(phi_eval_mat[g, ])
      names(phi_g) <- names(obj_use$par)
      pl <- obj_use$env$parList(phi_g)
      tm <- if (use_tmc) obj_use$env$tmc_shift(phi_g) else NULL
      off_tm <- 0L
      for (nm in psi_names) {
        n_el <- length(model$idx[[nm]])
        loc_g <- as.numeric(pl[[nm]][model$idx[[nm]]])
        if (!is.null(tm) && !is.null(tm$shift)) {
          loc_g <- loc_g + tm$shift[off_tm + seq_len(n_el)]
        }
        psi_locs[[nm]][, g] <- loc_g
        off_tm <- off_tm + n_el
      }
      if (!is.null(tm) && !is.null(tm$sd)) {
        off <- 0L
        for (nm in psi_names) {
          n_el <- length(model$idx[[nm]])
          psi_scales[[nm]][, g] <- tm$sd[off + seq_len(n_el)]
          off <- off + n_el
        }
      } else {
        h_inv_diag <- tryCatch({
          invisible(tmb_use$fn(phi_g))
          h_sp <- tmb_use$env$spHess(tmb_use$env$last.par, random = TRUE)
          Matrix::diag(Matrix::solve(h_sp))
        }, error = function(e) NULL)
        if (!is.null(h_inv_diag) && length(h_inv_diag) > 0L) {
          off <- 0L
          for (nm in psi_names) {
            n_el <- length(model$idx[[nm]])
            psi_scales[[nm]][, g] <- sqrt(pmax(as.numeric(h_inv_diag[off + seq_len(n_el)]), 1e-12))
            off <- off + n_el
          }
        } else {
          for (nm in psi_names) {
            psi_scales[[nm]][, g] <- 1e-3
          }
        }
      }
    }
  }

  lumos_posterior(
    phi_nodes = phi_mat,
    phi_weights = w_norm,
    phi_names = phi_names,
    psi_names = psi_names,
    psi_locs = psi_locs,
    psi_scales = psi_scales,
    phi_scales = phi_scales,
    sir_weights = post_sir_weights(w_norm)
  )
}

jaba_posterior_from_elgm <- jaba_post

#' @export
as.matrix.jaba_posterior <- function(x, n = 1000L, par = NULL, ...) {
  if (!is.null(par)) {
    mat <- vapply(par, function(nm) {
      as.numeric(torch::as_array(x$marginal(nm)$sample(as.integer(n))))
    }, numeric(as.integer(n)))
    colnames(mat) <- par
    return(mat)
  }
  mat <- as.matrix(torch::as_array(x$sample(as.integer(n))))
  if (ncol(mat) == length(x$phi_names) && length(x$psi_names) == 0L) {
    colnames(mat) <- x$phi_names
  }
  mat
}

as_matrix_post <- as.matrix.jaba_posterior

as_draws_df_post <- function(post, n = 1000L, par = NULL) {
  mat <- as.matrix.jaba_posterior(post, n = n, par = par)
  df <- as.data.frame(mat)
  if (requireNamespace("posterior", quietly = TRUE)) {
    return(posterior::as_draws_df(df))
  }
  df$.chain <- 1L
  df$.iteration <- seq_len(nrow(df))
  df$.draw <- seq_len(nrow(df))
  df
}

as_mcmc_post <- function(post, n = 1000L, par = NULL) {
  mat <- as.matrix.jaba_posterior(post, n = n, par = par)
  if (requireNamespace("coda", quietly = TRUE)) {
    return(coda::mcmc(mat))
  }
  attr(mat, "mcpar") <- c(1, nrow(mat), 1)
  class(mat) <- "mcmc"
  mat
}
