# 純 torch 高斯變分 EM 引擎（GVEM：Variational E-step + M-step）
# 支援任意潛在維度 D >= 1（含 3D+ MIRT 等 Gauss-Hermite 求積無法負荷之高維度模式）。
# 支援全共變異數矩陣 (cov = "full", log-Cholesky) 與對角 (cov = "diag")，
# 以及 1D/2D Gauss-Hermite 或高維對偶蒙地卡羅（Antithetic MC / CRN）ELBO 求積。

#' Fit a jaba model using Gaussian Variational EM (GVEM) in pure torch
#'
#' @param model A model from [jaba()] or [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param inits Optional named list of starting values.
#' @param bayes Logical; include priors and parameter transform Jacobians? Default `FALSE`.
#' @param cov Variational covariance per unit: `"full"` (default) or `"diag"`.
#' @param rule Integration rule for E[log p(y, u | psi)]: `"auto"` (GH for D <= 2, antithetic MC for D > 2), `"gh"`, or `"mc"`.
#' @param n_mc Number of antithetic Monte Carlo samples when `rule = "mc"`. Default `16L`.
#' @param gh_points Quadrature points per dimension when `rule = "gh"`. Defaults to `5L` (1D) or `3L` (2D).
#' @param max_iter Maximum alternating VE/VM iterations. Default `80L`.
#' @param e_steps Adam gradient steps per VE-step. Default `15L`.
#' @param m_steps Maximum `nlminb` iterations per VM-step. Default `20L`.
#' @param lr Adam learning rate for variational parameters `(mu, L)`. Default `0.1`.
#' @param tol Relative ELBO & parameter convergence tolerance. Default `1e-5`.
#' @param seed Random seed for Monte Carlo draws (`rule = "mc"`). Default `1L`.
#' @param lower,upper Optional box bounds passed to [stats::nlminb()] in the VM-step.
#' @return An object of class `jaba_torch_fit` with `$elbo`, `$elbo_trace`, and `$variational`.
#' @export
jaba_gvem <- function(model, data, inits = list(), bayes = FALSE,
                      cov = c("full", "diag"), rule = c("auto", "gh", "mc"),
                      n_mc = 16L, gh_points = NULL, max_iter = 80L,
                      e_steps = 15L, m_steps = 20L, lr = 0.1, tol = 1e-5,
                      seed = 1L, lower = NULL, upper = NULL) {
  cov <- match.arg(cov)
  rule <- match.arg(rule)
  t0 <- proc.time()[["elapsed"]]

  chk <- jaba_check(model, data, inits = inits)
  compiled <- chk$compiled
  if (length(chk$symmetry_inits) > 0L) {
    for (nm in names(chk$symmetry_inits)) {
      if (is.null(inits[[nm]])) {
        inits[[nm]] <- chk$symmetry_inits[[nm]]
        if (!any(compiled$ir$row_obs[jaba.ir::ir_var_rows(compiled$ir, nm)])) {
          compiled$ir$values[[nm]] <- as.numeric(inits[[nm]])
        } else {
          compiled <- NULL
        }
      }
    }
  }
  prog <- jaba_torch_program(model, data, inits = inits, bayes = bayes, compiled = compiled)
  ir <- prog$meta$ir

  lat_vars <- c(ir$layer$vars$sr, ir$layer$vars$random)
  if (length(lat_vars) == 0L) {
    stop("jaba_gvem: the model has no continuous latent variables (|> integrate() or |> laplace())",
      call. = FALSE)
  }
  if (length(ir$layer$vars$marginalize) > 0L) {
    stop("jaba_gvem: combined discrete |> enumerate() with GVEM is not supported yet",
      call. = FALSE)
  }

  # 整理所有潛在變數的扁平化配置與散射資訊
  lat_specs <- list()
  off <- 0L
  for (v in lat_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    n_v <- length(idx_v)
    val0 <- as.numeric(ir$values[[v]])
    n_tot <- length(val0)
    sl_pos <- off + seq_len(n_v)
    rem <- setdiff(seq_len(n_tot), idx_v)
    lat_specs[[v]] <- list(
      n_v = n_v,
      n_tot = n_tot,
      idx_v = idx_v,
      sl_pos_t = tl(sl_pos),
      full = (n_v == n_tot && identical(idx_v, seq_len(n_tot))),
      rem = rem,
      rem_t = if (length(rem) > 0L) tt(val0[rem]) else NULL,
      ord_t = if (length(rem) > 0L) tl(order(c(idx_v, rem))) else NULL
    )
    off <- off + n_v
  }
  K <- off

  split_u <- function(u_flat) {
    out <- vector("list", length(lat_vars))
    names(out) <- lat_vars
    for (v in lat_vars) {
      sp <- lat_specs[[v]]
      u_v <- if (length(lat_vars) == 1L && sp$full) u_flat else u_flat$index_select(1L, sp$sl_pos_t)
      if (!sp$full) {
        if (length(sp$rem) > 0L) {
          u_v <- torch::torch_cat(list(u_v, sp$rem_t), dim = 1L)$index_select(1L, sp$ord_t)
        } else {
          u_v <- u_v$index_select(1L, tl(order(sp$idx_v)))
        }
      }
      out[[v]] <- u_v
    }
    out
  }

  # 依 unit_labels 偵測獨立單位 (n_unit x d_u)
  ul <- unit_labels(ir, lat_vars, character(), ir$layer$idx[lat_vars])
  counts <- tabulate(ul$elem_unit, nbins = ul$n_unit)
  is_grouped <- ul$n_unit > 1L && length(unique(counts)) == 1L && !anyNA(ul$elem_unit)

  if (is_grouped) {
    n_unit <- ul$n_unit
    d_u <- as.integer(counts[1L])
    perm <- order(ul$elem_unit)
    inv_perm_t <- tl(order(perm))
    eval_joint <- function(p_t, u_mat) {
      u_flat <- u_mat$reshape(c(-1L))
      if (!identical(perm, seq_len(K))) {
        u_flat <- u_flat$index_select(1L, inv_perm_t)
      }
      prog$eval_total(p_t, split_u(u_flat))
    }
  } else {
    n_unit <- 1L
    d_u <- K
    eval_joint <- function(p_t, u_mat) {
      prog$eval_total(p_t, split_u(u_mat$reshape(c(-1L))))
    }
  }

  # 選擇期望計算規則（Gauss-Hermite 或 對偶 Monte Carlo）
  rule_used <- if (rule == "auto") {
    if (d_u <= 2L) "gh" else "mc"
  } else {
    rule
  }

  if (rule_used == "gh") {
    if (d_u > 2L) {
      stop("jaba_gvem: Gauss-Hermite rule (`rule = \"gh\"`) only supports d_u <= 2; use `rule = \"mc\"`",
        call. = FALSE)
    }
    pts <- gh_points %||% if (d_u == 1L) 5L else 3L
    gh <- gh_rule(pts)
    if (d_u == 1L) {
      Z <- matrix(gh$nodes, ncol = 1L)
      w_vec <- gh$weights
    } else {
      g_idx <- expand.grid(q1 = seq_along(gh$nodes), q2 = seq_along(gh$nodes))
      Z <- cbind(gh$nodes[g_idx$q1], gh$nodes[g_idx$q2])
      w_vec <- gh$weights[g_idx$q1] * gh$weights[g_idx$q2]
    }
    S <- nrow(Z)
    eps_list <- lapply(seq_len(S), \(s) tt(as.numeric(Z[s, ]))$view(c(1L, d_u)))
    w_list <- lapply(seq_len(S), \(s) tt(w_vec[s]))
  } else {
    n_half <- max(1L, as.integer(ceiling(n_mc / 2L)))
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    } else {
      NULL
    }
    on.exit({
      if (is.null(old_seed)) {
        if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
          rm(".Random.seed", envir = .GlobalEnv)
        }
      } else {
        assign(".Random.seed", old_seed, envir = .GlobalEnv)
      }
    }, add = TRUE)
    set.seed(seed)
    eps_list <- vector("list", 2L * n_half)
    for (h in seq_len(n_half)) {
      z_raw <- matrix(stats::rnorm(n_unit * d_u), nrow = n_unit, ncol = d_u)
      z_t <- tt(as.numeric(t(z_raw)))$view(c(n_unit, d_u))
      eps_list[[2L * h - 1L]] <- z_t
      eps_list[[2L * h]] <- -z_t
    }
    S <- length(eps_list)
    w_list <- rep(list(tt(1 / S)), S)
  }

  # 變分參數 (mu_t, var_t)，全程維持 float64
  use_full <- (cov == "full" && d_u > 1L)
  mu_t <- torch::torch_zeros(c(n_unit, d_u), dtype = dt64(), requires_grad = TRUE)
  ent_const <- tt(0.5 * n_unit * d_u * (1 + log(2 * pi)))

  if (!use_full) {
    var_t <- torch::torch_full(c(n_unit, d_u), log(0.7), dtype = dt64(), requires_grad = TRUE)
    sample_u <- function(mu, vr, eps_s) {
      sd_t <- torch::torch_exp(torch::torch_clamp(vr, min = -6, max = 3))
      mu + sd_t * eps_s
    }
    entropy_q <- function(vr) {
      torch::torch_sum(torch::torch_clamp(vr, min = -6, max = 3)) + ent_const
    }
  } else {
    tril_mask <- torch::torch_tril(torch::torch_ones(c(d_u, d_u), dtype = dt64()), diagonal = -1L)$unsqueeze(1L)
    var_t <- (torch::torch_eye(d_u, dtype = dt64())$unsqueeze(1L)$expand(c(n_unit, d_u, d_u)) * tt(log(0.7)))$
      clone()$detach()$requires_grad_(TRUE)
    build_L <- function(vr) {
      log_d <- torch::torch_clamp(torch::torch_diagonal(vr, dim1 = 2L, dim2 = 3L), min = -6, max = 3)
      L <- vr * tril_mask + torch::torch_diag_embed(torch::torch_exp(log_d))
      list(L = L, log_d = log_d)
    }
    sample_u <- function(mu, vr, eps_s) {
      L <- build_L(vr)$L
      e_exp <- if (eps_s$shape[1L] == 1L) eps_s$expand(c(n_unit, d_u)) else eps_s
      mu + torch::torch_matmul(L, e_exp$unsqueeze(3L))$squeeze(3L)
    }
    entropy_q <- function(vr) {
      torch::torch_sum(build_L(vr)$log_d) + ent_const
    }
  }

  neg_elbo <- function(p_t, mu, vr) {
    e_nll <- tt(0)
    for (s in seq_len(S)) {
      e_nll <- e_nll + w_list[[s]] * eval_joint(p_t, sample_u(mu, vr, eps_list[[s]]))
    }
    e_nll - entropy_q(vr)
  }

  # 外層參數盒狀界限（同 jaba_fit）
  d <- length(prog$par)
  if (is.null(lower) || is.null(upper)) {
    tr_plan <- ir$layer$transform %||% list()
    par_nms <- names(prog$par)
    is_tr <- vapply(par_nms, \(nm) {
      k_tr <- tr_plan[[nm]]$kind %||% "identity"
      k_tr != "identity"
    }, logical(1))
    if (is.null(lower)) lower <- ifelse(is_tr, -15, -Inf)
    if (is.null(upper)) upper <- ifelse(is_tr, 15, Inf)
  }

  par_cur <- unname(as.numeric(prog$par))
  opt_ve <- torch::optim_adam(list(mu_t, var_t), lr = lr)
  elbo_trace <- numeric(0)
  elbo_prev <- -Inf
  conv <- 1L

  for (it in seq_len(max_iter)) {
    # 1. VE-step: 固定外層參數，對 (mu_t, var_t) 最小化 -ELBO
    p_det <- tt(par_cur)
    for (es in seq_len(e_steps)) {
      opt_ve$zero_grad()
      loss_ve <- neg_elbo(p_det, mu_t, var_t)
      loss_ve$backward()
      opt_ve$step()
    }

    # 2. VM-step: 固定變分參數，對外層參數用 nlminb 最小化 -ELBO
    mu_det <- mu_t$detach()
    var_det <- var_t$detach()
    fn_m <- function(p) {
      torch::with_no_grad({
        as.numeric(neg_elbo(tt(unname(as.numeric(p))), mu_det, var_det)$item())
      })
    }
    gr_m <- function(p) {
      p_t <- tt(unname(as.numeric(p)))$requires_grad_(TRUE)
      val <- neg_elbo(p_t, mu_det, var_det)
      as.numeric(torch::autograd_grad(val, p_t)[[1L]]$to(device = "cpu"))
    }
    opt_m <- stats::nlminb(par_cur, fn_m, gr_m, lower = lower, upper = upper,
      control = list(iter.max = m_steps, eval.max = 2L * m_steps))
    par_new <- unname(as.numeric(opt_m$par))
    elbo_new <- -opt_m$objective
    elbo_trace <- c(elbo_trace, elbo_new)

    if (it >= 3L &&
        is.finite(elbo_prev) &&
        abs(elbo_new - elbo_prev) / (1 + abs(elbo_prev)) < tol &&
        max(abs(par_new - par_cur)) < 1e-4) {
      par_cur <- par_new
      conv <- 0L
      break
    }
    par_cur <- par_new
    elbo_prev <- elbo_new
  }

  par_hat <- stats::setNames(par_cur, names(prog$par))
  mu_det <- mu_t$detach()
  var_det <- var_t$detach()
  gr_m_final <- function(p) {
    p_t <- tt(unname(as.numeric(p)))$requires_grad_(TRUE)
    val <- neg_elbo(p_t, mu_det, var_det)
    as.numeric(torch::autograd_grad(val, p_t)[[1L]]$to(device = "cpu"))
  }
  H <- scaled_hessian(gr_m_final, par_hat)
  H_sym <- 0.5 * (H + t(H))
  vcov_mat <- tryCatch(solve(H_sym), error = function(e) matrix(NA_real_, d, d))
  se <- sqrt(pmax(0, diag(vcov_mat)))

  summary_tab <- data.frame(
    par = names(par_hat),
    mean = as.numeric(par_hat),
    sd = se,
    q025 = as.numeric(par_hat) - stats::qnorm(0.975) * se,
    q500 = as.numeric(par_hat),
    q975 = as.numeric(par_hat) + stats::qnorm(0.975) * se,
    stringsAsFactors = FALSE
  )

  mu_mat <- as.matrix(mu_det$to(device = "cpu"))
  if (!use_full) {
    sd_mat <- as.matrix(torch::torch_exp(torch::torch_clamp(var_det, min = -6, max = 3))$to(device = "cpu"))
    cov_arr <- NULL
  } else {
    L_det <- build_L(var_det)$L
    Sigma_det <- torch::torch_matmul(L_det, L_det$transpose(2L, 3L))
    cov_arr <- as.array(Sigma_det$to(device = "cpu"))
    sd_mat <- sqrt(as.matrix(torch::torch_diagonal(Sigma_det, dim1 = 2L, dim2 = 3L)$to(device = "cpu")))
  }

  elbo_final <- utils::tail(elbo_trace, 1L)
  elapsed <- proc.time()[["elapsed"]] - t0

  structure(list(
    method = "gvem",
    par = par_hat,
    nll = -elbo_final,
    elbo = elbo_final,
    elbo_trace = elbo_trace,
    convergence = conv,
    summary = summary_tab,
    vcov = vcov_mat,
    quad = NULL,
    log_normconst = NA_real_,
    variational = list(
      mean = mu_mat,
      sd = sd_mat,
      cov = cov_arr,
      cov_type = if (use_full) "full" else "diag",
      rule = rule_used,
      n_samples = S
    ),
    report = c(prog$par_list(par_hat), list(latent_mean = mu_mat, latent_sd = sd_mat)),
    objective = NULL,
    elapsed = elapsed
  ), class = "jaba_torch_fit")
}
