# 純 torch 高斯變分逼近引擎（GVA：箭頭形聯合 Newton + Schur 補數 SE，另保留 EM 備援）
# 支援任意潛在維度 D >= 1（含 3D+ MIRT 等 Gauss-Hermite 求積無法負荷之高維度模式）。
# 支援全共變異數矩陣 (cov = "full", log-Cholesky) 與對角 (cov = "diag")，
# 以及 1D/2D Gauss-Hermite 或高維對偶蒙地卡羅（Antithetic MC / CRN）ELBO 求積。

# 下三角（column-major lower.tri 順序）放進 row-major 攤平的 K x K 矩陣
gva_lower_map <- function(K) {
  pos <- which(lower.tri(diag(K)), arr.ind = TRUE)
  M <- matrix(0, K * K, nrow(pos))
  flat_row <- (pos[, 1L] - 1L) * K + pos[, 2L]
  M[cbind(flat_row, seq_len(nrow(pos)))] <- 1
  M
}

#' Fit a jaba model using Gaussian Variational Approximation (GVA) in pure torch
#'
#' @param model A model from [jaba()] or [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param inits Optional named list of starting values.
#' @param bayes Logical; include priors and parameter transform Jacobians? Default `FALSE`.
#' @param cov Variational covariance per unit: `"full"` (default) or `"diag"`.
#' @param rule Integration rule for E[log p(y, u | psi)]: `"auto"` (GH for D <= 2, antithetic MC for D > 2), `"gh"`, or `"mc"`.
#' @param optimizer Optimization algorithm: `"newton"` (default, arrowhead joint Newton with Levenberg damping & Schur SE) or `"em"` (alternating Adam VE-step + `nlminb` VM-step).
#' @param n_mc Number of antithetic Monte Carlo samples when `rule = "mc"`. Default `16L`.
#' @param gh_points Quadrature points per dimension when `rule = "gh"`. Defaults to `5L` (1D) or `3L` (2D).
#' @param max_iter Maximum iterations. Default `80L`.
#' @param e_steps Adam gradient steps per VE-step (`optimizer = "em"` only). Default `15L`.
#' @param m_steps Maximum `nlminb` iterations per VM-step (`optimizer = "em"` only). Default `20L`.
#' @param lr Adam learning rate (`optimizer = "em"` only). Default `0.1`.
#' @param tol Convergence tolerance (`max |grad|` for `"newton"`, relative ELBO for `"em"`). Default `1e-6`.
#' @param seed Random seed for Monte Carlo draws (`rule = "mc"`). Default `1L`.
#' @param lower,upper Optional box bounds on outer parameters.
#' @return An object of class `jaba_torch_fit` with `$elbo`, `$elbo_trace`, `$max_grad`, `$vcov` (Schur-complement), and `$variational`.
#' @export
jaba_gva <- function(model, data, inits = list(), bayes = FALSE,
                     cov = c("full", "diag"), rule = c("auto", "gh", "mc"),
                     optimizer = c("newton", "em"),
                     n_mc = 16L, gh_points = NULL, max_iter = 80L,
                     e_steps = 15L, m_steps = 20L, lr = 0.1, tol = 1e-6,
                     seed = 1L, lower = NULL, upper = NULL) {
  cov <- match.arg(cov)
  rule <- match.arg(rule)
  optimizer <- match.arg(optimizer)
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
    stop("jaba_gva: the model has no continuous latent variables (|> integrate() or |> laplace())",
      call. = FALSE)
  }
  if (length(ir$layer$vars$marginalize) > 0L) {
    stop("jaba_gva: combined discrete |> enumerate() with GVA is not supported yet",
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
      stop("jaba_gva: Gauss-Hermite rule (`rule = \"gh\"`) only supports d_u <= 2; use `rule = \"mc\"`",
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

  # 預先切分外層宣告與潛在區塊宣告，供 S-batch 張量化加速
  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env
  static_parent <- prog$meta$static_parent %||% list2env(static_env, parent = prog$meta$math_env %||% torch_prog_math_env())
  dists <- prog$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))

  ru_init <- ir_lat_row_units(ir, lat_vars, ul)
  lat_rows <- ru_init$lat_rows
  row_unit <- ru_init$row_unit
  child <- ir_adjacency(ir, "down")
  frontier <- lat_rows
  while (length(frontier) > 0L) {
    to <- unlist(child[frontier], use.names = FALSE)
    from <- rep(frontier, lengths(child[frontier]))
    new <- is.na(row_unit[to])
    if (any(new)) {
      row_unit[to[new]] <- row_unit[from[new]]
      frontier <- unique(to[new])
    } else {
      frontier <- integer(0)
    }
  }
  in_lat <- !is.na(row_unit)
  need_det_lat <- need_det | in_lat
  lat_decls <- unique(ir$row_decl[in_lat])
  outer_k <- ir$order[!ir$order %in% lat_decls]
  block_k <- ir$order[ir$order %in% lat_decls]

  outer_steps <- Filter(Negate(is.null), lapply(outer_k, \(k) {
    torch_prog_compile_decl(ir$decls[[k]], ir, k, row_in_obj, need_det)
  }))
  block_steps <- Filter(Negate(is.null), lapply(block_k, \(k) {
    torch_prog_compile_decl(ir$decls[[k]], ir, k, in_lat, need_det_lat)
  }))

  # 編譯期偵測：單一分組潛在變數時，將全部 S 個求積／MC 樣本一次張量化成 (S * n_unit, d_u)
  torch_gva_s_batch <- function() {
    if (!is_grouped || length(lat_vars) != 1L || S <= 1L || length(block_steps) == 0L) return(NULL)
    lat_v <- lat_vars[1L]
    if (!isTRUE(lat_specs[[lat_v]]$full)) return(NULL)
    if (any(vapply(block_steps, \(sp) identical(sp$type, "censor") || isTRUE(sp$trunc_add != 0), logical(1)))) return(NULL)
    grids <- lapply(block_k, \(k) ir$decls[[k]]$grid)
    if (any(vapply(grids, ncol, integer(1)) != 1L)) return(NULL)
    n_rows_k <- vapply(block_k, \(k) ir$decls[[k]]$n_rows, integer(1))
    if (max(n_rows_k) * S > 500000L) return(NULL)
    for (k in block_k) {
      if (sum(in_lat[ir_decl_rows(ir, k)]) != ir$decls[[k]]$n_rows) return(NULL)
    }
    other_n <- setdiff(unique(n_rows_k), n_unit)
    if (length(other_n) > 1L) return(NULL)
    n_obs <- if (length(other_n) == 1L) other_n[1L] else n_unit

    collect_syms <- function(e) {
      if (is.symbol(e)) return(as.character(e))
      if (!is.call(e)) return(character(0))
      unlist(lapply(as.list(e)[-1L], collect_syms), use.names = FALSE)
    }
    find_lat_row_idx_syms <- function(e, target) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L && identical(e[[2L]], as.name(target))) {
        out <- c(out, collect_syms(e[[3L]]))
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_lat_row_idx_syms(a, target))
      out
    }
    find_any_idx_syms <- function(e) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L) {
        for (a in as.list(e)[-(1:2)]) out <- c(out, collect_syms(a))
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_any_idx_syms(a))
      out
    }

    determ_targets <- vapply(block_k, \(k) {
      d <- ir$decls[[k]]
      if (identical(d$type, "determ")) d$target else NA_character_
    }, character(1))
    determ_targets <- determ_targets[!is.na(determ_targets)]
    grid_cols <- unique(vapply(grids, \(g) colnames(g)[1L], character(1)))

    all_syms <- unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, collect_syms), use.names = FALSE)
    }), use.names = FALSE))
    ext_syms <- setdiff(all_syms, c(grid_cols, lat_v, determ_targets))

    lat_row_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else ir_dist_args(d)
      unlist(lapply(exprs, \(ex) find_lat_row_idx_syms(ex, lat_v)), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    any_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, find_any_idx_syms), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    s_overrides <- list()
    for (nm in ext_syms) {
      is_param <- nm %in% names(ir$vars) && !isTRUE(ir$vars[[nm]]$data)
      if (is_param) {
        dm <- ir$vars[[nm]]$dims %||% length(ir$values[[nm]])
        if (length(ir$values[[nm]]) != 1L && (dm[1L] %in% c(n_unit, n_obs))) return(NULL)
        next
      }
      val <- if (nm %in% names(ir$inputs)) ir$inputs[[nm]] else if (nm %in% names(ir$vars)) ir$values[[nm]] else NULL
      if (is.null(val)) next
      if (!is.null(dim(val))) {
        if (dim(val)[1L] %in% c(n_unit, n_obs) && n_unit != 1L) return(NULL)
        next
      }
      len_v <- length(val)
      if (!len_v %in% c(n_unit, n_obs)) next
      if (nm %in% lat_row_idx_syms && len_v == n_obs) {
        shifted <- rep(as.integer(val), times = S) + rep((seq_len(S) - 1L) * n_unit, each = n_obs)
        s_overrides[[nm]] <- jtp_arr(tl(shifted), S * n_obs)
      } else if (nm %in% any_idx_syms) {
        s_overrides[[nm]] <- jtp_arr(tl(rep(as.integer(val), times = S)), S * len_v)
      } else {
        s_overrides[[nm]] <- jtp_arr(tt(rep(as.numeric(val), times = S)), S * len_v)
      }
    }

    vectorize_expr_s <- function(e, sub) {
      if (is.name(e)) {
        nm <- as.character(e)
        if (nm %in% names(sub)) return(sub[[nm]])
        return(e)
      }
      if (!is.call(e)) return(e)
      if (identical(e[[1L]], as.name("["))) {
        var <- e[[2L]]
        raw_idx <- as.list(e)[-(1:2)]
        has_loop <- length(sub) > 0L && any(vapply(raw_idx, \(ix) any(all.vars(ix) %in% names(sub)), logical(1)))
        idx <- lapply(raw_idx, vectorize_expr_s, sub = sub)
        if (length(idx) == 1L || !has_loop) return(as.call(c(list(as.name("["), var), idx)))
        return(as.call(list(as.name("["), var, as.call(c(list(as.name("cbind")), idx)))))
      }
      as.call(c(list(e[[1L]]), lapply(as.list(e)[-1L], vectorize_expr_s, sub = sub)))
    }

    const_env <- list2env(ir$inputs, parent = baseenv())
    s_steps <- list()
    for (k in block_k) {
      d <- ir$decls[[k]]
      sub_s <- stats::setNames(list(seq_len(S * d$n_rows)), colnames(d$grid)[1L])
      prep_s <- function(e) vectorize_expr_s(expand_ranges(e, const_env), sub_s)
      if (d$type == "determ") {
        s_steps[[length(s_steps) + 1L]] <- list(
          type = "determ", target = d$target, rhs = prep_s(d$rhs), n_tot = S * d$n_rows
        )
      } else {
        args_v <- lapply(ir_dist_args(d), prep_s)
        dist_name <- d$dist
        if (identical(dist_name, "dbern") && is.call(args_v$prob)) {
          fn_nm <- as.character(args_v$prob[[1L]])
          if (identical(fn_nm, "ilogit") || identical(fn_nm, "expit")) {
            dist_name <- "dbern_logit"
            args_v <- list(eta = args_v$prob[[2L]])
          } else if (identical(fn_nm, "iprobit") || identical(fn_nm, "phi")) {
            dist_name <- "dbern_probit"
            args_v <- list(eta = args_v$prob[[2L]])
          } else if (identical(fn_nm, "icloglog")) {
            dist_name <- "dbern_cloglog"
            args_v <- list(eta = args_v$prob[[2L]])
          }
        }
        s_steps[[length(s_steps) + 1L]] <- list(
          type = "stoch", dist = dist_name, lhs = prep_s(d$lhs),
          args = args_v, n_rows = d$n_rows
        )
      }
    }

    list(
      lat_v = lat_v,
      lat_dims_s = if (d_u == 1L) S * n_unit else c(S * n_unit, d_u),
      s_static_parent = list2env(s_overrides, parent = static_parent),
      steps = s_steps
    )
  }

  s_batch <- torch_gva_s_batch()

  # 預先堆疊全部 S 個樣本張量 (S, n_unit, d_u) 與權重 (S)
  if (rule_used == "gh") {
    eps_all_t <- tt(as.numeric(t(Z)))$view(c(S, 1L, d_u))$expand(c(S, n_unit, d_u))$contiguous()
    w_all_t <- tt(w_vec)
  } else {
    eps_all_t <- torch::torch_stack(eps_list, dim = 1L)
    w_all_t <- tt(rep(1 / S, S))
  }

  # 緊湊變分參數矩陣 Phi: (n_unit, n_phi)
  #   1..d_u: m; (d_u+1)..(2*d_u): log_d; (2*d_u+1)..n_phi: lower-tri L (cov == "full" & d_u > 1)
  use_full <- (cov == "full" && d_u > 1L)
  n_low <- if (use_full) as.integer(d_u * (d_u - 1L) / 2L) else 0L
  n_phi <- as.integer(2L * d_u + n_low)
  M_low_t <- if (use_full) tt(gva_lower_map(d_u)) else NULL
  ent_const <- tt(0.5 * n_unit * d_u * (1 + log(2 * pi)))

  unpack_phi <- function(Phi_t) {
    m <- Phi_t[, seq_len(d_u), drop = FALSE]
    log_d <- torch::torch_clamp(Phi_t[, d_u + seq_len(d_u), drop = FALSE], min = -6, max = 3)
    if (use_full) {
      low <- Phi_t[, (2L * d_u + 1L):n_phi, drop = FALSE]
      L <- torch::torch_diag_embed(torch::torch_exp(log_d)) +
        torch::torch_matmul(low, M_low_t$t())$view(c(n_unit, d_u, d_u))
      list(m = m, log_d = log_d, L = L, sd = NULL)
    } else {
      list(m = m, log_d = log_d, L = NULL, sd = torch::torch_exp(log_d))
    }
  }

  sample_u <- function(up_phi, eps_s) {
    if (use_full) {
      e_exp <- if (eps_s$shape[1L] == 1L) eps_s$expand(c(n_unit, d_u)) else eps_s
      up_phi$m + torch::torch_matmul(up_phi$L, e_exp$unsqueeze(3L))$squeeze(3L)
    } else {
      up_phi$m + up_phi$sd * eps_s
    }
  }

  sample_u_all <- function(up_phi) {
    if (use_full) {
      up_phi$m$unsqueeze(1L) +
        torch::torch_matmul(up_phi$L$unsqueeze(1L), eps_all_t$unsqueeze(4L))$squeeze(4L)
    } else {
      up_phi$m$unsqueeze(1L) + up_phi$sd$unsqueeze(1L) * eps_all_t
    }
  }

  eval_s_batch <- function(base_env, up_phi) {
    u_2d <- sample_u_all(up_phi)$reshape(c(S * n_unit, d_u))
    u_flat <- if (d_u == 1L) u_2d$reshape(c(-1L)) else u_2d$t()$contiguous()$reshape(c(-1L))
    s_env <- new.env(parent = s_batch$s_static_parent)
    for (nm in ls(base_env, all.names = TRUE)) s_env[[nm]] <- base_env[[nm]]
    s_env[[s_batch$lat_v]] <- jtp_arr(u_flat, s_batch$lat_dims_s)

    e_ll <- tt(0)
    for (sp in s_batch$steps) {
      if (identical(sp$type, "determ")) {
        val <- as_jtp_t(eval(sp$rhs, s_env))
        dm_s <- if (val$ndim > 1L) as.integer(val$shape) else sp$n_tot
        s_env[[sp$target]] <- jtp_arr(val, dm_s)
      } else {
        lp_rows <- torch_prog_eval_step(sp, s_env, dists, ir)
        if (!is.null(lp_rows)) {
          lp_s <- torch::torch_sum(lp_rows$view(c(S, sp$n_rows)), dim = 2L)
          e_ll <- e_ll + torch::torch_sum(w_all_t * lp_s)
        }
      }
    }
    -e_ll
  }

  neg_elbo <- function(p_t, Phi_t) {
    up_phi <- unpack_phi(Phi_t)
    ent <- torch::torch_sum(up_phi$log_d) + ent_const
    if (!is.null(s_batch)) {
      up <- prog$unpack(p_t)
      base_env <- new.env(parent = static_parent)
      for (v in names(up$ph)) {
        dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
        base_env[[v]] <- jtp_arr(up$ph[[v]], dims)
      }
      outer_ll <- tt(0)
      for (sp in outer_steps) {
        lp <- torch_prog_eval_step(sp, base_env, dists, ir)
        if (!is.null(lp)) {
          outer_ll <- outer_ll + torch::torch_sum(lp)
          if (sp$trunc_add != 0) outer_ll <- outer_ll + sp$trunc_add
        }
      }
      if (!is.null(up$jac_t)) outer_ll <- outer_ll + up$jac_t
      return(eval_s_batch(base_env, up_phi) - outer_ll - ent)
    }
    e_nll <- tt(0)
    for (s in seq_len(S)) {
      e_nll <- e_nll + w_list[[s]] * eval_joint(p_t, sample_u(up_phi, eps_list[[s]]))
    }
    e_nll - ent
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

  # 箭頭形導數與線性求解（A = H_psi,psi, C_i = H_phi_i,psi, D_i = H_phi_i,phi_i）
  eye_phi_t <- torch::torch_eye(n_phi, dtype = dt64())$unsqueeze(1L)
  eye_psi_t <- torch::torch_eye(d, dtype = dt64())

  arrow_derivs <- function(psi_r, Phi_r, hessian = TRUE) {
    psi_t <- tt(psi_r)$requires_grad_(TRUE)
    Phi_t <- tt(Phi_r)$requires_grad_(TRUE)
    f <- neg_elbo(psi_t, Phi_t)
    g <- torch::autograd_grad(f, list(psi_t, Phi_t), create_graph = hessian, allow_unused = TRUE)
    g1 <- if (is.null(g[[1L]]) || torch::is_undefined_tensor(g[[1L]])) torch::torch_zeros_like(psi_t) else g[[1L]]
    g2 <- if (is.null(g[[2L]]) || torch::is_undefined_tensor(g[[2L]])) torch::torch_zeros_like(Phi_t) else g[[2L]]
    out <- list(
      f = as.numeric(f$detach()$item()),
      g_psi = as.numeric(g1$detach()$to(device = "cpu")),
      g_Phi = as.matrix(g2$detach()$to(device = "cpu"))
    )
    if (!hessian) return(out)

    A <- matrix(0, d, d)
    C <- array(0, c(n_unit, n_phi, d))
    for (k in seq_len(d)) {
      hk <- torch::autograd_grad(g1[k], list(psi_t, Phi_t), retain_graph = TRUE, allow_unused = TRUE)
      if (!is.null(hk[[1L]]) && !torch::is_undefined_tensor(hk[[1L]])) {
        A[k, ] <- as.numeric(hk[[1L]]$detach()$to(device = "cpu"))
      }
      if (!is.null(hk[[2L]]) && !torch::is_undefined_tensor(hk[[2L]])) {
        C[, , k] <- as.matrix(hk[[2L]]$detach()$to(device = "cpu"))
      }
    }
    D <- array(0, c(n_unit, n_phi, n_phi))
    for (cc in seq_len(n_phi)) {
      hc <- torch::autograd_grad(g2[, cc]$sum(), Phi_t, retain_graph = (cc < n_phi), allow_unused = TRUE)
      if (!is.null(hc[[1L]]) && !torch::is_undefined_tensor(hc[[1L]])) {
        D[, cc, ] <- as.matrix(hc[[1L]]$detach()$to(device = "cpu"))
      }
    }
    c(out, list(A = A, C = C, D = D))
  }

  arrow_solve <- function(dr, lam) {
    D_t <- tt(dr$D) + tt(lam) * eye_phi_t
    chol_ok <- torch::linalg_cholesky_ex(D_t)
    if (max(as.integer(chol_ok$info$to(device = "cpu"))) > 0L) return(NULL)
    C_t <- tt(dr$C)
    g_Phi_t <- tt(dr$g_Phi)$unsqueeze(3L)
    D_inv_C <- tryCatch(torch::linalg_solve(D_t, C_t), error = function(e) NULL)
    D_inv_g <- tryCatch(torch::linalg_solve(D_t, g_Phi_t), error = function(e) NULL)
    if (is.null(D_inv_C) || is.null(D_inv_g)) return(NULL)
    Ct <- C_t$transpose(2L, 3L)
    schur <- tt(dr$A) + tt(lam) * eye_psi_t - torch::torch_matmul(Ct, D_inv_C)$sum(1L)
    schur_sym <- tt(0.5) * (schur + schur$t())
    chol_s <- torch::linalg_cholesky_ex(schur_sym)
    if (as.integer(chol_s$info$to(device = "cpu")) > 0L) return(NULL)
    rhs <- tt(dr$g_psi) - torch::torch_matmul(Ct, D_inv_g)$sum(1L)$squeeze(2L)
    step_psi <- tryCatch(torch::linalg_solve(schur_sym, rhs), error = function(e) NULL)
    if (is.null(step_psi)) return(NULL)
    step_Phi <- (D_inv_g - torch::torch_matmul(D_inv_C, step_psi$view(c(-1L, 1L))))$squeeze(3L)
    list(
      psi = as.numeric(step_psi$to(device = "cpu")),
      Phi = as.matrix(step_Phi$to(device = "cpu")),
      schur = as.matrix(schur_sym$to(device = "cpu"))
    )
  }

  # 初始值
  par_cur <- unname(as.numeric(prog$par))
  Phi_cur <- matrix(0, nrow = n_unit, ncol = n_phi)
  Phi_cur[, d_u + seq_len(d_u)] <- log(0.6)

  opt_used <- if (optimizer == "newton" && is_grouped) "newton" else "em"
  elbo_trace <- numeric(0)
  conv <- 1L
  gmax <- NA_real_
  dr_last <- NULL

  if (opt_used == "newton") {
    # 先對固定初始外層參數跑幾步快速 VE-step 熱啟動 Phi，打破 m_i = 0 的鞍點對稱
    Phi_warm <- tt(Phi_cur)$requires_grad_(TRUE)
    opt_warm <- torch::optim_adam(list(Phi_warm), lr = lr)
    p_det0 <- tt(par_cur)
    for (ws in seq_len(max(10L, as.integer(e_steps)))) {
      opt_warm$zero_grad()
      loss_w <- neg_elbo(p_det0, Phi_warm)
      loss_w$backward()
      opt_warm$step()
    }
    Phi_cur <- as.matrix(Phi_warm$detach()$to(device = "cpu"))

    for (it in seq_len(max_iter)) {
      dr <- arrow_derivs(par_cur, Phi_cur, hessian = TRUE)
      dr_last <- dr
      gmax <- max(abs(c(dr$g_psi, dr$g_Phi)))
      elbo_trace <- c(elbo_trace, -dr$f)
      if (is.finite(gmax) && gmax < tol) {
        conv <- 0L
        break
      }
      lam <- 0
      st <- NULL
      repeat {
        st <- arrow_solve(dr, lam)
        if (!is.null(st) && is.finite(sum(st$psi * dr$g_psi) + sum(st$Phi * dr$g_Phi)) &&
            (sum(st$psi * dr$g_psi) + sum(st$Phi * dr$g_Phi)) > 0) {
          break
        }
        lam <- max(2 * lam, 1e-3)
        if (lam > 1e8) {
          st <- NULL
          break
        }
      }
      if (is.null(st)) break

      max_dpsi <- max(abs(st$psi))
      t_step <- if (is.finite(max_dpsi) && max_dpsi > 3) 3 / max_dpsi else 1
      accepted <- FALSE
      repeat {
        psi_try <- pmin(pmax(par_cur - t_step * st$psi, lower), upper)
        Phi_try <- Phi_cur - t_step * st$Phi
        f_new <- tryCatch(
          arrow_derivs(psi_try, Phi_try, hessian = FALSE)$f,
          error = function(e) Inf
        )
        if (is.finite(f_new) && f_new <= dr$f) {
          par_cur <- psi_try
          Phi_cur <- Phi_try
          accepted <- TRUE
          break
        }
        if (t_step < 1e-8) break
        t_step <- t_step / 2
      }
      if (!accepted) break
    }
    if (conv != 0L) {
      dr_last <- arrow_derivs(par_cur, Phi_cur, hessian = TRUE)
      gmax <- max(abs(c(dr_last$g_psi, dr_last$g_Phi)))
      elbo_trace <- c(elbo_trace, -dr_last$f)
      if (is.finite(gmax) && gmax < tol) conv <- 0L
    }
  } else {
    Phi_t <- tt(Phi_cur)$requires_grad_(TRUE)
    opt_ve <- torch::optim_adam(list(Phi_t), lr = lr)
    elbo_prev <- -Inf
    for (it in seq_len(max_iter)) {
      p_det <- tt(par_cur)
      if (!is.null(s_batch)) {
        up_ve <- prog$unpack(p_det)
        base_env_ve <- new.env(parent = static_parent)
        for (v in names(up_ve$ph)) {
          dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
          base_env_ve[[v]] <- jtp_arr(up_ve$ph[[v]]$detach(), dims)
        }
        torch::with_no_grad({
          for (sp in outer_steps) {
            if (identical(sp$type, "determ")) {
              torch_prog_eval_step(sp, base_env_ve, dists, ir)
            }
          }
        })
        for (es in seq_len(e_steps)) {
          opt_ve$zero_grad()
          up_phi <- unpack_phi(Phi_t)
          loss_ve <- eval_s_batch(base_env_ve, up_phi) - (torch::torch_sum(up_phi$log_d) + ent_const)
          loss_ve$backward()
          opt_ve$step()
        }
      } else {
        for (es in seq_len(e_steps)) {
          opt_ve$zero_grad()
          loss_ve <- neg_elbo(p_det, Phi_t)
          loss_ve$backward()
          opt_ve$step()
        }
      }

      Phi_det <- Phi_t$detach()
      fn_m <- function(p) {
        torch::with_no_grad({
          as.numeric(neg_elbo(tt(unname(as.numeric(p))), Phi_det)$item())
        })
      }
      gr_m <- function(p) {
        p_t <- tt(unname(as.numeric(p)))$requires_grad_(TRUE)
        val <- neg_elbo(p_t, Phi_det)
        as.numeric(torch::autograd_grad(val, p_t)[[1L]]$to(device = "cpu"))
      }
      opt_m <- stats::nlminb(par_cur, fn_m, gr_m, lower = lower, upper = upper,
        control = list(iter.max = m_steps, eval.max = 2L * m_steps))
      par_new <- unname(as.numeric(opt_m$par))
      elbo_new <- -opt_m$objective
      elbo_trace <- c(elbo_trace, elbo_new)

      if (it >= 3L &&
          is.finite(elbo_prev) &&
          abs(elbo_new - elbo_prev) / (1 + abs(elbo_prev)) < max(tol, 1e-5) &&
          max(abs(par_new - par_cur)) < 1e-4) {
        par_cur <- par_new
        conv <- 0L
        break
      }
      par_cur <- par_new
      elbo_prev <- elbo_new
    }
    Phi_cur <- as.matrix(Phi_t$detach()$to(device = "cpu"))
  }

  # Schur 補數 SE（profile information P = A - sum_i C_i^T D_i^{-1} C_i）
  par_hat <- stats::setNames(par_cur, names(prog$par))
  vcov_mat <- matrix(NA_real_, d, d)
  se_type <- "conditional"
  if (is_grouped) {
    if (is.null(dr_last)) {
      dr_last <- arrow_derivs(par_cur, Phi_cur, hessian = TRUE)
      gmax <- max(abs(c(dr_last$g_psi, dr_last$g_Phi)))
    }
    st0 <- arrow_solve(dr_last, 0)
    if (!is.null(st0)) {
      P <- 0.5 * (st0$schur + t(st0$schur))
      ev <- eigen(P, symmetric = TRUE, only.values = TRUE)$values
      if (all(is.finite(ev)) && min(ev) > 1e-8 * max(ev)) {
        vcov_mat <- tryCatch(solve(P), error = function(e) matrix(NA_real_, d, d))
        se_type <- "schur"
      }
    }
  }
  if (all(is.na(vcov_mat))) {
    Phi_det <- tt(Phi_cur)
    gr_m_final <- function(p) {
      p_t <- tt(unname(as.numeric(p)))$requires_grad_(TRUE)
      val <- neg_elbo(p_t, Phi_det)
      as.numeric(torch::autograd_grad(val, p_t)[[1L]]$to(device = "cpu"))
    }
    H <- scaled_hessian(gr_m_final, par_hat)
    H_sym <- 0.5 * (H + t(H))
    vcov_mat <- tryCatch(solve(H_sym), error = function(e) matrix(NA_real_, d, d))
  }
  dimnames(vcov_mat) <- list(names(par_hat), names(par_hat))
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

  up_end <- torch::with_no_grad(unpack_phi(tt(Phi_cur)))
  mu_mat <- as.matrix(up_end$m$to(device = "cpu"))
  if (!use_full) {
    sd_mat <- as.matrix(up_end$sd$to(device = "cpu"))
    cov_arr <- NULL
  } else {
    Sigma_det <- torch::torch_matmul(up_end$L, up_end$L$transpose(2L, 3L))
    cov_arr <- as.array(Sigma_det$to(device = "cpu"))
    sd_mat <- sqrt(as.matrix(torch::torch_diagonal(Sigma_det, dim1 = 2L, dim2 = 3L)$to(device = "cpu")))
  }

  elbo_final <- utils::tail(elbo_trace, 1L)
  elapsed <- proc.time()[["elapsed"]] - t0

  structure(list(
    method = "gva",
    par = par_hat,
    nll = -elbo_final,
    elbo = elbo_final,
    elbo_trace = elbo_trace,
    max_grad = gmax,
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
      optimizer = opt_used,
      se_type = se_type,
      n_samples = S
    ),
    report = c(prog$par_list(par_hat), list(latent_mean = mu_mat, latent_sd = sd_mat)),
    objective = NULL,
    program = prog,
    elapsed = elapsed
  ), class = "jaba_torch_fit")
}

#' @rdname jaba_gva
#' @export
jaba_gvem <- jaba_gva
