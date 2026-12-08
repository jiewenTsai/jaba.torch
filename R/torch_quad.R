# M2: 純 torch 批次求積引擎（|> integrate() / |> quadrature() / |> grid()，含混合 enumerate() + integrate()）
# 直接建構在 M0 torch_program 之上，完全不經過 RTMB。

#' Build a pure-torch quadrature objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_quad_obj <- function(prog, points = NULL, adaptive = TRUE, he_mode = "auto",
                           he_max_d = 30L, allow_random = FALSE) {
  ir <- prog$meta$ir
  sr_vars <- ir$layer$vars$sr
  mz <- ir$layer$mz
  if (length(sr_vars) == 0L) {
    stop("torch_quad_obj: the model has no `sr` (|> integrate() / |> quadrature()) variable", call. = FALSE)
  }
  if (!allow_random && length(ir$layer$vars$random) > 0L) {
    stop("torch_quad_obj: combined |> laplace() + |> integrate() is not routed here yet", call. = FALSE)
  }
  if (allow_random && length(ir$layer$vars$random) > 0L) {
    adaptive <- FALSE
  }

  ul <- unit_labels(ir, sr_vars, if (!is.null(mz)) mz$z else character(), ir$layer$idx[sr_vars])
  n_unit <- ul$n_unit
  sr_elem_counts <- tabulate(ul$elem_unit, nbins = n_unit)
  if (length(unique(sr_elem_counts)) != 1L) {
    stop("torch_quad_obj: all units must have the same latent dimension", call. = FALSE)
  }
  d_u <- as.integer(sr_elem_counts[1L])
  if (d_u > 5L) {
    stop("torch_quad_obj: quadrature supports d_u <= 5; for higher dimensions use jaba_gva() or |> laplace()", call. = FALSE)
  }
  sr_v <- sr_vars[1L]
  sr_dims <- ir$vars[[sr_v]]$dims %||% length(ir$values[[sr_v]])

  # 整理所有 sr 變數的扁平化配置與散射資訊（支援多 sr 變數與高維矩陣）
  sr_specs <- list()
  off_sr <- 0L
  for (v in sr_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    n_v <- length(idx_v)
    val0 <- as.numeric(ir$values[[v]])
    n_tot <- length(val0)
    dims_v <- ir$vars[[v]]$dims %||% n_tot
    sl_pos <- off_sr + seq_len(n_v)
    rem <- setdiff(seq_len(n_tot), idx_v)
    sr_specs[[v]] <- list(
      n_v = n_v,
      n_tot = n_tot,
      dims = dims_v,
      idx_v = idx_v,
      sl_pos_t = tl(sl_pos),
      full = (n_v == n_tot && identical(idx_v, seq_len(n_tot))),
      rem = rem,
      rem_t = if (length(rem) > 0L) tt(val0[rem]) else NULL,
      ord_t = if (length(rem) > 0L) tl(order(c(idx_v, rem))) else NULL
    )
    off_sr <- off_sr + n_v
  }
  K_sr <- off_sr
  perm_sr <- order(ul$elem_unit)
  inv_perm_sr_t <- if (!identical(perm_sr, seq_len(K_sr))) tl(order(perm_sr)) else NULL

  split_sr_u <- function(u_flat) {
    if (!is.null(inv_perm_sr_t)) u_flat <- u_flat$index_select(1L, inv_perm_sr_t)
    out <- vector("list", length(sr_vars))
    names(out) <- sr_vars
    for (v in sr_vars) {
      sp <- sr_specs[[v]]
      u_v <- if (length(sr_vars) == 1L && sp$full) u_flat else u_flat$index_select(1L, sp$sl_pos_t)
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

  if (is.null(points)) {
    points <- prog$meta$sr_adaptive %||% default_quad_points(d_u)
  }
  gh <- gh_rule(points)
  if (d_u == 1L) {
    Z <- matrix(gh$nodes, ncol = 1L)
    w_prod <- gh$weights
  } else {
    g_idx <- do.call(expand.grid, rep(list(seq_along(gh$nodes)), d_u))
    Z <- do.call(cbind, lapply(seq_len(d_u), \(j) gh$nodes[g_idx[[j]]]))
    w_prod <- Reduce(`*`, lapply(seq_len(d_u), \(j) gh$weights[g_idx[[j]]]))
  }
  Q <- nrow(Z)
  log_w_raw <- log(w_prod) - rowSums(stats::dnorm(Z, log = TRUE))
  log_w_t <- tt(log_w_raw)
  Z_t <- tt(as.numeric(t(Z)))$view(c(Q, d_u))

  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env
  static_parent <- prog$meta$static_parent %||% list2env(static_env, parent = prog$meta$math_env %||% torch_prog_math_env())
  dists <- prog$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))

  # 從 sr_vars 列沿計算圖向下傳播 row_unit（每列對應哪一個 latent unit）
  ru_init <- ir_lat_row_units(ir, sr_vars, ul)
  sr_rows <- ru_init$lat_rows
  row_unit <- ru_init$row_unit
  child <- ir_adjacency(ir, "down")
  frontier <- sr_rows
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

  in_sr <- !is.na(row_unit)
  if (!is.null(mz)) in_sr <- in_sr | !is.na(mz$label)
  need_det_sr <- need_det | in_sr

  sr_decls <- unique(ir$row_decl[in_sr])
  outer_k <- ir$order[!ir$order %in% sr_decls]
  block_k <- ir$order[ir$order %in% sr_decls]
  if (!is.null(mz)) block_k <- setdiff(block_k, mz$z_decl)

  outer_steps <- Filter(Negate(is.null), lapply(outer_k, \(k) {
    torch_prog_compile_decl(ir$decls[[k]], ir, k, row_in_obj, need_det)
  }))

  block_steps <- Filter(Negate(is.null), lapply(block_k, \(k) {
    dk <- ir$decls[[k]]
    in_sr_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) &&
                   !identical(dk$dist, "dinterval")) {
      in_sr & ir$row_obs
    } else {
      in_sr
    }
    sp <- torch_prog_compile_decl(dk, ir, k, in_sr_k, need_det_sr)
    if (is.null(sp)) return(NULL)
    if (sp$type %in% c("stoch", "censor")) {
      rows_k <- ir_decl_rows(ir, k)
      active_k <- which(in_sr_k[rows_k])
      ru <- row_unit[rows_k[active_k]]
      u_map <- if (!is.null(mz)) ifelse(!is.na(ru), ru, mz$label[rows_k[active_k]]) else ru
      sp$u_idx_t <- tl(u_map)
    }
    sp
  }))

  # 若為混合模式（enumerate + integrate），預建離散狀態
  if (!is.null(mz)) {
    z_step <- torch_prog_compile_decl(ir$decls[[mz$z_decl]], ir, mz$z_decl, in_sr, need_det_sr)
    z_rows_active <- ir_decl_rows(ir, mz$z_decl)[which(in_sr[ir_decl_rows(ir, mz$z_decl)])]
    z_u_idx_t <- tl(mz$label[z_rows_active])
    n_class <- mz$n_class
    state_z <- if (isTRUE(mz$multi)) {
      n_attr <- ncol(mz$state_tab)
      lapply(seq_len(n_class), \(c) {
        mat_c <- matrix(rep(mz$state_tab[c, ], each = n_unit), nrow = n_unit, ncol = n_attr)
        jtp_arr(tt(as.numeric(mat_c)), c(n_unit, n_attr))
      })
    } else {
      lapply(seq_len(n_class), \(c) jtp_arr(tl(rep(as.integer(c), n_unit)), n_unit))
    }
  }

  # 編譯期偵測：1D sr 且無混合類別時，將全部 Q 個求積節點一次張量化成 Q*n_unit / Q*n_obs，消除 for(q in 1:Q) 迴圈
  torch_quad_q_batch <- function() {
    if (d_u != 1L || length(sr_vars) != 1L || !is.null(mz) || Q <= 1L || length(block_steps) == 0L) return(NULL)
    if (any(vapply(block_steps, \(sp) identical(sp$type, "censor") || isTRUE(sp$trunc_add != 0), logical(1)))) return(NULL)
    grids <- lapply(block_k, \(k) ir$decls[[k]]$grid)
    if (any(vapply(grids, ncol, integer(1)) != 1L)) return(NULL)
    n_rows_k <- vapply(block_k, \(k) ir$decls[[k]]$n_rows, integer(1))
    if (max(n_rows_k) * Q > 500000L) return(NULL)

    # 確認每一列都在 in_sr 裡，且列數只能是 n_unit 或單一共同的 n_obs
    for (k in block_k) {
      if (sum(in_sr[ir_decl_rows(ir, k)]) != ir$decls[[k]]$n_rows) return(NULL)
    }
    other_n <- setdiff(unique(n_rows_k), n_unit)
    if (length(other_n) > 1L) return(NULL)
    n_obs <- if (length(other_n) == 1L) other_n[1L] else n_unit

    collect_syms <- function(e) {
      if (is.symbol(e)) return(as.character(e))
      if (!is.call(e)) return(character(0))
      unlist(lapply(as.list(e)[-1L], collect_syms), use.names = FALSE)
    }
    find_idx_syms <- function(e, target = NULL) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L) {
        if (is.null(target) || identical(e[[2L]], as.name(target))) {
          for (a in as.list(e)[-(1:2)]) out <- c(out, collect_syms(a))
        }
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_idx_syms(a, target))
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
    ext_syms <- setdiff(all_syms, c(grid_cols, sr_v, determ_targets))

    sr_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else ir_dist_args(d)
      unlist(lapply(exprs, \(ex) find_idx_syms(ex, sr_v)), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    any_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, \(ex) find_idx_syms(ex, NULL)), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    q_overrides <- list()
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
      if (nm %in% sr_idx_syms && len_v == n_obs) {
        shifted <- rep(as.integer(val), times = Q) + rep((seq_len(Q) - 1L) * n_unit, each = n_obs)
        q_overrides[[nm]] <- jtp_arr(tl(shifted), Q * n_obs)
      } else if (nm %in% any_idx_syms) {
        q_overrides[[nm]] <- jtp_arr(tl(rep(as.integer(val), times = Q)), Q * len_v)
      } else {
        q_overrides[[nm]] <- jtp_arr(tt(rep(as.numeric(val), times = Q)), Q * len_v)
      }
    }

    const_env <- list2env(ir$inputs, parent = baseenv())
    q_steps <- list()
    stoch_i <- 0L
    for (i in seq_along(block_k)) {
      k <- block_k[i]
      d <- ir$decls[[k]]
      sub_q <- stats::setNames(list(seq_len(Q * d$n_rows)), colnames(d$grid)[1L])
      prep_q <- function(e) vectorize_expr(expand_ranges(e, const_env), sub_q)
      if (d$type == "determ") {
        q_steps[[length(q_steps) + 1L]] <- list(
          type = "determ", target = d$target, rhs = prep_q(d$rhs), n_tot = Q * d$n_rows
        )
      } else {
        rows_k <- ir_decl_rows(ir, k)
        active_k <- which(in_sr[rows_k])
        ru <- row_unit[rows_k[active_k]]
        u_q <- rep(ru, times = Q) + rep((seq_len(Q) - 1L) * n_unit, each = length(ru))
        args_v <- lapply(ir_dist_args(d), prep_q)
        dist_name <- d$dist
        if (identical(dist_name, "dbern") && is.call(args_v$prob) &&
            identical(args_v$prob[[1L]], as.name("ilogit"))) {
          dist_name <- "dbern_logit"
          args_v <- list(eta = args_v$prob[[2L]])
        }
        q_steps[[length(q_steps) + 1L]] <- list(
          type = "stoch", dist = dist_name, lhs = prep_q(d$lhs),
          args = args_v, u_idx_q_t = tl(u_q)
        )
      }
    }

    list(
      q_static_parent = list2env(q_overrides, parent = static_parent),
      steps = q_steps
    )
  }

  q_batch <- torch_quad_q_batch()

  eval_unit_at_u <- function(u_t, class_env, dists) {
    child_env <- new.env(parent = class_env)
    if (length(sr_vars) == 1L && d_u == 1L && sr_specs[[1L]]$full) {
      child_env[[sr_v]] <- jtp_arr(u_t$reshape(c(-1L)), sr_dims)
    } else {
      u_split <- split_sr_u(u_t$reshape(c(-1L)))
      for (v in sr_vars) child_env[[v]] <- jtp_arr(u_split[[v]], sr_specs[[v]]$dims)
    }
    lp_u <- torch::torch_zeros(n_unit, dtype = dt64())
    for (sp in block_steps) {
      lp_rows <- torch_prog_eval_step(sp, child_env, dists, ir)
      if (!is.null(lp_rows)) {
        lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_rows)
        if (sp$trunc_add != 0) lp_u <- lp_u + sp$trunc_add / n_unit
      }
    }
    lp_u
  }

  # 對 1D sr 執行快速批次牛頓找每單位眾數與局部標準差（含熱啟動快取，外層 detach）
  mode_cache <- new.env(parent = emptyenv())
  mode_cache$u <- torch::torch_zeros(n_unit, dtype = dt64())

  find_mode_1d <- function(class_env, dists) {
    torch::with_enable_grad({
      u_cur <- if (is.null(mz)) {
        uc <- mode_cache$u$detach()
        ok <- tryCatch(is.finite(as.numeric(torch::with_no_grad(torch::torch_sum(eval_unit_at_u(uc, class_env, dists))$item()))),
          error = function(e) FALSE)
        if (ok) uc else torch::torch_zeros(n_unit, dtype = dt64())
      } else {
        torch::torch_zeros(n_unit, dtype = dt64())
      }
      sd_cur <- torch::torch_ones(n_unit, dtype = dt64())
      for (it in seq_len(6L)) {
        u_req <- u_cur$detach()$requires_grad_(TRUE)
        lp_sum <- torch::torch_sum(eval_unit_at_u(u_req, class_env, dists))
        g <- torch::autograd_grad(lp_sum, u_req, create_graph = TRUE)[[1L]]
        h <- torch::autograd_grad(torch::torch_sum(g), u_req)[[1L]]
        h_neg <- torch::torch_clamp(h$detach(), max = -1e-4)
        step <- g$detach() / (-h_neg)
        step <- torch::torch_clamp(step, min = -2, max = 2)
        u_cur <- u_req$detach() + step
        sd_cur <- (-h_neg)^(-0.5)
        if (as.numeric(torch::torch_max(torch::torch_abs(step))$item()) < 1e-6) break
      }
      if (is.null(mz)) mode_cache$u <- u_cur$detach()
      list(u_hat = u_cur$detach(), sd_hat = sd_cur$detach())
    })
  }

  eval_q_batch <- function(u_mat, class_env) {
    u_flat <- u_mat$t()$contiguous()$reshape(c(-1L))
    q_env <- new.env(parent = q_batch$q_static_parent)
    for (nm in ls(class_env, all.names = TRUE)) {
      q_env[[nm]] <- class_env[[nm]]
    }
    q_env[[sr_v]] <- jtp_arr(u_flat, Q * n_unit)
    lp_all <- torch::torch_zeros(Q * n_unit, dtype = dt64())
    for (sp in q_batch$steps) {
      if (sp$type == "determ") {
        val <- as_jtp_t(eval(sp$rhs, q_env))
        dims_q <- if (val$ndim > 1L) as.integer(val$shape) else sp$n_tot
        q_env[[sp$target]] <- jtp_arr(val, dims_q)
      } else {
        x_val <- as_jtp_t(eval(sp$lhs, q_env))
        arg_vals <- lapply(sp$args, \(ae) as_jtp_t(eval(ae, q_env)))
        lp_rows <- do.call(dists[[sp$dist]], c(list(x_val), arg_vals))
        lp_all <- lp_all$index_add(1L, sp$u_idx_q_t, lp_rows)
      }
    }
    lp_all$view(c(Q, n_unit))$t()
  }

  integrate_class <- function(class_env, dists) {
    use_adapt <- isTRUE(adaptive) && d_u == 1L
    if (use_adapt) {
      md <- find_mode_1d(class_env, dists)
      u_hat <- md$u_hat
      sd_hat <- md$sd_hat
      lj_mat <- if (!is.null(q_batch)) {
        u_mat <- u_hat$unsqueeze(2L) + sd_hat$unsqueeze(2L) * Z_t[, 1L]$unsqueeze(1L)
        eval_q_batch(u_mat, class_env)
      } else {
        lj_cols <- lapply(seq_len(Q), \(q) {
          u_q <- u_hat + sd_hat * Z_t[q, 1L]
          eval_unit_at_u(u_q, class_env, dists)
        })
        torch::torch_stack(lj_cols, dim = 2L)
      }
      log_w_mat <- log_w_t$unsqueeze(1L) + torch::torch_log(sd_hat)$unsqueeze(2L)
    } else {
      lj_mat <- if (!is.null(q_batch)) {
        u_mat <- Z_t[, 1L]$unsqueeze(1L)$expand(c(n_unit, Q))
        eval_q_batch(u_mat, class_env)
      } else {
        lj_cols <- lapply(seq_len(Q), \(q) {
          u_q <- if (d_u == 1L) {
            Z_t[q, 1L]$expand(c(n_unit))
          } else {
            Z_t[q, ]$unsqueeze(1L)$expand(c(n_unit, d_u))
          }
          eval_unit_at_u(u_q, class_env, dists)
        })
        torch::torch_stack(lj_cols, dim = 2L)
      }
      log_w_mat <- log_w_t$unsqueeze(1L)
      u_hat <- NULL
      sd_hat <- NULL
    }
    log_post_q <- lj_mat + log_w_mat
    ll_unit <- torch::torch_logsumexp(log_post_q, dim = 2L)
    list(ll_unit = ll_unit, log_post_q = log_post_q, u_hat = u_hat, sd_hat = sd_hat)
  }

  eval_core <- function(p_t, u_list = NULL) {
    up <- prog$unpack(p_t)
    base_env <- new.env(parent = static_parent)
    for (v in names(up$ph)) {
      dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
      base_env[[v]] <- jtp_arr(up$ph[[v]], dims)
    }
    if (!is.null(u_list)) {
      for (v in names(u_list)) {
        dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
        base_env[[v]] <- jtp_arr(u_list[[v]], dims)
      }
    }

    outer_ll <- tt(0)
    for (sp in outer_steps) {
      lp <- torch_prog_eval_step(sp, base_env, dists, ir)
      if (!is.null(lp)) {
        outer_ll <- outer_ll + torch::torch_sum(lp)
        if (sp$trunc_add != 0) outer_ll <- outer_ll + sp$trunc_add
      }
    }

    if (is.null(mz)) {
      res_q <- integrate_class(base_env, dists)
      ll <- outer_ll + torch::torch_sum(res_q$ll_unit)
      if (!is.null(up$jac_t)) ll <- ll + up$jac_t
      return(list(nll = -ll, ll_unit = res_q$ll_unit, res_q = res_q, log_joint_mat = NULL))
    }

    cols <- vector("list", n_class)
    q_list <- vector("list", n_class)
    for (c in seq_len(n_class)) {
      c_env <- new.env(parent = base_env)
      c_env[[mz$z]] <- state_z[[c]]
      lp_z_rows <- torch_prog_eval_step(z_step, c_env, dists, ir)
      lp_z_c <- if (isTRUE(mz$multi)) {
        torch::torch_zeros(n_unit, dtype = dt64())$index_add(1L, z_u_idx_t, lp_z_rows)
      } else {
        lp_z_rows
      }
      res_q <- integrate_class(c_env, dists)
      cols[[c]] <- lp_z_c + res_q$ll_unit
      q_list[[c]] <- res_q
    }
    lj_c <- torch::torch_stack(cols, dim = 2L)
    ll_unit <- torch::torch_logsumexp(lj_c, dim = 2L)
    ll <- outer_ll + torch::torch_sum(ll_unit)
    if (!is.null(up$jac_t)) ll <- ll + up$jac_t
    list(nll = -ll, ll_unit = ll_unit, res_q = q_list, log_joint_mat = lj_c)
  }

  eval_nll <- function(p_t) eval_core(p_t)$nll

  report_fn <- function(p) {
    p_num <- unname(as.numeric(p))
    out_lat <- torch::with_no_grad({
      ev <- eval_core(tt(p_num))
      if (is.null(mz)) {
        rq <- ev$res_q
        w_post <- torch::nnf_softmax(rq$log_post_q, dim = 2L)
        if (!is.null(rq$u_hat)) {
          u_grid <- rq$u_hat$unsqueeze(2L) + rq$sd_hat$unsqueeze(2L) * Z_t[, 1L]$unsqueeze(1L)
          eap <- torch::torch_sum(w_post * u_grid, dim = 2L)
          eap2 <- torch::torch_sum(w_post * (u_grid - eap$unsqueeze(2L))^2, dim = 2L)
          list(
            eap = as.numeric(eap$to(device = "cpu")),
            post_sd = as.numeric(torch::torch_sqrt(eap2)$to(device = "cpu"))
          )
        } else {
          eap_mat <- torch::torch_matmul(w_post, Z_t)
          list(eap = as.matrix(eap_mat$to(device = "cpu")))
        }
      } else {
        ll_u <- torch::torch_logsumexp(ev$log_joint_mat, dim = 2L)
        pc <- as.matrix(torch::torch_exp(ev$log_joint_mat - ll_u$unsqueeze(2L))$to(device = "cpu"))
        list(post_class = pc)
      }
    })
    c(prog$par_list(p), out_lat)
  }

  obj <- torch_make_obj(prog, eval_fn = eval_nll, report_fn = report_fn,
    he_mode = he_mode, he_max_d = he_max_d)
  obj$env$unit_ll_t <- function(p_t) eval_core(p_t)$ll_unit
  if (allow_random) {
    obj$eval_joint_fn <- function(p_t, u_list = NULL) eval_core(p_t, u_list = u_list)$nll
  }
  obj
}
