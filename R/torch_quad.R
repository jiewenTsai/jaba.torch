# M2: 純 torch 批次求積引擎（|> integrate() / |> quadrature() / |> grid()，含混合 enumerate() + integrate()）
# 直接建構在 M0 torch_program 之上，完全不經過 RTMB。

#' Build a pure-torch quadrature objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_quad_obj <- function(prog, points = NULL, adaptive = TRUE, he_mode = "auto", he_max_d = 30L) {
  ir <- prog$meta$ir
  sr_vars <- ir$layer$vars$sr
  mz <- ir$layer$mz
  if (length(sr_vars) == 0L) {
    stop("torch_quad_obj: the model has no `sr` (|> integrate() / |> quadrature()) variable", call. = FALSE)
  }
  if (length(ir$layer$vars$random) > 0L) {
    stop("torch_quad_obj: combined |> laplace() + |> integrate() is not routed here yet", call. = FALSE)
  }

  ul <- unit_labels(ir, sr_vars, if (!is.null(mz)) mz$z else character(), ir$layer$idx[sr_vars])
  n_unit <- ul$n_unit
  sr_elem_counts <- tabulate(ul$elem_unit, nbins = n_unit)
  if (length(unique(sr_elem_counts)) != 1L) {
    stop("torch_quad_obj: all units must have the same latent dimension", call. = FALSE)
  }
  d_u <- as.integer(sr_elem_counts[1L])
  if (length(sr_vars) > 1L || d_u > 2L) {
    stop("torch_quad_obj: currently supports 1D or 2D single sr variable per unit", call. = FALSE)
  }
  sr_v <- sr_vars[1L]
  sr_dims <- ir$vars[[sr_v]]$dims %||% length(ir$values[[sr_v]])

  if (is.null(points)) {
    points <- prog$meta$sr_adaptive %||% default_quad_points(d_u)
  }
  gh <- gh_rule(points)
  if (d_u == 1L) {
    Z <- matrix(gh$nodes, ncol = 1L)
    w_prod <- gh$weights
  } else {
    g_idx <- expand.grid(q1 = seq_along(gh$nodes), q2 = seq_along(gh$nodes))
    Z <- cbind(gh$nodes[g_idx$q1], gh$nodes[g_idx$q2])
    w_prod <- gh$weights[g_idx$q1] * gh$weights[g_idx$q2]
  }
  Q <- nrow(Z)
  log_w_raw <- log(w_prod) - rowSums(stats::dnorm(Z, log = TRUE))
  log_w_t <- tt(log_w_raw)
  Z_t <- tt(as.numeric(Z))$view(c(Q, d_u))

  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env
  static_parent <- prog$meta$static_parent %||% list2env(static_env, parent = prog$meta$math_env %||% torch_prog_math_env())
  dists <- prog$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))

  # 從 sr_vars 列沿計算圖向下傳播 row_unit（每列對應哪一個 latent unit）
  sr_rows <- ir_var_rows(ir, sr_vars)
  row_unit <- rep(NA_integer_, ir_n_rows(ir))
  row_unit[sr_rows] <- ul$elem_unit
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
    sp <- torch_prog_compile_decl(ir$decls[[k]], ir, k, in_sr, need_det_sr)
    if (is.null(sp)) return(NULL)
    if (sp$type == "stoch") {
      rows_k <- ir_decl_rows(ir, k)
      active_k <- which(in_sr[rows_k])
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

  eval_unit_at_u <- function(u_t, class_env, dists) {
    child_env <- new.env(parent = class_env)
    child_env[[sr_v]] <- jtp_arr(u_t$reshape(c(-1L)), sr_dims)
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

  # 對 1D sr 執行快速批次牛頓找每單位眾數與局部標準差（外層 detach，同 jaba）
  find_mode_1d <- function(class_env, dists) {
    torch::with_enable_grad({
      u_cur <- torch::torch_zeros(n_unit, dtype = dt64())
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
      list(u_hat = u_cur$detach(), sd_hat = sd_cur$detach())
    })
  }

  integrate_class <- function(class_env, dists) {
    use_adapt <- isTRUE(adaptive) && d_u == 1L
    if (use_adapt) {
      md <- find_mode_1d(class_env, dists)
      u_hat <- md$u_hat
      sd_hat <- md$sd_hat
      lj_cols <- lapply(seq_len(Q), \(q) {
        u_q <- u_hat + sd_hat * Z_t[q, 1L]
        eval_unit_at_u(u_q, class_env, dists)
      })
      lj_mat <- torch::torch_stack(lj_cols, dim = 2L)
      log_w_mat <- log_w_t$unsqueeze(1L) + torch::torch_log(sd_hat)$unsqueeze(2L)
    } else {
      lj_cols <- lapply(seq_len(Q), \(q) {
        u_q <- if (d_u == 1L) {
          Z_t[q, 1L]$expand(c(n_unit))
        } else {
          Z_t[q, ]$unsqueeze(1L)$expand(c(n_unit, d_u))
        }
        eval_unit_at_u(u_q, class_env, dists)
      })
      lj_mat <- torch::torch_stack(lj_cols, dim = 2L)
      log_w_mat <- log_w_t$unsqueeze(1L)
      u_hat <- NULL
      sd_hat <- NULL
    }
    log_post_q <- lj_mat + log_w_mat
    ll_unit <- torch::torch_logsumexp(log_post_q, dim = 2L)
    list(ll_unit = ll_unit, log_post_q = log_post_q, u_hat = u_hat, sd_hat = sd_hat)
  }

  eval_core <- function(p_t) {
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

    if (is.null(mz)) {
      res_q <- integrate_class(base_env, dists)
      ll <- outer_ll + torch::torch_sum(res_q$ll_unit)
      if (!is.null(up$jac_t)) ll <- ll + up$jac_t
      return(list(nll = -ll, res_q = res_q, log_joint_mat = NULL))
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
    list(nll = -ll, res_q = q_list, log_joint_mat = lj_c)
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

  torch_make_obj(prog, eval_fn = eval_nll, report_fn = report_fn,
    he_mode = he_mode, he_max_d = he_max_d)
}
