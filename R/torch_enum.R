# M1: 純 torch 離散邊際化引擎（|> enumerate()，支援 LCA / GMM / DINA / LCDM）
# 直接建構在 M0 torch_program 之上，完全不經過 RTMB。

#' Build a pure-torch discrete enumeration objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_enum_obj <- function(prog, he_mode = "auto", he_max_d = 30L) {
  ir <- prog$meta$ir
  mz <- ir$layer$mz
  if (is.null(mz)) {
    stop("torch_enum_obj: the model has no `marginalize` (|> enumerate()) variable", call. = FALSE)
  }
  if (length(ir$layer$vars$random) > 0L || length(ir$layer$vars$sr) > 0L) {
    stop("torch_enum_obj: combined enumerate() + random/sr is not supported yet (planned in M2)", call. = FALSE)
  }

  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env

  outer_k <- ir$order[!ir$order %in% c(mz$z_decl, mz$block_decl)]
  block_k <- ir$order[ir$order %in% mz$block_decl]

  outer_steps <- Filter(Negate(is.null), lapply(outer_k, \(k) {
    torch_prog_compile_decl(ir$decls[[k]], ir, k, row_in_obj, need_det)
  }))

  in_mz <- !is.na(mz$label)
  need_det_mz <- need_det | in_mz

  z_step <- torch_prog_compile_decl(ir$decls[[mz$z_decl]], ir, mz$z_decl, in_mz, need_det_mz)
  z_rows_active <- ir_decl_rows(ir, mz$z_decl)[which(in_mz[ir_decl_rows(ir, mz$z_decl)])]
  z_u_idx_t <- tl(mz$label[z_rows_active])

  block_steps <- Filter(Negate(is.null), lapply(block_k, \(k) {
    sp <- torch_prog_compile_decl(ir$decls[[k]], ir, k, in_mz, need_det_mz)
    if (is.null(sp)) return(NULL)
    if (sp$type == "stoch") {
      rows_k <- ir_decl_rows(ir, k)
      active_k <- which(in_mz[rows_k])
      sp$u_idx_t <- tl(mz$label[rows_k[active_k]])
    }
    sp
  }))

  # 編譯期預建每個離散狀態 c = 1..C 的 z 值容器（避免 fn() 期重覆配置）
  n_grp <- mz$n_grp
  n_class <- mz$n_class
  state_z <- if (isTRUE(mz$multi)) {
    n_attr <- ncol(mz$state_tab)
    lapply(seq_len(n_class), \(c) {
      mat_c <- matrix(rep(mz$state_tab[c, ], each = n_grp), nrow = n_grp, ncol = n_attr)
      jtp_arr(tt(as.numeric(mat_c)), c(n_grp, n_attr))
    })
  } else {
    lapply(seq_len(n_class), \(c) jtp_arr(tl(rep(as.integer(c), n_grp)), n_grp))
  }

  eval_log_joint_mat <- function(p_t) {
    up <- prog$unpack(p_t)
    st <- list(n_x = 0L, xcache = list())
    dists <- make_t_dist(st)
    math_env <- torch_prog_math_env()

    base_env <- list2env(static_env, parent = math_env)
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

    cols <- vector("list", n_class)
    for (c in seq_len(n_class)) {
      child_env <- new.env(parent = base_env)
      child_env[[mz$z]] <- state_z[[c]]

      lp_z_rows <- torch_prog_eval_step(z_step, child_env, dists, ir)
      lp_unit_c <- if (isTRUE(mz$multi)) {
        torch::torch_zeros(n_grp, dtype = dt64())$index_add(1L, z_u_idx_t, lp_z_rows)
      } else {
        lp_z_rows
      }

      for (sp in block_steps) {
        lp_rows <- torch_prog_eval_step(sp, child_env, dists, ir)
        if (!is.null(lp_rows)) {
          lp_unit_c <- lp_unit_c$index_add(1L, sp$u_idx_t, lp_rows)
          if (sp$trunc_add != 0) lp_unit_c <- lp_unit_c + sp$trunc_add / n_grp
        }
      }
      cols[[c]] <- lp_unit_c
    }

    list(
      outer_ll = outer_ll,
      log_joint_mat = torch::torch_stack(cols, dim = 2L),
      jac_t = up$jac_t
    )
  }

  eval_nll <- function(p_t) {
    res <- eval_log_joint_mat(p_t)
    ll_unit <- torch::torch_logsumexp(res$log_joint_mat, dim = 2L)
    ll <- res$outer_ll + torch::torch_sum(ll_unit)
    if (!is.null(res$jac_t)) ll <- ll + res$jac_t
    -ll
  }

  report_fn <- function(p) {
    p_num <- unname(as.numeric(p))
    pc <- torch::with_no_grad({
      res <- eval_log_joint_mat(tt(p_num))
      ll_unit <- torch::torch_logsumexp(res$log_joint_mat, dim = 2L)
      as.matrix(torch::torch_exp(res$log_joint_mat - ll_unit$unsqueeze(2L))$to(device = "cpu"))
    })
    c(prog$par_list(p), list(post_class = pc))
  }

  torch_make_obj(prog, eval_fn = eval_nll, report_fn = report_fn,
    he_mode = he_mode, he_max_d = he_max_d)
}
