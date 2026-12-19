# M1: 純 torch 離散邊際化引擎（|> enumerate()，支援 LCA / GMM / DINA / LCDM）
# 直接建構在 M0 torch_program 之上，完全不經過 RTMB。

# 編譯期偵測：LCA / DINA 等「二元項目 × 潛在類別」長表格模式，改走 (N, J) %*% (J, C) 矩陣乘法快路徑
# 只要有任何條件不符合就回傳 NULL，安全退回一般逐類迴圈。
torch_enum_item_fastpath <- function(ir, mz, block_k, block_steps, in_mz, static_env) {
  if (length(block_steps) == 0L) return(NULL)
  is_stoch <- vapply(block_steps, \(sp) identical(sp$type, "stoch"), logical(1))
  if (sum(is_stoch) != 1L) return(NULL)
  y_sp <- block_steps[[which(is_stoch)]]
  if (!y_sp$dist %in% c("dbern", "dbern_logit") || y_sp$trunc_add != 0) return(NULL)

  # block_k 必須全部是單維度、同列數 n_obs 的宣告
  grids <- lapply(block_k, \(k) ir$decls[[k]]$grid)
  if (any(vapply(grids, ncol, integer(1)) != 1L)) return(NULL)
  n_rows_k <- vapply(block_k, \(k) ir$decls[[k]]$n_rows, integer(1))
  if (length(unique(n_rows_k)) != 1L) return(NULL)
  n_obs <- n_rows_k[1L]
  if (n_obs < 4L) return(NULL)

  y_decl_k <- block_k[vapply(block_k, \(k) identical(ir$decls[[k]]$type, "stoch"), logical(1))][1L]
  rows_y <- ir_decl_rows(ir, y_decl_k)
  active_y <- which(in_mz[rows_y])
  if (length(active_y) == 0L) return(NULL)

  # 取出 active_y 上的觀測值，確認皆為 {0, 1} 且無 NA
  val_env <- list2env(c(ir$inputs, ir$values), parent = baseenv())
  y_num <- as.numeric(eval(y_sp$lhs, val_env))
  if (length(y_num) != length(active_y) || anyNA(y_num) || !all(y_num %in% c(0, 1))) {
    return(NULL)
  }

  # 收集 block_k 中出現的所有符號（排除函數名、迴圈索引、mz$z 與 block 內定義的 determ 目標）
  collect_syms <- function(e) {
    if (is.symbol(e)) return(as.character(e))
    if (!is.call(e)) return(character(0))
    args <- as.list(e)[-1L]
    unlist(lapply(args, collect_syms), use.names = FALSE)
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
  ext_syms <- setdiff(all_syms, c(grid_cols, mz$z, determ_targets, y_sp$target))

  # 找出出現在 mz$z[...] 第一索引裡的 person 變數
  find_z_idx_syms <- function(e) {
    if (!is.call(e)) return(character(0))
    out <- character(0)
    if (identical(e[[1L]], as.name("[")) && length(e) >= 3L && identical(e[[2L]], as.name(mz$z))) {
      out <- c(out, collect_syms(e[[3L]]))
    }
    for (a in as.list(e)[-1L]) out <- c(out, find_z_idx_syms(a))
    out
  }
  z_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
    d <- ir$decls[[k]]
    exprs <- if (d$type == "determ") list(d$rhs) else ir_dist_args(d)
    unlist(lapply(exprs, find_z_idx_syms), use.names = FALSE)
  }), use.names = FALSE)), grid_cols)

  is_obs_len <- function(nm) {
    if (nm %in% names(ir$inputs)) {
      v <- ir$inputs[[nm]]
      return(length(v) == n_obs || (!is.null(dim(v)) && dim(v)[1L] == n_obs))
    }
    if (nm %in% names(ir$vars)) {
      v <- ir$values[[nm]]
      dm <- ir$vars[[nm]]$dims %||% length(v)
      return(length(v) == n_obs || dm[1L] == n_obs)
    }
    FALSE
  }
  obs_syms <- Filter(is_obs_len, ext_syms)
  person_vars <- intersect(obs_syms, z_idx_syms)
  item_vars <- setdiff(obs_syms, person_vars)
  if (length(item_vars) != 1L || length(person_vars) > 1L) return(NULL)

  if (length(person_vars) == 1L) {
    pv <- ir$inputs[[person_vars[1L]]]
    if (is.null(pv) || length(pv) != n_obs) return(NULL)
    if (!identical(as.integer(pv[active_y]), as.integer(mz$label[rows_y[active_y]]))) return(NULL)
  }

  item_var <- item_vars[1L]
  iv <- ir$inputs[[item_var]]
  if (is.null(iv) || length(iv) != n_obs || !is.numeric(iv)) return(NULL)
  iv_act <- iv[active_y]
  if (anyNA(iv_act) || any(iv_act < 1) || any(iv_act != floor(iv_act))) return(NULL)
  u_items <- sort(unique(as.integer(iv_act)))
  J_eff <- length(u_items)
  if (J_eff > n_obs / 4 || J_eff > 2000L) return(NULL)

  # 建構 (n_grp, J_eff) 次數矩陣 Y1_t, Y0_t
  n_grp <- mz$n_grp
  n_class <- mz$n_class
  u_idx <- as.integer(mz$label[rows_y[active_y]])
  j_idx <- match(as.integer(iv_act), u_items)
  if (any(is.na(y_num) | !(y_num %in% c(0, 1)))) {
    stop(sprintf("jaba.torch: bernoulli() observed variable `%s` must contain only 0 or 1", ir$decls[[y_decl_k]]$target),
      call. = FALSE)
  }
  s1 <- y_num == 1
  s0 <- y_num == 0
  Y1_mat <- matrix(0, nrow = n_grp, ncol = J_eff)
  Y0_mat <- matrix(0, nrow = n_grp, ncol = J_eff)
  if (any(s1)) {
    tab1 <- Matrix::sparseMatrix(i = u_idx[s1], j = j_idx[s1], x = 1, dims = c(n_grp, J_eff))
    Y1_mat <- as.matrix(tab1)
  }
  if (any(s0)) {
    tab0 <- Matrix::sparseMatrix(i = u_idx[s0], j = j_idx[s0], x = 1, dims = c(n_grp, J_eff))
    Y0_mat <- as.matrix(tab0)
  }

  # 編譯只在 JC = J_eff * n_class 題目×類別上一次向量化求值的步驟
  JC <- J_eff * n_class
  const_env <- list2env(ir$inputs, parent = baseenv())
  item_steps <- lapply(block_k, \(k) {
    d <- ir$decls[[k]]
    sub_jc <- stats::setNames(list(seq_len(JC)), colnames(d$grid)[1L])
    prep_jc <- function(e) vectorize_expr(expand_ranges(e, const_env), sub_jc)
    if (d$type == "determ") {
      return(list(type = "determ", target = d$target, rhs = prep_jc(d$rhs)))
    }
    args_v <- lapply(ir_dist_args(d), prep_jc)
    dist_name <- d$dist
    if (identical(dist_name, "dbern") && is.call(args_v$prob)) {
      fn_nm <- as.character(args_v$prob[[1L]])
      if (fn_nm %in% c("ilogit", "expit")) {
        dist_name <- "dbern_logit"
        args_v <- list(eta = args_v$prob[[2L]])
      } else if (fn_nm %in% c("phi", "iprobit")) {
        dist_name <- "dbern_probit"
        args_v <- list(eta = args_v$prob[[2L]])
      } else if (identical(fn_nm, "icloglog")) {
        dist_name <- "dbern_cloglog"
        args_v <- list(eta = args_v$prob[[2L]])
      }
    }
    list(type = "stoch", target = d$target, dist = dist_name, args = args_v)
  })

  state_z_jc <- if (isTRUE(mz$multi)) {
    n_attr <- ncol(mz$state_tab)
    mat_jc <- do.call(rbind, lapply(seq_len(n_class), \(c) {
      matrix(rep(mz$state_tab[c, ], each = J_eff), nrow = J_eff, ncol = n_attr)
    }))
    jtp_arr(tt(as.numeric(mat_jc)), c(JC, n_attr))
  } else {
    jtp_arr(tl(rep(seq_len(n_class), each = J_eff)), JC)
  }

  item_overrides_jc <- list()
  item_overrides_jc[[item_var]] <- jtp_arr(tl(rep(u_items, times = n_class)), JC)
  if (length(person_vars) == 1L) {
    item_overrides_jc[[person_vars[1L]]] <- jtp_arr(tl(seq_len(JC)), JC)
  }

  list(
    Y1_t = tt(as.numeric(Y1_mat))$view(c(J_eff, n_grp))$t()$contiguous(),
    Y0_t = tt(as.numeric(Y0_mat))$view(c(J_eff, n_grp))$t()$contiguous(),
    J_eff = J_eff,
    JC = JC,
    determ_steps = Filter(\(s) s$type == "determ", item_steps),
    y_step = Filter(\(s) s$type == "stoch", item_steps)[[1L]],
    state_z_jc = state_z_jc,
    item_overrides_jc = item_overrides_jc
  )
}

#' Build a pure-torch discrete enumeration objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_enum_obj <- function(prog, he_mode = "auto", he_max_d = 30L) {
  ir <- prog$meta$ir
  mz <- ir$layer$mz
  mz_list <- ir$layer$mz_list
  if (is.null(mz)) {
    stop("torch_enum_obj: the model has no `marginalize` (|> enumerate()) variable", call. = FALSE)
  }
  if (length(ir$layer$vars$random) > 0L || length(ir$layer$vars$sr) > 0L) {
    stop("torch_enum_obj: combined enumerate() + random/sr is not supported yet (planned in M2)", call. = FALSE)
  }
  if (!is.null(mz_list) && length(mz_list) > 1L) {
    return(torch_enum_multi_obj(prog, mz_list, he_mode = he_mode, he_max_d = he_max_d))
  }
  if (isTRUE(mz$is_markov)) {
    return(torch_enum_markov_obj(prog, mz, he_mode = he_mode, he_max_d = he_max_d))
  }

  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env
  static_parent <- prog$meta$static_parent %||% list2env(static_env, parent = prog$meta$math_env %||% torch_prog_math_env())
  dists <- prog$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))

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

  # 編譯期偵測：均質類別先驗（c ~ categorical(pi) 不依賴受試者索引），只需算一次 length-C 向量
  z_decl <- ir$decls[[mz$z_decl]]
  z_homog <- NULL
  if (!isTRUE(mz$multi) && z_step$dist %in% c("dcat", "dcatlogit") && z_step$trunc_add == 0 &&
      ncol(z_decl$grid) == 1L) {
    z_grid_col <- colnames(z_decl$grid)[1L]
    z_arg <- if (identical(z_step$dist, "dcat")) ir_dist_args(z_decl)$prob else ir_dist_args(z_decl)$z
    if (!z_grid_col %in% all.vars(z_arg)) {
      const_env_z <- list2env(ir$inputs, parent = baseenv())
      z_homog <- list(dist = z_step$dist, expr = expand_ranges(z_arg, const_env_z))
    }
  }

  block_steps <- Filter(Negate(is.null), lapply(block_k, \(k) {
    dk <- ir$decls[[k]]
    in_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) &&
                !identical(dk$dist, "dinterval")) {
      in_mz & ir$row_obs
    } else {
      in_mz
    }
    sp <- torch_prog_compile_decl(dk, ir, k, in_k, need_det_mz)
    if (is.null(sp)) return(NULL)
    if (sp$type == "stoch") {
      rows_k <- ir_decl_rows(ir, k)
      active_k <- which(in_k[rows_k])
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

  fastpath <- torch_enum_item_fastpath(ir, mz, block_k, block_steps, in_mz, static_env)
  item_static_parent <- if (!is.null(fastpath)) {
    ov <- fastpath$item_overrides_jc
    ov[[mz$z]] <- fastpath$state_z_jc
    list2env(ov, parent = static_parent)
  } else {
    NULL
  }

  eval_log_joint_mat <- function(p_t) {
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

    if (!is.null(fastpath)) {
      if (!is.null(z_homog)) {
        if (identical(z_homog$dist, "dcat")) {
          p_z <- torch::torch_clamp(as_jtp_t(eval(z_homog$expr, base_env)), min = 1e-15)
          lp_z_mat <- torch::torch_log(p_z / torch::torch_sum(p_z))$unsqueeze(1L)
        } else {
          z_l <- as_jtp_t(eval(z_homog$expr, base_env))
          lp_z_mat <- (z_l - torch::torch_logsumexp(z_l, dim = 1L))$unsqueeze(1L)
        }
      } else {
        z_cols <- vector("list", n_class)
        for (c in seq_len(n_class)) {
          z_env <- new.env(parent = base_env)
          z_env[[mz$z]] <- state_z[[c]]
          lp_z_rows <- torch_prog_eval_step(z_step, z_env, dists, ir)
          z_cols[[c]] <- if (isTRUE(mz$multi)) {
            torch::torch_zeros(n_grp, dtype = dt64())$index_add(1L, z_u_idx_t, lp_z_rows)
          } else {
            lp_z_rows
          }
        }
        lp_z_mat <- torch::torch_stack(z_cols, dim = 2L)
      }

      # 單次向量化求值全部 J_eff * n_class 項目×類別機率，完全消除 R for(c in 1:C) 迴圈
      c_env <- new.env(parent = item_static_parent)
      for (v in names(up$ph)) {
        c_env[[v]] <- base_env[[v]]
      }
      for (sp in fastpath$determ_steps) {
        val <- as_jtp_t(eval(sp$rhs, c_env))
        dims_jc <- if (val$ndim > 1L) as.integer(val$shape) else fastpath$JC
        c_env[[sp$target]] <- jtp_arr(val, dims_jc)
      }
      ysp <- fastpath$y_step
      if (identical(ysp$dist, "dbern_logit")) {
        eta_jc <- as_jtp_t(eval(ysp$args$eta, c_env))
        log_p1 <- (-torch::nnf_softplus(-eta_jc))$view(c(n_class, fastpath$J_eff))$t()
        log_p0 <- (-torch::nnf_softplus(eta_jc))$view(c(n_class, fastpath$J_eff))$t()
      } else {
        p_jc <- torch::torch_clamp(as_jtp_t(eval(ysp$args$prob, c_env)), min = 1e-15, max = 1 - 1e-15)
        log_p1 <- torch::torch_log(p_jc)$view(c(n_class, fastpath$J_eff))$t()
        log_p0 <- torch::torch_log(1 - p_jc)$view(c(n_class, fastpath$J_eff))$t()
      }

      ll_obs_mat <- torch::torch_matmul(fastpath$Y1_t, log_p1) + torch::torch_matmul(fastpath$Y0_t, log_p0)
      return(list(
        outer_ll = outer_ll,
        log_joint_mat = ll_obs_mat + lp_z_mat,
        jac_t = up$jac_t
      ))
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

  obj <- torch_make_obj(prog, eval_fn = eval_nll, report_fn = report_fn,
    he_mode = he_mode, he_max_d = he_max_d)
  obj$env$unit_ll_t <- function(p_t) {
    torch::torch_logsumexp(eval_log_joint_mat(p_t)$log_joint_mat, dim = 2L)
  }
  obj
}


# 遞迴替換 AST 中的符號名稱（用於將轉移宣告 LHS 的 z[i, t] 與 RHS 的 z[i, t-1] 分離）
enum_subst_sym <- function(e, old_nm, new_nm) {
  if (is.name(e)) {
    return(if (identical(as.character(e), old_nm)) as.name(new_nm) else e)
  }
  if (!is.call(e)) return(e)
  for (k in seq_along(e)) {
    if (!(is.symbol(e[[k]]) && !nzchar(as.character(e[[k]])))) {
      e[[k]] <- enum_subst_sym(e[[k]], old_nm, new_nm)
    }
  }
  e
}

# 一階離散馬可夫鏈（LTA / HMM）精確可微 Forward-Backward 引擎（O(N * T * K^2)）
torch_enum_markov_obj <- function(prog, mz, he_mode = "auto", he_max_d = 30L) {
  ir <- prog$meta$ir
  mk <- mz$markov
  n_units <- as.integer(mk$n_units)
  n_time <- as.integer(mk$n_time)
  K <- as.integer(mz$n_class)
  z_nm <- mz$z
  z_dims <- ir$vars[[z_nm]]$dims %||% length(ir$values[[z_nm]])
  n_z_tot <- prod(z_dims)

  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env
  static_parent <- prog$meta$static_parent %||% list2env(static_env, parent = prog$meta$math_env %||% torch_prog_math_env())
  dists <- prog$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))

  outer_k <- ir$order[!ir$order %in% c(mz$z_decl, mz$block_decl)]
  block_k <- ir$order[ir$order %in% mz$block_decl]

  outer_steps <- Filter(Negate(is.null), lapply(outer_k, \(k) {
    torch_prog_compile_decl(ir$decls[[k]], ir, k, row_in_obj, need_det)
  }))

  in_mz <- !is.na(mz$label)
  need_det_mz <- need_det | in_mz

  # 編譯初始狀態宣告與轉移宣告
  init_decls <- unique(ir$row_decl[mk$init_gid])
  trans_decls <- unique(ir$row_decl[mk$trans_gid])
  if (length(intersect(init_decls, trans_decls)) > 0L) {
    stop("torch_enum_markov_obj: initial and transition rows must be in separate declarations", call. = FALSE)
  }

  init_steps <- Filter(Negate(is.null), lapply(init_decls, \(kd) {
    sp <- torch_prog_compile_decl(ir$decls[[kd]], ir, kd, in_mz, need_det_mz)
    if (is.null(sp)) return(NULL)
    rows_k <- ir_decl_rows(ir, kd)
    act <- which(in_mz[rows_k])
    pos_z <- match(rows_k[act], mz$z_gid)
    sp$u_idx_t <- tl(mk$unit_of_z[pos_z])
    sp
  }))

  z_cur_nm <- ".jaba_mk_z_cur"
  trans_steps <- Filter(Negate(is.null), lapply(trans_decls, \(kd) {
    sp <- torch_prog_compile_decl(ir$decls[[kd]], ir, kd, in_mz, need_det_mz)
    if (is.null(sp)) return(NULL)
    sp$lhs <- enum_subst_sym(sp$lhs, z_nm, z_cur_nm)
    rows_k <- ir_decl_rows(ir, kd)
    act <- which(in_mz[rows_k])
    pos_z <- match(rows_k[act], mz$z_gid)
    u_tr <- as.integer(mk$unit_of_z[pos_z])
    t_tr <- as.integer(mk$time_of_z[pos_z]) - 1L
    sp$tr_idx_t <- tl((u_tr - 1L) * (n_time - 1L) + t_tr)
    sp
  }))

  # 編譯觀測發射宣告（依 (unit, time) 索引累加，並過濾遺漏觀測列 ir$row_obs）
  block_steps <- Filter(Negate(is.null), lapply(block_k, \(k) {
    dk <- ir$decls[[k]]
    in_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) &&
                !identical(dk$dist, "dinterval")) {
      in_mz & ir$row_obs
    } else {
      in_mz
    }
    sp <- torch_prog_compile_decl(dk, ir, k, in_k, need_det_mz)
    if (is.null(sp)) return(NULL)
    if (sp$type == "stoch") {
      rows_k <- ir_decl_rows(ir, k)
      act <- which(in_k[rows_k])
      u_a <- as.integer(mz$label[rows_k[act]])
      t_a <- as.integer(mk$time_label[rows_k[act]])
      if (anyNA(t_a)) {
        stop("torch_enum_markov_obj: missing time_label on Markov emission rows", call. = FALSE)
      }
      sp$ut_idx_t <- tl((u_a - 1L) * n_time + t_a)
    }
    sp
  }))

  state_z <- lapply(seq_len(K), \(c_k) jtp_arr(tl(rep(as.integer(c_k), n_z_tot)), z_dims))

  eval_forward <- function(p_t, need_backward = FALSE) {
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

    # 1. log_pi0: [n_units, K]
    pi0_cols <- vector("list", K)
    for (k_c in seq_len(K)) {
      env_k <- new.env(parent = base_env)
      env_k[[z_nm]] <- state_z[[k_c]]
      acc <- torch::torch_zeros(n_units, dtype = dt64())
      for (sp in init_steps) {
        lp_r <- torch_prog_eval_step(sp, env_k, dists, ir)
        if (!is.null(lp_r)) acc <- acc$index_add(1L, sp$u_idx_t, lp_r)
      }
      pi0_cols[[k_c]] <- acc
    }
    log_pi0 <- torch::torch_stack(pi0_cols, dim = 2L)

    # 2. log_trans: [n_units, n_time - 1, K_prev, K_cur]
    n_tr_tot <- n_units * (n_time - 1L)
    tr_prev_list <- vector("list", K)
    for (kp in seq_len(K)) {
      tr_cur_list <- vector("list", K)
      for (kc in seq_len(K)) {
        env_tr <- new.env(parent = base_env)
        env_tr[[z_nm]] <- state_z[[kp]]
        env_tr[[z_cur_nm]] <- state_z[[kc]]
        acc_tr <- torch::torch_zeros(n_tr_tot, dtype = dt64())
        for (sp in trans_steps) {
          lp_r <- torch_prog_eval_step(sp, env_tr, dists, ir)
          if (!is.null(lp_r)) acc_tr <- acc_tr$index_add(1L, sp$tr_idx_t, lp_r)
        }
        tr_cur_list[[kc]] <- acc_tr$view(c(n_units, n_time - 1L))
      }
      tr_prev_list[[kp]] <- torch::torch_stack(tr_cur_list, dim = 3L) # [n_units, n_time - 1, K_cur]
    }
    log_trans <- torch::torch_stack(tr_prev_list, dim = 3L) # [n_units, n_time - 1, K_prev, K_cur]

    # 3. log_emit: [n_units, n_time, K]
    n_ut <- n_units * n_time
    emit_cols <- vector("list", K)
    for (k_c in seq_len(K)) {
      env_e <- new.env(parent = base_env)
      env_e[[z_nm]] <- state_z[[k_c]]
      acc_e <- torch::torch_zeros(n_ut, dtype = dt64())
      for (sp in block_steps) {
        lp_r <- torch_prog_eval_step(sp, env_e, dists, ir)
        if (!is.null(lp_r)) {
          acc_e <- acc_e$index_add(1L, sp$ut_idx_t, lp_r)
          if (sp$trunc_add != 0) acc_e <- acc_e + sp$trunc_add / n_ut
        }
      }
      emit_cols[[k_c]] <- acc_e$view(c(n_units, n_time))
    }
    log_emit <- torch::torch_stack(emit_cols, dim = 3L)

    # 4. Forward recursion in log-space
    alpha_list <- vector("list", n_time)
    alpha_list[[1L]] <- log_pi0 + log_emit[, 1L, ]
    for (tt_s in 2L:n_time) {
      tr_t <- log_trans[, tt_s - 1L, , ] # [n_units, K_prev, K_cur]
      alpha_list[[tt_s]] <- log_emit[, tt_s, ] +
        torch::torch_logsumexp(alpha_list[[tt_s - 1L]]$unsqueeze(3L) + tr_t, dim = 2L)
    }
    ll_unit <- torch::torch_logsumexp(alpha_list[[n_time]], dim = 2L)

    post_smooth <- NULL
    if (isTRUE(need_backward)) {
      beta_list <- vector("list", n_time)
      beta_list[[n_time]] <- torch::torch_zeros(c(n_units, K), dtype = dt64())
      for (tt_s in rev(seq_len(n_time - 1L))) {
        tr_t <- log_trans[, tt_s, , ]
        nxt <- (log_emit[, tt_s + 1L, ] + beta_list[[tt_s + 1L]])$unsqueeze(2L) # [n_units, 1, K_cur]
        beta_list[[tt_s]] <- torch::torch_logsumexp(tr_t + nxt, dim = 3L) # [n_units, K_prev]
      }
      log_alpha_all <- torch::torch_stack(alpha_list, dim = 2L) # [n_units, n_time, K]
      log_beta_all <- torch::torch_stack(beta_list, dim = 2L)
      log_g <- log_alpha_all + log_beta_all
      log_g <- log_g - torch::torch_logsumexp(log_g, dim = 3L, keepdim = TRUE)
      post_smooth <- as.array(torch::torch_exp(log_g)$to(device = "cpu"))
    }

    list(outer_ll = outer_ll, ll_unit = ll_unit, jac_t = up$jac_t, post_smooth = post_smooth)
  }

  eval_nll <- function(p_t) {
    res <- eval_forward(p_t, need_backward = FALSE)
    ll <- res$outer_ll + torch::torch_sum(res$ll_unit)
    if (!is.null(res$jac_t)) ll <- ll + res$jac_t
    -ll
  }

  report_fn <- function(p) {
    p_num <- unname(as.numeric(p))
    ps <- torch::with_no_grad(eval_forward(tt(p_num), need_backward = TRUE)$post_smooth)
    c(prog$par_list(p), list(post_class = ps))
  }

  obj <- torch_make_obj(prog, eval_fn = eval_nll, report_fn = report_fn,
    he_mode = he_mode, he_max_d = he_max_d)
  obj$env$unit_ll_t <- function(p_t) eval_forward(p_t, need_backward = FALSE)$ll_unit
  obj
}

# 多重 enumerate() 引擎（支援 2 層階層多層次 LCA 如 z_school -> z_person，以及獨立多組離散區塊）
torch_enum_multi_obj <- function(prog, mz_list, he_mode = "auto", he_max_d = 30L) {
  ir <- prog$meta$ir
  n_mz <- length(mz_list)
  if (any(vapply(mz_list, \(m) isTRUE(m$is_markov), logical(1)))) {
    stop("torch_enum_multi_obj: combining markov() with multiple enumerate() variables is not supported yet", call. = FALSE)
  }

  # 偵測依賴關係：dep[a, b] = TRUE 代表 mz_list[[b]]$z 落在 mz_list[[a]]$block_decl 中（a 在 b 上層）
  dep <- matrix(FALSE, n_mz, n_mz)
  for (a in seq_len(n_mz)) {
    for (b in seq_len(n_mz)) {
      if (a != b && any(mz_list[[b]]$z_decl %in% mz_list[[a]]$block_decl)) dep[a, b] <- TRUE
    }
  }

  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env
  static_parent <- prog$meta$static_parent %||% list2env(static_env, parent = prog$meta$math_env %||% torch_prog_math_env())
  dists <- prog$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))

  all_z_decl <- unique(unlist(lapply(mz_list, `[[`, "z_decl"), use.names = FALSE))
  all_blk_decl <- unique(unlist(lapply(mz_list, `[[`, "block_decl"), use.names = FALSE))
  outer_k <- ir$order[!ir$order %in% c(all_z_decl, all_blk_decl)]
  outer_steps <- Filter(Negate(is.null), lapply(outer_k, \(k) {
    torch_prog_compile_decl(ir$decls[[k]], ir, k, row_in_obj, need_det)
  }))

  make_state_z <- function(mz_i) {
    n_g <- mz_i$n_grp
    n_c <- mz_i$n_class
    if (isTRUE(mz_i$multi)) {
      n_attr <- ncol(mz_i$state_tab)
      lapply(seq_len(n_c), \(c) jtp_arr(tt(as.numeric(matrix(rep(mz_i$state_tab[c, ], each = n_g), n_g, n_attr))), c(n_g, n_attr)))
    } else {
      lapply(seq_len(n_c), \(c) jtp_arr(tl(rep(as.integer(c), n_g)), n_g))
    }
  }

  # 情況 1：完全獨立的多組離散變數（若共用同一觀測區塊則明確報錯，避免靜默缺變數）
  if (!any(dep)) {
    all_blk_seq <- unlist(lapply(mz_list, `[[`, "block_decl"), use.names = FALSE)
    if (anyDuplicated(all_blk_seq) > 0L) {
      stop("torch_enum_multi_obj: crossed or shared-likelihood multiple |> enumerate() variables are not supported; combine them into a single multi-attribute |> enumerate() or a hierarchical parent -> child structure",
        call. = FALSE)
    }
    compiled_mzs <- lapply(mz_list, \(mz_i) {
      in_m <- !is.na(mz_i$label)
      nd_m <- need_det | in_m
      z_sp <- torch_prog_compile_decl(ir$decls[[mz_i$z_decl]], ir, mz_i$z_decl, in_m, nd_m)
      z_ra <- ir_decl_rows(ir, mz_i$z_decl)[which(in_m[ir_decl_rows(ir, mz_i$z_decl)])]
      bk_i <- ir$order[ir$order %in% mz_i$block_decl]
      b_sps <- Filter(Negate(is.null), lapply(bk_i, \(k) {
        dk <- ir$decls[[k]]
        in_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) &&
                    !identical(dk$dist, "dinterval")) {
          in_m & ir$row_obs
        } else {
          in_m
        }
        sp <- torch_prog_compile_decl(dk, ir, k, in_k, nd_m)
        if (!is.null(sp) && sp$type == "stoch") {
          rk <- ir_decl_rows(ir, k)
          sp$u_idx_t <- tl(mz_i$label[rk[which(in_k[rk])]])
        }
        sp
      }))
      list(mz = mz_i, z_step = z_sp, z_u_idx_t = tl(mz_i$label[z_ra]),
           block_steps = b_sps, state_z = make_state_z(mz_i))
    })

    eval_indep_core <- function(p_t) {
      up <- prog$unpack(p_t)
      base_env <- new.env(parent = static_parent)
      for (v in names(up$ph)) {
        dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
        base_env[[v]] <- jtp_arr(up$ph[[v]], dims)
      }
      ll <- tt(0)
      for (sp in outer_steps) {
        lp <- torch_prog_eval_step(sp, base_env, dists, ir)
        if (!is.null(lp)) {
          ll <- ll + torch::torch_sum(lp)
          if (sp$trunc_add != 0) ll <- ll + sp$trunc_add
        }
      }
      ll_u_list <- vector("list", length(compiled_mzs))
      lj_list <- vector("list", length(compiled_mzs))
      names(ll_u_list) <- vapply(compiled_mzs, \(cm) cm$mz$z, character(1))
      names(lj_list) <- names(ll_u_list)
      for (ci in seq_along(compiled_mzs)) {
        cm <- compiled_mzs[[ci]]
        mz_i <- cm$mz
        cols <- vector("list", mz_i$n_class)
        for (c_k in seq_len(mz_i$n_class)) {
          ce <- new.env(parent = base_env)
          ce[[mz_i$z]] <- cm$state_z[[c_k]]
          lp_z <- torch_prog_eval_step(cm$z_step, ce, dists, ir)
          lp_u <- if (isTRUE(mz_i$multi)) {
            torch::torch_zeros(mz_i$n_grp, dtype = dt64())$index_add(1L, cm$z_u_idx_t, lp_z)
          } else {
            lp_z
          }
          for (sp in cm$block_steps) {
            lp_r <- torch_prog_eval_step(sp, ce, dists, ir)
            if (!is.null(lp_r)) lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_r)
          }
          cols[[c_k]] <- lp_u
        }
        lj_mat <- torch::torch_stack(cols, dim = 2L)
        ll_u_i <- torch::torch_logsumexp(lj_mat, dim = 2L)
        lj_list[[ci]] <- lj_mat
        ll_u_list[[ci]] <- ll_u_i
        ll <- ll + torch::torch_sum(ll_u_i)
      }
      if (!is.null(up$jac_t)) ll <- ll + up$jac_t
      list(nll = -ll, ll_u_list = ll_u_list, lj_list = lj_list)
    }

    report_indep <- function(p) {
      ev <- torch::with_no_grad(eval_indep_core(tt(unname(as.numeric(p)))))
      pc_list <- lapply(names(ev$lj_list), \(zn) {
        lj_m <- ev$lj_list[[zn]]
        lu_v <- ev$ll_u_list[[zn]]$unsqueeze(2L)
        as.matrix(torch::torch_exp(lj_m - lu_v)$to(device = "cpu"))
      })
      names(pc_list) <- names(ev$lj_list)
      c(prog$par_list(p), list(post_class = pc_list))
    }

    obj <- torch_make_obj(prog, eval_fn = function(p_t) eval_indep_core(p_t)$nll,
      report_fn = report_indep, he_mode = he_mode, he_max_d = he_max_d)
    ng_all <- vapply(compiled_mzs, \(cm) as.integer(cm$mz$n_grp), integer(1))
    if (length(unique(ng_all)) == 1L) {
      obj$env$unit_ll_t <- function(p_t) {
        ev <- eval_indep_core(p_t)
        Reduce(`+`, ev$ll_u_list)
      }
      obj$env$n_outer_obs <- 0L
      obj$env$unit_n_obs <- rep(1L, ng_all[1L])
    }
    return(obj)
  }

  # 情況 2：2 層階層多層次離散潛類別（z_upper -> z_lower -> y，如 Multilevel LCA）
  if (n_mz != 2L || sum(dep) != 1L) {
    stop("torch_enum_multi_obj: hierarchical enumerate() currently supports 2 nested discrete layers (e.g. school -> person)",
      call. = FALSE)
  }
  idx_up <- which(rowSums(dep) == 1L)
  idx_lo <- which(colSums(dep) == 1L)
  mz_up <- mz_list[[idx_up]]
  mz_lo <- mz_list[[idx_lo]]

  in_up <- !is.na(mz_up$label)
  in_lo <- !is.na(mz_lo$label)
  in_both <- in_up | in_lo
  nd_both <- need_det | in_both

  z_up_step <- torch_prog_compile_decl(ir$decls[[mz_up$z_decl]], ir, mz_up$z_decl, in_up, nd_both)
  z_up_ra <- ir_decl_rows(ir, mz_up$z_decl)[which(in_up[ir_decl_rows(ir, mz_up$z_decl)])]
  z_up_u_idx_t <- tl(mz_up$label[z_up_ra])

  z_lo_step <- torch_prog_compile_decl(ir$decls[[mz_lo$z_decl]], ir, mz_lo$z_decl, in_lo, nd_both)
  z_lo_ra <- ir_decl_rows(ir, mz_lo$z_decl)[which(in_lo[ir_decl_rows(ir, mz_lo$z_decl)])]
  z_lo_u_idx_t <- tl(mz_lo$label[z_lo_ra])

  # 每個下層單位（student）屬於哪個上層群組（school）
  up_of_lo <- as.integer(mz_up$label[mz_lo$z_gid])
  if (anyNA(up_of_lo)) {
    stop("torch_enum_multi_obj: every lower-level discrete unit must belong to an upper-level group", call. = FALSE)
  }
  # 依下層單位編號 1..n_lo 對應上層群組
  lo_unit_map <- tapply(up_of_lo, mz_lo$label[mz_lo$z_gid], `[`, 1L)
  up_of_lo_t <- tl(as.integer(lo_unit_map[seq_len(mz_lo$n_grp)]))

  lo_blk_k <- ir$order[ir$order %in% mz_lo$block_decl]
  up_only_k <- ir$order[ir$order %in% setdiff(mz_up$block_decl, c(mz_lo$z_decl, mz_lo$block_decl))]

  lo_block_steps <- Filter(Negate(is.null), lapply(lo_blk_k, \(k) {
    dk <- ir$decls[[k]]
    in_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) &&
                !identical(dk$dist, "dinterval")) {
      in_lo & ir$row_obs
    } else {
      in_lo
    }
    sp <- torch_prog_compile_decl(dk, ir, k, in_k, nd_both)
    if (!is.null(sp) && sp$type == "stoch") {
      rk <- ir_decl_rows(ir, k)
      sp$u_idx_t <- tl(mz_lo$label[rk[which(in_k[rk])]])
    }
    sp
  }))
  up_only_steps <- Filter(Negate(is.null), lapply(up_only_k, \(k) {
    dk <- ir$decls[[k]]
    in_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) &&
                !identical(dk$dist, "dinterval")) {
      in_up & ir$row_obs
    } else {
      in_up
    }
    sp <- torch_prog_compile_decl(dk, ir, k, in_k, nd_both)
    if (!is.null(sp) && sp$type == "stoch") {
      rk <- ir_decl_rows(ir, k)
      sp$u_idx_t <- tl(mz_up$label[rk[which(in_k[rk])]])
    }
    sp
  }))

  state_z_up <- make_state_z(mz_up)
  state_z_lo <- make_state_z(mz_lo)

  eval_hier <- function(p_t, need_post_lo = FALSE) {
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

    up_cols <- vector("list", mz_up$n_class)
    p_lo_given_up <- if (isTRUE(need_post_lo)) vector("list", mz_up$n_class) else NULL
    for (cu in seq_len(mz_up$n_class)) {
      env_u <- new.env(parent = base_env)
      env_u[[mz_up$z]] <- state_z_up[[cu]]
      lp_zu <- torch_prog_eval_step(z_up_step, env_u, dists, ir)
      lp_up_c <- if (isTRUE(mz_up$multi)) {
        torch::torch_zeros(mz_up$n_grp, dtype = dt64())$index_add(1L, z_up_u_idx_t, lp_zu)
      } else {
        lp_zu
      }
      for (sp in up_only_steps) {
        lp_r <- torch_prog_eval_step(sp, env_u, dists, ir)
        if (!is.null(lp_r)) lp_up_c <- lp_up_c$index_add(1L, sp$u_idx_t, lp_r)
      }

      lo_cols <- vector("list", mz_lo$n_class)
      for (cl in seq_len(mz_lo$n_class)) {
        env_l <- new.env(parent = env_u)
        env_l[[mz_lo$z]] <- state_z_lo[[cl]]
        lp_zl <- torch_prog_eval_step(z_lo_step, env_l, dists, ir)
        lp_lo_c <- if (isTRUE(mz_lo$multi)) {
          torch::torch_zeros(mz_lo$n_grp, dtype = dt64())$index_add(1L, z_lo_u_idx_t, lp_zl)
        } else {
          lp_zl
        }
        for (sp in lo_block_steps) {
          lp_r <- torch_prog_eval_step(sp, env_l, dists, ir)
          if (!is.null(lp_r)) lp_lo_c <- lp_lo_c$index_add(1L, sp$u_idx_t, lp_r)
        }
        lo_cols[[cl]] <- lp_lo_c
      }
      lo_mat_cu <- torch::torch_stack(lo_cols, dim = 2L)
      ll_lo_unit <- torch::torch_logsumexp(lo_mat_cu, dim = 2L)
      if (isTRUE(need_post_lo)) {
        p_lo_given_up[[cu]] <- torch::torch_exp(lo_mat_cu - ll_lo_unit$unsqueeze(2L))
      }
      ll_up_from_lo <- torch::torch_zeros(mz_up$n_grp, dtype = dt64())$index_add(1L, up_of_lo_t, ll_lo_unit)
      up_cols[[cu]] <- lp_up_c + ll_up_from_lo
    }
    log_joint_up <- torch::torch_stack(up_cols, dim = 2L)
    ll_up <- torch::torch_logsumexp(log_joint_up, dim = 2L)
    list(outer_ll = outer_ll, log_joint_up = log_joint_up, ll_up = ll_up, jac_t = up$jac_t,
      p_lo_given_up = p_lo_given_up)
  }

  eval_nll <- function(p_t) {
    res <- eval_hier(p_t)
    ll <- res$outer_ll + torch::torch_sum(res$ll_up)
    if (!is.null(res$jac_t)) ll <- ll + res$jac_t
    -ll
  }

  report_fn <- function(p) {
    p_num <- unname(as.numeric(p))
    pcs <- torch::with_no_grad({
      res <- eval_hier(tt(p_num), need_post_lo = TRUE)
      p_up_t <- torch::torch_exp(res$log_joint_up - res$ll_up$unsqueeze(2L))
      p_up_at_lo <- p_up_t$index_select(1L, up_of_lo_t)
      p_lo_stack <- torch::torch_stack(res$p_lo_given_up, dim = 2L)
      p_lo_t <- torch::torch_sum(p_up_at_lo$unsqueeze(3L) * p_lo_stack, dim = 2L)
      list(
        up = as.matrix(p_up_t$to(device = "cpu")),
        lo = as.matrix(p_lo_t$to(device = "cpu"))
      )
    })
    pc_all <- stats::setNames(list(pcs$up, pcs$lo), c(mz_up$z, mz_lo$z))
    c(prog$par_list(p), list(post_class = pcs$up, post_class_lower = pcs$lo, post_class_all = pc_all))
  }

  obj <- torch_make_obj(prog, eval_fn = eval_nll, report_fn = report_fn,
    he_mode = he_mode, he_max_d = he_max_d)
  obj$env$unit_ll_t <- function(p_t) eval_hier(p_t)$ll_up
  obj
}
