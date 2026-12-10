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
  if (is.null(mz)) {
    stop("torch_enum_obj: the model has no `marginalize` (|> enumerate()) variable", call. = FALSE)
  }
  if (length(ir$layer$vars$random) > 0L || length(ir$layer$vars$sr) > 0L) {
    stop("torch_enum_obj: combined enumerate() + random/sr is not supported yet (planned in M2)", call. = FALSE)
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
