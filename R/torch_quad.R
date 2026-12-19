# M2: 純 torch 批次求積引擎（|> integrate() / |> quadrature() / |> grid()，含混合 enumerate() + integrate()）
# 直接建構在 M0 torch_program 之上，完全不經過 RTMB。

#' Build a pure-torch quadrature objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_quad_obj <- function(prog, points = NULL, adaptive = TRUE, he_mode = "auto",
                           he_max_d = 30L, allow_random = FALSE) {
  ir <- prog$meta$ir
  sr_vars <- ir$layer$vars$sr
  if (length(ir$layer$mz_list %||% list()) > 1L) {
    stop("torch_quad_obj: combining multiple |> enumerate() variables with |> quadrature() is not supported yet",
      call. = FALSE)
  }
  mz <- ir$layer$mz
  if (length(sr_vars) == 0L) {
    stop("torch_quad_obj: the model has no `sr` (|> integrate() / |> quadrature()) variable", call. = FALSE)
  }
  if (!allow_random && length(ir$layer$vars$random) > 0L) {
    stop("torch_quad_obj: combined |> laplace() + |> integrate() is not routed here yet", call. = FALSE)
  }

  ul <- unit_labels(ir, sr_vars, if (!is.null(mz)) mz$z else character(), ir$layer$idx[sr_vars])
  n_unit <- ul$n_unit
  sr_elem_counts <- tabulate(ul$elem_unit, nbins = n_unit)
  if (length(unique(sr_elem_counts)) != 1L) {
    stop("torch_quad_obj: all units must have the same latent dimension", call. = FALSE)
  }
  d_u <- as.integer(sr_elem_counts[1L])
  if (d_u > 6L) {
    stop(sprintf(paste0("torch_quad_obj: an integrate() unit has %d latent elements, but quadrature supports at most 6. ",
      "A whole-vector read such as sum(u) or mean(u) joins all elements into one unit; for higher dimensions use ",
      "jaba_gva() or |> laplace()"), d_u), call. = FALSE)
  }
  sr_v <- sr_vars[1L]
  sr_dims <- ir$vars[[sr_v]]$dims %||% length(ir$values[[sr_v]])
  # 快速路徑把唯一的 sr 變數當成 (n_unit, d_u) 的矩陣（單位是第一個索引）。z[k, g] 這種單位在第二個索引的
  # 寫法不符合，要走一般路徑（照 unit_labels 的元素順序重排），不然會悄悄算錯（第八輪）
  sr_unit_first <- d_u == 1L || (length(sr_dims) == 2L && sr_dims[1L] == n_unit &&
    identical(as.integer(ul$elem_unit), rep(seq_len(n_unit), d_u)))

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

  sr_grid_spec <- prog$meta$sr_grid
  has_explicit_grid <- !is.null(sr_grid_spec)
  if (has_explicit_grid) {
    adaptive <- FALSE
    grid_1d_of <- function(ax) {
      raw_g <- if (is.list(sr_grid_spec)) {
        if (length(sr_vars) >= ax && sr_vars[ax] %in% names(sr_grid_spec)) {
          sr_grid_spec[[sr_vars[ax]]]
        } else {
          sr_grid_spec[[min(ax, length(sr_grid_spec))]]
        }
      } else {
        sr_grid_spec
      }
      nd <- sort(unique(as.numeric(raw_g)))
      if (length(nd) == 0L || any(!is.finite(nd))) {
        stop("torch_quad_obj: `grid(nodes = ...)` must contain finite numeric nodes", call. = FALSE)
      }
      wt <- if (length(nd) == 1L) {
        1.0
      } else {
        df <- diff(nd)
        c(df[1L], 0.5 * (df[-length(df)] + df[-1L]), df[length(df)])
      }
      list(nodes = nd, weights = wt)
    }
    g_axes <- lapply(seq_len(d_u), grid_1d_of)
    if (d_u == 1L) {
      Z <- matrix(g_axes[[1L]]$nodes, ncol = 1L)
      w_prod <- g_axes[[1L]]$weights
    } else {
      g_idx <- do.call(expand.grid, lapply(g_axes, \(ga) seq_along(ga$nodes)))
      Z <- do.call(cbind, lapply(seq_len(d_u), \(j) g_axes[[j]]$nodes[g_idx[[j]]]))
      w_prod <- Reduce(`*`, lapply(seq_len(d_u), \(j) g_axes[[j]]$weights[g_idx[[j]]]))
    }
    Q <- nrow(Z)
    log_w_raw <- log(w_prod)
    quad_rule <- "grid"
  } else {
    # 沒給點數時一律用乘積 Gauss-Hermite，每維 default_quad_points(d_u) 點（3 維 7 點，和 frontend 與文件一致）。
    # 以前 3 到 6 維預設走 Stroud 7 次規則（3 維只有 27 點），最佳化器會利用它的求積誤差：
    # 探測 D 格 d = 3 的 a 跑到 3.3e4，nll 比真值低 561，收斂碼 0（2026-12-13）
    points_arg <- points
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
    quad_rule <- "product"
    # 只給測試用：重現 2026-12-13 以前 3 到 6 維的預設（Stroud 7 次規則，3 維 27 點），檢查鑑別度的盒限制擋得住壞解
    if (isTRUE(getOption("jaba.torch.test_stroud7")) && d_u %in% 3:6 && is.null(points_arg) && is.null(prog$meta$sr_adaptive)) {
      st7 <- stroud7_rule(d_u)
      Z <- st7$x
      Q <- nrow(Z)
      log_w_raw <- log(st7$w) - rowSums(stats::dnorm(Z, log = TRUE))
      quad_rule <- "stroud7"
    }
  }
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
    sp$decl_k <- k
    sp
  }))

  # 非中心化先驗重參數（Non-Centered AGHQ）：當 1D 完整求積變數 sr_v 的先驗為 dnorm(mu, sd)
  # 且 mu 或 sd 依賴外層參數或 Laplace 隨機效果（例如三層巢狀 IRT 的 theta ~ normal(u[school], sw)）時，
  # 以精確變數變換 theta = mu + sd * z（z ~ N(0, 1)）在 z 空間執行求積。
  # 優點：sd -> 0 時不出現 Dirac-delta 鋸齒失真（aliasing）、u 移動時求積節點自動跟隨且零 1/sd^2 奇異性。
  nc_prior <- NULL
  if (d_u == 1L && length(sr_vars) == 1L && isTRUE(sr_specs[[sr_v]]$full) && isTRUE(sr_unit_first) &&
      is.null(mz) && !has_explicit_grid) {
    block_det_targets <- unique(vapply(block_steps, \(sp) if (identical(sp$type, "determ")) sp$target else NA_character_, character(1)))
    block_det_targets <- block_det_targets[!is.na(block_det_targets)]
    dyn_vars <- unique(c(ir$layer$vars$fixed, ir$layer$vars$random,
      setdiff(names(Filter(\(v) isTRUE(v$defined), ir$vars)), block_det_targets)))
    for (si in seq_along(block_steps)) {
      sp <- block_steps[[si]]
      if (identical(sp$type, "stoch") && identical(sp$target, sr_v) && identical(sp$dist, "dnorm") &&
          is.null(sp$trunc) && identical(sp$n_active, n_unit)) {
        u_map_i <- as.integer(sp$u_idx_t$to(device = "cpu"))
        if (identical(u_map_i, seq_len(n_unit))) {
          arg_syms <- unique(unlist(lapply(sp$args, all.vars), use.names = FALSE))
          if (any(arg_syms %in% dyn_vars) && !any(arg_syms %in% sr_vars) && !any(arg_syms %in% block_det_targets)) {
            nc_prior <- list(step_idx = si, k = sp$decl_k, sp = sp)
            break
          }
        }
      }
    }
  }
  block_steps_eval <- if (!is.null(nc_prior)) block_steps[-nc_prior$step_idx] else block_steps
  half_log2pi_nc <- 0.5 * log(2 * pi)
  eval_nc_prior <- function(class_env) {
    av <- lapply(nc_prior$sp$args, \(ae) as_jtp_t(eval(ae, class_env)))
    mu_t <- if (!is.null(av$mean)) av$mean else av[[1L]]
    sd_t <- if (!is.null(av$sd)) {
      av$sd
    } else if (!is.null(av$var)) {
      torch::torch_sqrt(av$var)
    } else {
      (if (!is.null(av$tau)) av$tau else av[[2L]])^(-0.5)
    }
    mu_t <- mu_t$reshape(c(-1L))
    sd_t <- sd_t$reshape(c(-1L))
    if (mu_t$numel() == 1L) mu_t <- mu_t$expand(n_unit)
    if (sd_t$numel() == 1L) sd_t <- sd_t$expand(n_unit)
    list(mu = mu_t, sd = sd_t)
  }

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

  # 編譯期偵測：單一分組 sr 變數，或多個 1D 完整分組 sr 變數（如 RT-IRT 的 ability + speed），自動做 Q-chunking 控制記憶體
  multi_sr_1d <- length(sr_vars) > 1L && length(sr_vars) == d_u &&
    all(vapply(sr_vars, \(v) isTRUE(sr_specs[[v]]$full) && sr_specs[[v]]$n_v == n_unit &&
      length(sr_specs[[v]]$dims) == 1L, logical(1))) &&
    identical(as.integer(ul$elem_unit), rep(seq_len(n_unit), times = d_u))

  build_quad_q_batch <- function(Q_chunk) {
    single_ok <- length(sr_vars) == 1L && isTRUE(sr_specs[[sr_v]]$full) && sr_unit_first
    if ((!single_ok && !multi_sr_1d) || !is.null(mz) ||
        Q_chunk <= 1L || length(block_steps) == 0L) return(NULL)
    if (any(vapply(block_steps, \(sp) identical(sp$type, "censor"), logical(1)))) return(NULL)
    grids <- lapply(block_k, \(k) ir$decls[[k]]$grid)
    if (any(vapply(grids, ncol, integer(1)) != 1L)) return(NULL)
    n_rows_k <- vapply(block_k, \(k) ir$decls[[k]]$n_rows, integer(1))

    obs_targets_na <- character(0)
    for (k in block_k) {
      rk <- ir_decl_rows(ir, k)
      if (sum(in_sr[rk]) != ir$decls[[k]]$n_rows) return(NULL)
      dk <- ir$decls[[k]]
      if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) &&
          !identical(dk$dist, "dinterval") && any(!ir$row_obs[rk])) {
        if (isTRUE(allow_random)) return(NULL)
        obs_targets_na <- unique(c(obs_targets_na, dk$target))
      }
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
    ext_syms <- setdiff(all_syms, c(grid_cols, sr_vars, determ_targets))

    # 由求積變數算出來的決定性變數（非中心化 u[g] <- sig * z[g]）：它在每個格點的值排成 Q_chunk 個長度 n_rows 的區塊，
    # 別的式子用外部索引（y ~ normal(b + u[g[i]], s) 的 g）去讀它時，索引也要依格點平移。以前沒有平移，
    # 每個格點都讀到第一個格點的 u，-logLik 錯（常態隨機截距 G = 20：1161.55，正確 956.16；2026-12-13 第六輪）
    sr_derived <- sr_vars
    repeat {
      add <- unique(unlist(lapply(block_k, \(k) {
        d <- ir$decls[[k]]
        if (identical(d$type, "determ") && any(all.vars(d$rhs) %in% sr_derived)) d$target else NULL
      })))
      add <- setdiff(add, sr_derived)
      if (length(add) == 0L) break
      sr_derived <- c(sr_derived, add)
    }
    sr_derived_det <- setdiff(sr_derived, sr_vars)
    lat_targets <- sr_vars
    for (tg in sr_derived_det) {
      k_tg <- block_k[vapply(block_k, \(k) identical(ir$decls[[k]]$target, tg), logical(1))]
      ext_idx <- setdiff(unique(unlist(lapply(block_k, \(k) {
        d <- ir$decls[[k]]
        exprs <- if (d$type == "determ") list(d$rhs) else ir_dist_args(d)
        unlist(lapply(exprs, \(ex) find_lat_row_idx_syms(ex, tg)), use.names = FALSE)
      }), use.names = FALSE)), grid_cols)
      if (length(ext_idx) == 0L) next
      # 只有一個式子定義、每個單位一列（區塊長度 n_unit）時才能照單位平移；其他情形走一般路徑
      if (length(k_tg) != 1L || ir$decls[[k_tg]]$n_rows != n_unit) return(NULL)
      lat_targets <- c(lat_targets, tg)
    }
    sr_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else ir_dist_args(d)
      unlist(lapply(exprs, \(ex) unlist(lapply(lat_targets, \(tg) find_lat_row_idx_syms(ex, tg)), use.names = FALSE)), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    any_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, find_any_idx_syms), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    find_nonsr_idx_syms <- function(e) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L && !(as.character(e[[2L]]) %in% lat_targets)) {
        for (a in as.list(e)[-(1:2)]) out <- c(out, collect_syms(a))
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_nonsr_idx_syms(a))
      out
    }
    nonsr_idx_syms <- unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, find_nonsr_idx_syms), use.names = FALSE)
    }), use.names = FALSE))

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
        if (anyNA(val)) return(NULL)
        if (dim(val)[1L] %in% c(n_unit, n_obs) && n_unit != 1L) return(NULL)
        next
      }
      len_v <- length(val)
      if (!len_v %in% c(n_unit, n_obs)) {
        if (anyNA(val)) return(NULL)
        next
      }
      if (anyNA(val)) {
        if (!(nm %in% obs_targets_na)) return(NULL)
        ok_vals <- val[!is.na(val)]
        if (length(ok_vals) == 0L) return(NULL)
        val[is.na(val)] <- ok_vals[1L]
      }
      # 求積變數的單位索引要依格點平移，不論長度是 n_obs 或 n_unit。以前只平移長度 n_obs 的索引，
      # 每人一列的結果（z ~ normal(b0 + b1 * theta[pid], s)）全部讀到第一個格點，-logLik 錯而且沒有警告（2026-12-13 探測 F 格）。
      # 同一個索引也拿去索引別的變數時無法同時平移，改走一般路徑
      if (nm %in% sr_idx_syms) {
        if (nm %in% nonsr_idx_syms) return(NULL)
        # 平移的前提：索引值就是單位在 u_all 裡的位置（元素 i 屬於單位 i）。只平移 sr 變數第一個索引位置的符號
        stopifnot(all(val >= 1 & val <= n_unit), all(ul$elem_unit[as.integer(val)] == as.integer(val)))
        shifted <- rep(as.integer(val), times = Q_chunk) + rep((seq_len(Q_chunk) - 1L) * n_unit, each = len_v)
        q_overrides[[nm]] <- jtp_arr(tt(as.numeric(shifted)), Q_chunk * len_v, t_long = tl(shifted))
      } else if (nm %in% any_idx_syms) {
        rep_i <- rep(as.integer(val), times = Q_chunk)
        q_overrides[[nm]] <- jtp_arr(tt(as.numeric(rep_i)), Q_chunk * len_v, t_long = tl(rep_i))
      } else {
        q_overrides[[nm]] <- jtp_arr(tt(rep(as.numeric(val), times = Q_chunk)), Q_chunk * len_v)
      }
    }

    for (nm_na in obs_targets_na) {
      if (!(nm_na %in% names(q_overrides))) return(NULL)
    }

    const_env <- list2env(ir$inputs, parent = baseenv())
    q_steps <- list()
    for (i in seq_along(block_k)) {
      k <- block_k[i]
      if (!is.null(nc_prior) && identical(k, nc_prior$k)) next
      d <- ir$decls[[k]]
      n_q_rows <- Q_chunk * d$n_rows
      sub_q <- stats::setNames(list(seq_len(n_q_rows)), colnames(d$grid)[1L])
      vec_q <- function(e, is_lhs = FALSE) {
        if (is.name(e)) {
          nm <- as.character(e)
          if (nm %in% names(sub_q)) return(sub_q[[nm]])
          if (!is_lhs && n_q_rows > 1L && nm %in% names(ir$vars)) {
            vd <- ir$vars[[nm]]$dims
            if (length(vd) == 1L && vd[1L] > 1L && !(nm %in% sr_vars)) return(call("jtp_rowvec", e, n_q_rows))
          }
          return(e)
        }
        if (!is.call(e)) return(e)
        if (identical(e[[1L]], as.name("["))) {
          var <- e[[2L]]
          raw_idx <- as.list(e)[-(1:2)]
          loop_axes <- vapply(raw_idx, \(ix) {
            !(is.symbol(ix) && !nzchar(as.character(ix))) && any(all.vars(ix) %in% names(sub_q))
          }, logical(1))
          has_loop <- any(loop_axes)
          idx <- lapply(raw_idx, \(ix) if (is.symbol(ix) && !nzchar(as.character(ix))) NULL else vec_q(ix, is_lhs = TRUE))
          if (!has_loop) {
            idx_c <- lapply(raw_idx, \(ix) if (is.symbol(ix) && !nzchar(as.character(ix))) quote(expr = ) else vec_q(ix, is_lhs = TRUE))
            br_call <- as.call(c(list(as.name("["), var), idx_c))
            if (!is_lhs && n_q_rows > 1L && length(raw_idx) == 1L) return(call("jtp_rowvec", br_call, n_q_rows))
            return(br_call)
          }
          if (length(idx) == 1L) return(as.call(list(as.name("["), var, idx[[1L]])))
          return(call("jtp_slice", var, as.call(c(list(as.name("list")), idx)), loop_axes, n_q_rows))
        }
        as.call(c(list(e[[1L]]), lapply(as.list(e)[-1L], vec_q, is_lhs = is_lhs)))
      }
      prep_q <- function(e, is_lhs = FALSE) vec_q(expand_ranges(e, const_env), is_lhs = is_lhs)
      if (d$type == "determ") {
        if (d$target %in% all.vars(d$rhs)) return(NULL)
        q_steps[[length(q_steps) + 1L]] <- list(
          type = "determ", target = d$target, recursive = FALSE, full = TRUE,
          rhs = prep_q(d$rhs), n_tot = n_q_rows
        )
      } else {
        rows_k <- ir_decl_rows(ir, k)
        active_k <- which(in_sr[rows_k])
        ru <- row_unit[rows_k[active_k]]
        u_q <- rep(ru, times = Q_chunk) + rep((seq_len(Q_chunk) - 1L) * n_unit, each = length(ru))
        args_v <- lapply(ir_dist_args(d), prep_q)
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
        } else if (identical(dist_name, "dbin") && is.call(args_v$prob)) {
          fn_nm <- as.character(args_v$prob[[1L]])
          if (fn_nm %in% c("ilogit", "expit")) {
            dist_name <- "dbin_logit"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          } else if (fn_nm %in% c("phi", "iprobit")) {
            dist_name <- "dbin_probit"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          } else if (identical(fn_nm, "icloglog")) {
            dist_name <- "dbin_cloglog"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          }
        } else if (identical(dist_name, "dpois") && is.call(args_v$lambda) &&
                   identical(args_v$lambda[[1L]], as.name("exp"))) {
          dist_name <- "dpois_log"
          args_v <- list(log_lambda = args_v$lambda[[2L]])
        }
        trunc_spec <- NULL
        if (isTRUE(d$truncated)) {
          rhs_list <- as.list(d$rhs)
          lo_raw <- rhs_list[["lower_"]]
          hi_raw <- rhs_list[["upper_"]]
          is_empty_sym <- function(z) is.null(z) || (is.symbol(z) && !nzchar(as.character(z)))
          trunc_spec <- list(
            lo = if (is_empty_sym(lo_raw)) -Inf else prep_q(lo_raw),
            hi = if (is_empty_sym(hi_raw)) Inf else prep_q(hi_raw)
          )
        }
        obs_mask_q_t <- NULL
        if (isTRUE(ir$vars[[d$target]]$data) && !identical(d$dist, "dinterval")) {
          obs_k <- as.logical(ir$row_obs[rows_k[active_k]])
          if (any(!obs_k)) {
            obs_mask_q_t <- torch::torch_tensor(rep(obs_k, times = Q_chunk), dtype = torch::torch_bool())$clone()
          }
        }
        q_steps[[length(q_steps) + 1L]] <- list(
          type = "stoch", target = d$target, dist = dist_name,
          lhs = prep_q(d$lhs, is_lhs = TRUE), args = args_v,
          trunc = trunc_spec, trunc_add = 0, n_active = n_q_rows,
          u_idx_q_t = tl(u_q), obs_mask_q_t = obs_mask_q_t
        )
      }
    }

    list(
      Q_chunk = Q_chunk,
      lat_dims_q = if (d_u == 1L) Q_chunk * n_unit else c(Q_chunk * n_unit, d_u),
      q_static_parent = list2env(q_overrides, parent = static_parent),
      steps = q_steps
    )
  }

  n_rows_max <- if (length(block_k) > 0L) max(vapply(block_k, \(k) ir$decls[[k]]$n_rows, integer(1))) else 1L
  q_chunk_sz <- max(1L, min(Q, as.integer(floor(4e6 / max(1L, n_rows_max)))))
  q_chunks <- split(seq_len(Q), ceiling(seq_len(Q) / q_chunk_sz))
  q_batch_map <- list()
  can_q_batch <- TRUE
  for (qc_len in unique(lengths(q_chunks))) {
    qb_c <- if (qc_len > 1L) build_quad_q_batch(qc_len) else NULL
    if (is.null(qb_c)) {
      can_q_batch <- FALSE
      break
    }
    q_batch_map[[as.character(qc_len)]] <- qb_c
  }
  if (!can_q_batch) q_batch_map <- NULL

  eval_unit_at_u <- function(u_t, class_env, dists) {
    child_env <- new.env(parent = class_env)
    if (!is.null(nc_prior)) {
      nc <- eval_nc_prior(class_env)
      z_vec <- u_t$reshape(c(-1L))
      child_env[[sr_v]] <- jtp_arr(nc$mu + nc$sd * z_vec, sr_dims)
      lp_u <- torch::torch_where(nc$sd > ts(0), -ts(0.5) * z_vec * z_vec - ts(half_log2pi_nc), ts(-Inf))
    } else {
      if (length(sr_vars) == 1L && d_u == 1L && sr_specs[[1L]]$full) {
        child_env[[sr_v]] <- jtp_arr(u_t$reshape(c(-1L)), sr_dims)
      } else if (length(sr_vars) == 1L && d_u > 1L && sr_specs[[1L]]$full && sr_unit_first) {
        # u_t 是 (n_unit, d_u)；jtp_arr 以 column-major 存放 (n_unit, d_u)，故先轉置再攤平
        child_env[[sr_v]] <- jtp_arr(u_t$t()$contiguous()$reshape(c(-1L)), sr_dims)
      } else {
        u_flat_unit <- if (d_u == 1L) u_t$reshape(c(-1L)) else u_t$reshape(c(-1L))
        u_split <- split_sr_u(u_flat_unit)
        for (v in sr_vars) child_env[[v]] <- jtp_arr(u_split[[v]], sr_specs[[v]]$dims)
      }
      lp_u <- torch::torch_zeros(n_unit, dtype = dt64())
    }
    for (sp in block_steps_eval) {
      lp_rows <- torch_prog_eval_step(sp, child_env, dists, ir)
      if (!is.null(lp_rows)) {
        lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_rows)
      }
    }
    lp_u
  }

  # 批次阻尼牛頓找每單位眾數與局部尺度（支援 1D 與多維 2 <= d_u <= 6，含凍結模式供中層 Laplace 求導）
  mode_cache <- new.env(parent = emptyenv())
  u_init_shape <- if (d_u == 1L) c(n_unit) else c(n_unit, d_u)
  mode_cache$u <- torch::torch_zeros(u_init_shape, dtype = dt64())
  mode_cache$frozen <- NULL
  mode_cache$frozen_cls <- if (!is.null(mz)) vector("list", n_class) else NULL
  eye_du_t <- if (d_u > 1L) torch::torch_eye(d_u, dtype = dt64())$unsqueeze(1L) else NULL

  det_env_clone <- function(class_env) {
    ce <- new.env(parent = parent.env(class_env))
    for (nm in ls(class_env, all.names = TRUE)) {
      obj_v <- class_env[[nm]]
      if (inherits(obj_v, "jtp_arr")) {
        ce[[nm]] <- jtp_arr(obj_v$t$detach(), obj_v$dims, t_long = obj_v$t_long)
      } else if (is_t(obj_v)) {
        ce[[nm]] <- obj_v$detach()
      } else {
        ce[[nm]] <- obj_v
      }
    }
    ce
  }

  find_mode_nd <- function(class_env, dists, cls_idx = NULL) {
    if (is.null(cls_idx) && !is.null(mode_cache$frozen)) {
      return(mode_cache$frozen)
    }
    if (!is.null(cls_idx) && !is.null(mode_cache$frozen_cls[[cls_idx]])) {
      return(mode_cache$frozen_cls[[cls_idx]])
    }
    c_env_det <- det_env_clone(class_env)
    res_md <- torch::with_enable_grad({
      u_zero <- torch::torch_zeros(u_init_shape, dtype = dt64())
      u_cur <- if (is.null(mz)) {
        uc <- mode_cache$u$detach()
        lp_uc <- tryCatch(torch::with_no_grad(eval_unit_at_u(uc, c_env_det, dists)), error = function(e) NULL)
        lp_z <- torch::with_no_grad(eval_unit_at_u(u_zero, c_env_det, dists))
        if (!is.null(lp_uc) && isTRUE(as.logical(torch::torch_isfinite(lp_uc)$all()$item()))) {
          use_z <- lp_z > lp_uc
          if (d_u > 1L) use_z <- use_z$unsqueeze(2L)
          torch::torch_where(use_z, u_zero, uc)
        } else {
          u_zero
        }
      } else {
        u_zero
      }

      if (d_u == 1L) {
        for (it in seq_len(16L)) {
          u_req <- u_cur$detach()$requires_grad_(TRUE)
          lp_vec <- eval_unit_at_u(u_req, c_env_det, dists)
          lp_sum <- torch::torch_sum(lp_vec)
          g <- torch::autograd_grad(lp_sum, u_req, create_graph = TRUE)[[1L]]
          h <- torch::autograd_grad(torch::torch_sum(g), u_req)[[1L]]
          h_neg <- torch::torch_clamp(h$detach(), max = -1e-6)
          # 每步最多走 cap。cap 從 3 開始，第 5 次起每次加倍：眾數離 0 很遠時（常態隨機截距 SD 25，眾數約 −60）
          # 固定 3 的話 16 次最多走 48，找不到眾數（第六輪）。線搜尋保證每步不讓 log 密度變小
          # 只有曲率真的為負的單位才加倍；曲率被截斷（h >= -1e-6）的單位維持 3（第八輪，review_r6 第 2 項）
          cap <- torch::torch_where(h$detach() < ts(-1e-6), ts(3 * 2^max(0, it - 4L)), ts(3))
          step <- torch::torch_maximum(torch::torch_minimum(g$detach() / (-h_neg), cap), -cap)
          lp_old <- lp_vec$detach()
          u_next <- u_req$detach()
          alpha <- 1.0
          for (ls in seq_len(6L)) {
            u_try <- u_req$detach() + step * ts(alpha)
            lp_try <- torch::with_no_grad(eval_unit_at_u(u_try, c_env_det, dists))
            imp <- torch::torch_isfinite(lp_try) & (lp_try >= lp_old - ts(1e-8))
            u_next <- torch::torch_where(imp, u_try, u_next)
            lp_old <- torch::torch_where(imp, lp_try, lp_old)
            if (isTRUE(as.logical(imp$all()$item()))) break
            alpha <- alpha * 0.5
          }
          diff_u <- as.numeric(torch::torch_max(torch::torch_abs(u_next - u_cur))$item())
          u_cur <- u_next
          if (is.finite(diff_u) && diff_u < 1e-10) break
        }
        u_req <- u_cur$detach()$requires_grad_(TRUE)
        g_fin <- torch::autograd_grad(torch::torch_sum(eval_unit_at_u(u_req, c_env_det, dists)), u_req, create_graph = TRUE)[[1L]]
        h_fin <- torch::autograd_grad(torch::torch_sum(g_fin), u_req)[[1L]]$detach()
        sd_cur <- (-torch::torch_clamp(h_fin, max = -1e-8))^(-0.5)
        if (is.null(mz)) mode_cache$u <- u_cur$detach()
        list(u_hat = u_cur$detach(), sd_hat = sd_cur$detach(), L_H = NULL, log_scale = torch::torch_log(sd_cur$detach()))
      } else {
        L_cur <- eye_du_t$expand(c(n_unit, d_u, d_u))$contiguous()
        for (it in seq_len(12L)) {
          u_req <- u_cur$detach()$requires_grad_(TRUE)
          lp_vec <- eval_unit_at_u(u_req, c_env_det, dists)
          lp_sum <- torch::torch_sum(lp_vec)
          g <- torch::autograd_grad(lp_sum, u_req, create_graph = TRUE)[[1L]]
          cols <- lapply(seq_len(d_u), \(j) {
            torch::autograd_grad(torch::torch_sum(g[, j]), u_req, retain_graph = (j < d_u))[[1L]]$detach()
          })
          H_neg <- -torch::torch_stack(cols, dim = 3L)
          H_neg <- (H_neg + H_neg$transpose(2L, 3L)) * ts(0.5)
          L_try <- NULL
          neg_curv <- NULL
          for (lam in c(0, 1e-5, 1e-3, 1e-1, 1, 10)) {
            H_d <- if (lam == 0) H_neg else H_neg + eye_du_t * ts(lam)
            ch <- torch::linalg_cholesky_ex(H_d)
            if (lam == 0) neg_curv <- (ch$info == 0L)$unsqueeze(2L)
            if (max(as.integer(ch$info$to(device = "cpu"))) == 0L) {
              L_try <- ch$L
              break
            }
          }
          if (is.null(L_try)) L_try <- eye_du_t$expand(c(n_unit, d_u, d_u))$contiguous()
          L_cur <- L_try
          g_det <- g$detach()
          step <- torch::torch_cholesky_solve(g_det$unsqueeze(3L), L_cur)$squeeze(3L)
          step_norm <- torch::torch_sqrt(torch::torch_sum(step * step, dim = 2L, keepdim = TRUE))
          # 只有 Hessian 不加阻尼就正定（曲率為負）的單位才加倍步長上限，其餘維持 3（第八輪）
          cap_md <- torch::torch_where(neg_curv, ts(3 * 2^max(0, it - 4L)), ts(3))
          scale_st <- torch::torch_clamp(cap_md / torch::torch_clamp(step_norm, min = 1e-12), max = 1.0)
          step <- step * scale_st
          lp_old <- lp_vec$detach()
          u_next <- u_req$detach()
          alpha <- 1.0
          for (ls in seq_len(6L)) {
            u_try <- u_req$detach() + step * ts(alpha)
            lp_try <- torch::with_no_grad(eval_unit_at_u(u_try, c_env_det, dists))
            imp <- (torch::torch_isfinite(lp_try) & (lp_try >= lp_old - ts(1e-8)))$unsqueeze(2L)
            u_next <- torch::torch_where(imp, u_try, u_next)
            lp_old <- torch::torch_where(imp$squeeze(2L), lp_try, lp_old)
            if (isTRUE(as.logical(imp$all()$item()))) break
            alpha <- alpha * 0.5
          }
          diff_u <- as.numeric(torch::torch_max(torch::torch_abs(u_next - u_cur))$item())
          u_cur <- u_next
          if (is.finite(diff_u) && diff_u < 1e-7) break
        }
        # 再於收斂點取一次精確局部曲率 L_cur
        u_req <- u_cur$detach()$requires_grad_(TRUE)
        g_fin <- torch::autograd_grad(torch::torch_sum(eval_unit_at_u(u_req, c_env_det, dists)), u_req, create_graph = TRUE)[[1L]]
        cols_f <- lapply(seq_len(d_u), \(j) {
          torch::autograd_grad(torch::torch_sum(g_fin[, j]), u_req, retain_graph = (j < d_u))[[1L]]$detach()
        })
        H_fin <- -(torch::torch_stack(cols_f, dim = 3L))
        H_fin <- (H_fin + H_fin$transpose(2L, 3L)) * ts(0.5)
        for (lam in c(1e-8, 1e-5, 1e-3, 1e-1, 1)) {
          ch <- torch::linalg_cholesky_ex(H_fin + eye_du_t * ts(lam))
          if (max(as.integer(ch$info$to(device = "cpu"))) == 0L) {
            L_cur <- ch$L
            break
          }
        }
        if (is.null(mz)) mode_cache$u <- u_cur$detach()
        log_sc <- -torch::torch_sum(torch::torch_log(torch::torch_diagonal(L_cur, dim1 = 2L, dim2 = 3L)), dim = 2L)
        list(u_hat = u_cur$detach(), sd_hat = NULL, L_H = L_cur$detach(), log_scale = log_sc$detach())
      }
    })
    if (is.null(cls_idx)) {
      mode_cache$frozen <- res_md
      mode_cache$frozen_ver <- (mode_cache$frozen_ver %||% 0L) + 1L
    } else {
      mode_cache$frozen_cls[[cls_idx]] <- res_md
    }
    res_md
  }

  # u_all shape: (Q, n_unit, d_u) -> 回傳 (n_unit, Q)（選擇性記錄 rec 供 Louis Hessian）
  eval_q_chunks <- function(u_all, class_env, rec = NULL, eval_dists = dists, nc = NULL) {
    z_all_nc <- if (!is.null(nc_prior)) u_all else NULL
    if (!is.null(nc_prior)) {
      if (is.null(nc)) nc <- eval_nc_prior(class_env)
      u_all <- nc$mu$unsqueeze(1L)$unsqueeze(3L) + nc$sd$unsqueeze(1L)$unsqueeze(3L) * z_all_nc
    }
    part_list <- vector("list", length(q_chunks))
    for (ci in seq_along(q_chunks)) {
      q_idx <- q_chunks[[ci]]
      Qc <- length(q_idx)
      qb <- q_batch_map[[as.character(Qc)]]
      q_off <- (q_idx[1L] - 1L) * n_unit
      u_sub <- u_all[q_idx, , , drop = FALSE]$reshape(c(Qc * n_unit, d_u))
      u_flat <- if (d_u == 1L) u_sub$reshape(c(-1L)) else u_sub$t()$contiguous()$reshape(c(-1L))
      q_env <- new.env(parent = qb$q_static_parent)
      for (nm in ls(class_env, all.names = TRUE)) q_env[[nm]] <- class_env[[nm]]
      if (isTRUE(multi_sr_1d)) {
        for (sj in seq_along(sr_vars)) {
          q_env[[sr_vars[sj]]] <- jtp_arr(u_sub[, sj]$contiguous()$reshape(c(-1L)), Qc * n_unit)
        }
      } else {
        q_env[[sr_v]] <- jtp_arr(u_flat, qb$lat_dims_q)
      }
      lp_all <- torch::torch_zeros(Qc * n_unit, dtype = dt64())
      for (sp in qb$steps) {
        if (!is.null(rec)) {
          rec$cur_step <- rec$cur_step + 1L
          rec$cur_sp <- sp
          rec$step_qu[[rec$cur_step]] <- sp$u_idx_q_t + tl(q_off)
        }
        lp_rows <- torch_prog_eval_step(sp, q_env, eval_dists, ir)
        if (!is.null(lp_rows)) {
          if (!is.null(sp$obs_mask_q_t)) {
            lp_rows <- torch::torch_where(sp$obs_mask_q_t, lp_rows, ts(0))
          }
          if (!is.null(rec)) rec$step_lp[[rec$cur_step]] <- lp_rows
          lp_all <- lp_all$index_add(1L, sp$u_idx_q_t, lp_rows)
        }
      }
      lp_mat_ci <- lp_all$view(c(Qc, n_unit))$t()
      if (!is.null(nc_prior)) {
        z_ci <- z_all_nc[q_idx, , 1L]$t()
        lp_z_ci <- -ts(0.5) * z_ci * z_ci - ts(half_log2pi_nc)
        lp_mat_ci <- torch::torch_where(nc$sd$unsqueeze(2L) > ts(0), lp_mat_ci + lp_z_ci, ts(-Inf))
      }
      part_list[[ci]] <- lp_mat_ci
    }
    if (length(part_list) == 1L) part_list[[1L]] else torch::torch_cat(part_list, dim = 2L)
  }

  integrate_class <- function(class_env, dists, cls_idx = NULL, rec = NULL, eval_dists = dists) {
    use_adapt <- isTRUE(adaptive)
    nc <- if (!is.null(nc_prior)) eval_nc_prior(class_env) else NULL
    if (use_adapt) {
      md <- find_mode_nd(class_env, dists, cls_idx = cls_idx)
      u_hat <- md$u_hat
      if (d_u == 1L) {
        sd_hat <- md$sd_hat
        # u_all: (Q, n_unit, 1)
        u_all <- (u_hat$unsqueeze(1L) + sd_hat$unsqueeze(1L) * Z_t[, 1L]$unsqueeze(2L))$unsqueeze(3L)
      } else {
        # L_H^T * delta = Z^T => delta: (n_unit, d_u, Q) -> permute to (Q, n_unit, d_u)
        zt_rhs <- Z_t$t()$unsqueeze(1L)$expand(c(n_unit, d_u, Q))
        delta <- torch::linalg_solve_triangular(md$L_H$transpose(2L, 3L), zt_rhs, upper = TRUE)
        u_all <- u_hat$unsqueeze(1L) + delta$permute(c(3L, 1L, 2L))$contiguous()
        sd_hat <- NULL
      }
      lj_mat <- if (!is.null(q_batch_map)) {
        eval_q_chunks(u_all, class_env, rec = rec, eval_dists = eval_dists, nc = nc)
      } else {
        lj_cols <- lapply(seq_len(Q), \(q) {
          u_q <- if (d_u == 1L) u_all[q, , 1L] else u_all[q, , ]
          eval_unit_at_u(u_q, class_env, dists)
        })
        torch::torch_stack(lj_cols, dim = 2L)
      }
      log_w_mat <- log_w_t$unsqueeze(1L) + md$log_scale$unsqueeze(2L)
      L_H <- md$L_H
    } else {
      u_all <- Z_t$unsqueeze(2L)$expand(c(Q, n_unit, d_u))$contiguous()
      lj_mat <- if (!is.null(q_batch_map)) {
        eval_q_chunks(u_all, class_env, rec = rec, eval_dists = eval_dists, nc = nc)
      } else {
        lj_cols <- lapply(seq_len(Q), \(q) {
          u_q <- if (d_u == 1L) u_all[q, , 1L] else u_all[q, , ]
          eval_unit_at_u(u_q, class_env, dists)
        })
        torch::torch_stack(lj_cols, dim = 2L)
      }
      log_w_mat <- log_w_t$unsqueeze(1L)
      u_hat <- NULL
      sd_hat <- NULL
      L_H <- NULL
    }
    log_post_q <- lj_mat + log_w_mat
    ll_unit <- torch::torch_logsumexp(log_post_q, dim = 2L)
    u_all_out <- if (!is.null(nc_prior)) {
      nc$mu$unsqueeze(1L)$unsqueeze(3L) + nc$sd$unsqueeze(1L)$unsqueeze(3L) * u_all
    } else {
      u_all
    }
    list(ll_unit = ll_unit, log_post_q = log_post_q, u_hat = u_hat, sd_hat = sd_hat, L_H = L_H, u_all = u_all_out)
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
      res_q <- integrate_class(c_env, dists, cls_idx = c)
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
        # rq$u_all: (Q, n_unit, d_u) -> permute to (n_unit, Q, d_u)
        u_nqd <- rq$u_all$permute(c(2L, 1L, 3L))
        w_nq1 <- w_post$unsqueeze(3L)
        eap_t <- torch::torch_sum(w_nq1 * u_nqd, dim = 2L)
        var_t <- torch::torch_sum(w_nq1 * (u_nqd - eap_t$unsqueeze(2L))^2, dim = 2L)
        if (d_u == 1L) {
          list(
            eap = as.numeric(eap_t$squeeze(2L)$to(device = "cpu")),
            post_sd = as.numeric(torch::torch_sqrt(var_t$squeeze(2L))$to(device = "cpu"))
          )
        } else {
          list(
            eap = as.matrix(eap_t$to(device = "cpu")),
            post_sd = as.matrix(torch::torch_sqrt(var_t)$to(device = "cpu"))
          )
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
  # 不屬於任何求積單位、卻進目標函數的觀測列數。> 0 時逐單位對數概似加起來少了這些列，jaba_log_lik() 要拒絕
  obj$env$n_outer_obs <- sum(ir$row_obs & ir$layer$row_in_obj & !in_sr)
  # 每個單位的觀測列數（jaba_log_lik() 拿掉沒有觀測的單位）
  obs_r <- ir$row_obs & ir$layer$row_in_obj & in_sr
  obj$env$unit_n_obs <- tabulate(row_unit[obs_r], nbins = ul$n_unit)
  # 實際用的求積規則（jaba_fit 的 q 對 2q 檢查用）
  obj$env$quad_info <- list(rule = quad_rule, points = if (identical(quad_rule, "product")) points else NA_integer_,
    Q = Q, d_u = d_u, n_unit = n_unit, adaptive = isTRUE(adaptive))
  if (isTRUE(adaptive)) {
    obj$refresh_centers <- function(p_num = obj$par, u_list = NULL) {
      old_u <- if (!is.null(mode_cache$frozen)) mode_cache$frozen$u_hat else NULL
      old_cls <- mode_cache$frozen_cls
      mode_cache$frozen <- NULL
      if (!is.null(mz)) mode_cache$frozen_cls <- vector("list", n_class)
      p_det <- if (is_t(p_num)) p_num$detach() else tt(unname(as.numeric(p_num)))
      u_det <- if (!is.null(u_list)) {
        lapply(u_list, \(t) if (is_t(t)) t$detach() else tt(as.numeric(t)))
      } else {
        NULL
      }
      torch::with_no_grad(eval_core(p_det, u_list = u_det))
      if (!is.null(old_u) && !is.null(mode_cache$frozen)) {
        return(as.numeric(torch::torch_max(torch::torch_abs(mode_cache$frozen$u_hat - old_u))$item()))
      }
      if (!is.null(mz) && !is.null(old_cls) && !is.null(old_cls[[1L]])) {
        diffs <- vapply(seq_len(n_class), \(cc) {
          as.numeric(torch::torch_max(torch::torch_abs(mode_cache$frozen_cls[[cc]]$u_hat - old_cls[[cc]]$u_hat))$item())
        }, numeric(1))
        return(max(diffs))
      }
      Inf
    }
  }
  if (allow_random) {
    obj$quad_state <- list(
      mode_cache = mode_cache,
      Z_t = Z_t,
      log_w_t = log_w_t,
      Q = Q,
      n_unit = n_unit,
      d_u = d_u,
      adaptive = isTRUE(adaptive),
      sr_v = sr_v,
      sr_vars = sr_vars,
      sr_specs = sr_specs,
      sr_unit_first = sr_unit_first,
      outer_k = outer_k,
      block_k = block_k,
      outer_steps = outer_steps,
      block_steps = block_steps,
      row_unit = row_unit,
      in_sr = in_sr,
      nc_prior_active = !is.null(nc_prior),
      eval_nc_prior = if (!is.null(nc_prior)) eval_nc_prior else NULL
    )
    # 給定外層參數與 Laplace 變數的值，逐求積單位的對數概似（torch_laplace_quad 的 jaba_log_lik() 用）
    # fresh = TRUE：這次評估重新找每單位的眾數當求積中心，用完放回原本凍結的中心（不改動擬合的狀態）
    obj$eval_unit_fn <- function(p_t, u_list, fresh = FALSE) {
      if (!isTRUE(fresh)) return(eval_core(p_t, u_list = u_list)$ll_unit)
      old_frozen <- mode_cache$frozen
      old_u <- mode_cache$u
      old_cls <- mode_cache$frozen_cls
      on.exit({
        mode_cache$frozen <- old_frozen
        mode_cache$u <- old_u
        mode_cache$frozen_cls <- old_cls
      }, add = TRUE)
      mode_cache$frozen <- NULL
      if (!is.null(mz)) mode_cache$frozen_cls <- vector("list", n_class)
      eval_core(p_t, u_list = u_list)$ll_unit
    }
    # 路徑 1（integrate × laplace）：內層 Newton 每一步都要重跑 θ 的求積。中心凍結後（mode_cache$frozen）
    # 這個函數的計算圖固定，用 TorchScript 追蹤（torch::jit_trace）跑在 libtorch 上，省掉 R 逐運算子的直譯
    # 成本（TE85：單次求值約快 14 倍，值、一二階導數一致）。中心更新（frozen_ver 改變）或 u 的形狀改變就重新追蹤；
    # 追蹤失敗或追蹤當下的值和直譯不一致就退回直譯。
    # 預設關閉（TE89）：TorchScript 在 PyTorch 2.9 起已標為 deprecated，且 R torch 的追蹤和 gc 有衝突（見 jtp_trace）。
    # options(jaba.torch.jit = TRUE) 打開，當實驗性選項
    eval_joint_eager <- function(p_t, u_list = NULL) eval_core(p_t, u_list = u_list)$nll
    jit_cache <- new.env(parent = emptyenv())
    obj$eval_joint_fn <- function(p_t, u_list = NULL) {
      if (!isTRUE(getOption("jaba.torch.jit", FALSE)) || !is.null(mz) || is.null(mode_cache$frozen) ||
          !is_t(p_t) || !all(vapply(u_list, is_t, logical(1)))) {
        return(eval_joint_eager(p_t, u_list))
      }
      nms <- names(u_list)
      key <- paste(c(mode_cache$frozen_ver %||% 0L, nms,
        vapply(u_list, \(t) paste(t$shape, collapse = "x"), character(1))), collapse = ";")
      if (!identical(jit_cache$key, key)) {
        jit_cache$key <- key
        f_tr <- function(p, ...) {
          ul <- list(...)
          names(ul) <- nms
          eval_joint_eager(p, if (length(ul) > 0L) ul else NULL)
        }
        args <- c(list(p_t$detach()), unname(lapply(u_list, \(t) t$detach())))
        v_e <- as.numeric(torch::with_no_grad(do.call(f_tr, args))$item())
        tr <- jtp_trace(f_tr, args, check = function(tr) {
          v_t <- as.numeric(torch::with_no_grad(do.call(tr, args))$item())
          is.finite(v_t) && abs(v_e - v_t) <= 1e-10 * max(1, abs(v_e))
        })
        jit_cache$fn <- tr
      }
      if (is.null(jit_cache$fn)) return(eval_joint_eager(p_t, u_list))
      do.call(jit_cache$fn, c(list(p_t), unname(u_list)))
    }
    if (is.null(mz) && !is.null(q_batch_map) && is.null(nc_prior)) {
      louis_cache <- new.env(parent = emptyenv())
      # 拆成兩段（TE88）：前向段（求值、錄製取值與閉式局部導數，不用 autograd，可追蹤）與組裝段（plan、B、C、H_prior，
      # 會用 autograd）。fw = 前向段結果時跳過前向；forward_only = TRUE 只回傳前向段
      # 外層對數密度（隨機效果的先驗與超參數先驗）與求值環境。追蹤時這段另外直譯重算（TE88）：H_prior 要對 outer_ll
      # 做兩次反傳，若 outer_ll 是追蹤模組的輸出，反傳會跑整個模組的反向圖（含求積分那一大段）
      # 只重算 H_prior 需要的外層步驟：牽涉隨機效果的隨機步驟，加上它們（遞移）用到的確定性步驟；其餘步驟對 u 的二階導數是 0
      louis_u_steps <- function(u_names) {
        st_vars <- function(sp) unique(c(sp$target, all.vars(sp$lhs), unlist(lapply(sp$args, all.vars)), all.vars(sp$rhs)))
        vs <- lapply(outer_steps, st_vars)
        typ <- vapply(outer_steps, \(sp) sp$type %||% "", character(1))
        sel <- (typ == "stoch" & vapply(vs, \(v) any(u_names %in% v), logical(1))) | !(typ %in% c("stoch", "determ"))
        need <- unique(unlist(vs[sel]))
        for (i in rev(seq_along(outer_steps))) {
          if (!sel[i] && typ[i] == "determ" && outer_steps[[i]]$target %in% need) {
            sel[i] <- TRUE
            need <- unique(c(need, vs[[i]]))
          }
        }
        outer_steps[sel]
      }
      louis_outer <- function(p_t, u_list, steps = outer_steps) {
        up <- prog$unpack(p_t)
        base_env <- new.env(parent = static_parent)
        for (v in names(up$ph)) {
          dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
          base_env[[v]] <- jtp_arr(up$ph[[v]], dims)
        }
        for (v in names(u_list)) {
          dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
          base_env[[v]] <- jtp_arr(u_list[[v]], dims)
        }
        outer_ll <- tt(0)
        for (sp in steps) {
          lp <- torch_prog_eval_step(sp, base_env, dists, ir)
          if (!is.null(lp)) {
            outer_ll <- outer_ll + torch::torch_sum(lp)
            if (sp$trunc_add != 0) outer_ll <- outer_ll + sp$trunc_add
          }
        }
        list(up = up, env = base_env, outer_ll = outer_ll)
      }
      louis_core <- function(p_t, u_list, u_t, rnd_specs, K, ul_info = NULL, create_graph = FALSE, fw = NULL, forward_only = FALSE) {
        # 建立每個 random 變數的 flat -> global k (1..K) 查詢表（只建一次）
        if (is.null(louis_cache$kmap)) {
          km <- list()
          for (v in names(rnd_specs)) {
            sp_v <- rnd_specs[[v]]
            arr_k <- integer(sp_v$n_tot)
            arr_k[sp_v$idx_v] <- as.integer(sp_v$sl_pos_t$to(device = "cpu"))
            km[[v]] <- tl(arr_k)
          }
          louis_cache$kmap <- km
        }
        kmap <- louis_cache$kmap

        if (is.null(fw)) {
        ob <- louis_outer(p_t, u_list)
        up <- ob$up
        base_env <- ob$env
        outer_ll <- ob$outer_ll

        # 為單位求積步驟掛上錄製器與閉式局部導數攔截器（dtppcm / dbern_logit 零 autograd_grad）
        rec <- new.env(parent = emptyenv())
        rec$n <- 0L
        rec$entries <- list()
        rec$cur_step <- 0L
        rec$cur_sp <- NULL
        rec$step_qu <- list()
        rec$step_lp <- list()
        rec$step_analytic <- list()
        rec$bare <- FALSE
        for (v in names(u_list)) {
          dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
          base_env[[v]] <- jtp_arr(u_list[[v]], dims, rec = rec, vname = v)
        }

        louis_dists <- dists
        # 閉式局部導數：dtppcm(..., disc = exp(la[i, ]))
        louis_dists$dtppcm <- function(x, eta, cut, disc) {
          sp <- rec$cur_sp
          sid <- rec$cur_step
          n_before <- rec$n
          et <- if (is_t(eta)) eta else tt(eta)
          b_t <- if (is_t(cut)) cut else tt(cut)
          a_t <- if (is_t(disc)) disc else tt(disc)
          n_after <- rec$n
          is_exp_disc <- !is.null(sp) && is.call(sp$args$disc) && identical(sp$args$disc[[1L]], as.name("exp"))
          # 引數在呼叫前就已求值，n_after − n_before 是 0：直接數這一步的取值，並要求順序是 cut、disc 的隨機效果
          # 且 eta 不含隨機效果（TE90，與 dbern_logit 的 TE88 同一個錯）
          step_vn <- if (n_after > n_before) NULL else
            unlist(lapply(rec$entries, \(e) if (identical(e$step, sid)) e$vname))
          rnd_nm <- names(u_list)
          ok_ent <- if (is.null(step_vn)) (n_after - n_before) == 2L else
            length(step_vn) == 2L && !is.null(sp) &&
              identical(step_vn[1L], intersect(all.vars(sp$args$cut), rnd_nm)[1L]) &&
              identical(step_vn[2L], intersect(all.vars(sp$args$disc), rnd_nm)[1L]) &&
              !any(rnd_nm %in% all.vars(sp$args$eta))
          if (is_exp_disc && ok_ent && b_t$ndim == 2L && a_t$ndim == 2L &&
              identical(as.integer(b_t$shape), as.integer(a_t$shape))) {
            n_r <- b_t$shape[1L]
            H <- b_t$shape[2L]
            xi <- if (is_t(x)) x$to(dtype = torch::torch_long()) else tl(as.integer(x))
            ckey <- paste0("tp_", sid)
            if (is.null(louis_cache[[ckey]])) {
              max_mat <- outer(seq_len(H), seq_len(H), pmax)
              louis_cache[[ckey]] <- list(
                Y = (xi$unsqueeze(2L) > tl(seq_len(H))$unsqueeze(1L))$to(dtype = dt64()),
                max_idx = tl(as.integer(t(max_mat))),
                eye_H = torch::torch_eye(H, dtype = dt64())$unsqueeze(1L),
                z0 = torch::torch_zeros(c(n_r, 1L), dtype = dt64())
              )
            }
            cc <- louis_cache[[ckey]]
            u_mat <- a_t * (et$unsqueeze(2L) - b_t)
            z_pos <- torch::torch_cumsum(u_mat, dim = 2L)
            z_all <- torch::torch_cat(list(cc$z0, z_pos), dim = 2L)
            lse <- torch::torch_logsumexp(z_all, dim = 2L)
            lp <- torch::torch_sum(cc$Y * u_mat, dim = 2L) - lse
            P_tail <- torch::nnf_softmax(z_all, dim = 2L)[, 2L:(H + 1L)]
            T_mat <- torch::torch_flip(torch::torch_cumsum(torch::torch_flip(P_tail, dims = 2L), dim = 2L), dims = 2L)
            g_u <- cc$Y - T_mat
            T_max <- T_mat$index_select(2L, cc$max_idx)$view(c(n_r, H, H))
            H_u <- -(T_max - T_mat$unsqueeze(3L) * T_mat$unsqueeze(2L))
            g_b <- -a_t * g_u
            g_la <- u_mat * g_u
            S_bb <- (a_t$unsqueeze(3L) * a_t$unsqueeze(2L)) * H_u
            S_lala <- (u_mat$unsqueeze(3L) * u_mat$unsqueeze(2L)) * H_u + cc$eye_H * g_la$unsqueeze(3L)
            S_bla <- -(a_t$unsqueeze(3L) * u_mat$unsqueeze(2L)) * H_u + cc$eye_H * g_b$unsqueeze(3L)
            S_lab <- S_bla$transpose(2L, 3L)
            if (isTRUE(getOption("jaba.torch.jit_debug"))) message("louis: dtppcm closed form, step ", sid)
            rec$step_analytic[[as.character(sid)]] <- list(
              g_list = list(g_b, g_la),
              S_blocks = list(list(S_bb, S_bla), list(S_lab, S_lala))
            )
            return(lp)
          }
          dists$dtppcm(x, et, b_t, a_t)
        }
        # 閉式局部導數：dbern_logit(x, eta = theta[p] +/- b[i])
        louis_dists$dbern_logit <- function(x, size = 1, eta) {
          sp <- rec$cur_sp
          sid <- rec$cur_step
          n_before <- rec$n
          et <- if (is_t(eta)) eta else tt(eta)
          n_after <- rec$n
          # 這一步錄到的取值數：引數在呼叫前就已求值（n_after − n_before 是 0），所以直接數 entries（TE88）。
          # 閉式公式要求唯一的隨機效果單獨出現在最後被減去的一項（eta = 其餘 − u[idx]），其餘部分不含隨機效果
          n_step <- if (n_after > n_before) n_after - n_before else sum(vapply(rec$entries, \(e) identical(e$step, sid), logical(1)))
          e_eta <- if (!is.null(sp)) sp$args$eta else NULL
          rnd_nm <- names(u_list)
          ok_shape <- is.call(e_eta) && length(e_eta) == 3L && identical(as.character(e_eta[[1L]]), "-") &&
            is.call(e_eta[[3L]]) && identical(e_eta[[3L]][[1L]], as.name("[")) &&
            as.character(e_eta[[3L]][[2L]]) %in% rnd_nm && !any(rnd_nm %in% all.vars(e_eta[[2L]]))
          if (n_step == 1L && ok_shape && !(sr_v %in% all.vars(e_eta[[3L]]))) {
            xv <- if (is_t(x)) x$to(dtype = dt64()) else tt(as.numeric(x))
            p_hat <- torch::torch_sigmoid(et)
            lp <- xv * et - torch::nnf_softplus(et)
            g_b <- (p_hat - xv)$unsqueeze(2L)
            S_bb <- (-p_hat * (ts(1) - p_hat))$view(c(et$numel(), 1L, 1L))
            rec$step_analytic[[as.character(sid)]] <- list(
              g_list = list(g_b),
              S_blocks = list(list(S_bb))
            )
            return(lp)
          }
          dists$dbern_logit(x, size = size, eta = et)
        }

        res_q <- integrate_class(base_env, dists, rec = rec, eval_dists = louis_dists)
        ll <- outer_ll + torch::torch_sum(res_q$ll_unit)
        if (!is.null(up$jac_t)) ll <- ll + up$jac_t
        f_val <- -ll
        fw <- list(outer_ll = outer_ll, log_post_q = res_q$log_post_q, f_val = f_val, rec = rec)
        if (forward_only) return(fw)
        }
        outer_ll <- fw$outer_ll
        res_q <- list(log_post_q = fw$log_post_q)
        f_val <- fw$f_val
        rec <- fw$rec

        if (isTRUE(rec$bare) || rec$n == 0L) return(NULL)
        entries <- rec$entries
        n_ent <- length(entries)

        # 第一次呼叫時驗證結構並快取靜態散射索引（d_idx_all，以及 b_idx_ana / b_idx_ad），後續零 CPU sync
        if (is.null(louis_cache$plan)) {
          step_ids <- vapply(entries, \(e) e$step, integer(1))
          used_steps <- unique(step_ids)
          k_pos_list <- vector("list", n_ent)
          n_rows_vec <- integer(n_ent)
          n_cols_vec <- integer(n_ent)
          for (ei in seq_len(n_ent)) {
            e <- entries[[ei]]
            shp <- e$val$shape
            qu_s <- rec$step_qu[[e$step]]
            if (is.null(qu_s) || is.null(rec$step_lp[[e$step]])) return(NULL)
            n_r <- qu_s$numel()
            if (!(length(shp) %in% c(1L, 2L)) || shp[1L] != n_r) return(NULL)
            m_c <- if (length(shp) == 1L) 1L else shp[2L]
            kp <- kmap[[e$vname]]$index_select(1L, e$flat$reshape(c(-1L)))
            if (isTRUE(as.logical((kp == 0L)$any()$item()))) return(NULL)
            k_pos_list[[ei]] <- kp$view(c(n_r, m_c))
            n_rows_vec[ei] <- n_r
            n_cols_vec[ei] <- m_c
          }
          step_slots <- list()
          step_ents <- list()
          max_slot <- 0L
          for (sid in used_steps) {
            e_in <- which(step_ids == sid)
            step_ents[[as.character(sid)]] <- e_in
            sl_list <- list()
            for (ei in e_in) {
              for (ci in seq_len(n_cols_vec[ei])) {
                sl_list[[length(sl_list) + 1L]] <- list(e = ei, c = ci)
              }
            }
            step_slots[[as.character(sid)]] <- sl_list
            if (length(sl_list) > max_slot) max_slot <- length(sl_list)
          }
          if (max_slot == 0L || max_slot >= K) return(NULL)

          # 預計算單次融合散射索引 d_idx_all
          d_idx_parts <- lapply(seq_len(n_ent), \(ei) {
            qu_e <- rec$step_qu[[step_ids[ei]]]$unsqueeze(2L)$expand(c(n_rows_vec[ei], n_cols_vec[ei]))
            ((qu_e - 1L) * K + k_pos_list[[ei]])$reshape(c(-1L))
          })
          d_idx_all <- torch::torch_cat(d_idx_parts, dim = 1L)

          # 預計算閉式路徑的單次融合索引 b_idx_ana
          b_idx_ana_parts <- list()
          for (sid in used_steps) {
            e_in <- step_ents[[as.character(sid)]]
            for (a in seq_along(e_in)) {
              k1 <- k_pos_list[[e_in[a]]]$unsqueeze(3L)
              for (b in seq_along(e_in)) {
                k2 <- k_pos_list[[e_in[b]]]$unsqueeze(2L)
                b_idx_ana_parts[[length(b_idx_ana_parts) + 1L]] <- ((k1 - 1L) * K + k2)$reshape(c(-1L))
              }
            }
          }
          b_idx_ana <- torch::torch_cat(b_idx_ana_parts, dim = 1L)

          # 預計算通用 AD 路徑的單次融合索引 b_idx_ad
          b_idx_ad_parts <- list()
          for (sl in seq_len(max_slot)) {
            for (sid in used_steps) {
              sl_list <- step_slots[[as.character(sid)]]
              if (sl <= length(sl_list)) {
                it <- sl_list[[sl]]
                k1 <- k_pos_list[[it$e]][, it$c]
                for (it2 in sl_list) {
                  k2 <- k_pos_list[[it2$e]][, it2$c]
                  b_idx_ad_parts[[length(b_idx_ad_parts) + 1L]] <- (k1 - 1L) * K + k2
                }
              }
            }
          }
          b_idx_ad <- torch::torch_cat(b_idx_ad_parts, dim = 1L)

          louis_cache$plan <- list(
            step_ids = step_ids, used_steps = used_steps,
            step_ents = step_ents, step_slots = step_slots, max_slot = max_slot,
            n_rows_vec = n_rows_vec, n_cols_vec = n_cols_vec,
            k_pos_list = k_pos_list, d_idx_all = d_idx_all,
            b_idx_ana = b_idx_ana, b_idx_ad = b_idx_ad
          )
        }
        pl <- louis_cache$plan
        pi_qn <- torch::nnf_softmax(res_q$log_post_q, dim = 2L)$t()$contiguous()
        pi_qn_flat <- pi_qn$reshape(c(-1L))

        all_analytic <- all(vapply(pl$used_steps, \(sid) !is.null(rec$step_analytic[[as.character(sid)]]), logical(1)))
        if (all_analytic) {
          # 零 autograd_grad 閉式快速路徑（dtppcm / dbern_logit）
          g_flat_parts <- list()
          b_val_parts <- list()
          for (sid in pl$used_steps) {
            ana <- rec$step_analytic[[as.character(sid)]]
            pi_row <- pi_qn_flat$index_select(1L, rec$step_qu[[sid]])
            pi_row3 <- pi_row$view(c(pi_row$numel(), 1L, 1L))
            for (g_e in ana$g_list) g_flat_parts[[length(g_flat_parts) + 1L]] <- g_e$reshape(c(-1L))
            for (a in seq_along(ana$S_blocks)) {
              for (b in seq_along(ana$S_blocks[[a]])) {
                b_val_parts[[length(b_val_parts) + 1L]] <- (ana$S_blocks[[a]][[b]] * pi_row3)$reshape(c(-1L))
              }
            }
          }
          g_cat <- if (length(g_flat_parts) == 1L) g_flat_parts[[1L]] else torch::torch_cat(g_flat_parts, dim = 1L)
          d_flat <- torch::torch_zeros(Q * n_unit * K, dtype = dt64())$index_add(1L, pl$d_idx_all, g_cat)
          b_cat <- if (length(b_val_parts) == 1L) b_val_parts[[1L]] else torch::torch_cat(b_val_parts, dim = 1L)
          B_mat <- torch::torch_zeros(K * K, dtype = dt64())$index_add(1L, pl$b_idx_ana, b_cat)$view(c(K, K))
        } else {
          # 通用 Louis AD 路徑（單次融合散射）
          val_list <- lapply(entries, \(e) e$val)
          lp_data_sum <- Reduce(`+`, lapply(pl$used_steps, \(sid) torch::torch_sum(rec$step_lp[[sid]])))
          g_vals <- torch::autograd_grad(lp_data_sum, val_list, create_graph = TRUE, retain_graph = TRUE)
          g_2d <- lapply(seq_len(n_ent), \(ei) g_vals[[ei]]$reshape(c(pl$n_rows_vec[ei], pl$n_cols_vec[ei])))
          g_cat <- torch::torch_cat(lapply(g_2d, \(t) t$reshape(c(-1L))), dim = 1L)
          d_flat <- torch::torch_zeros(Q * n_unit * K, dtype = dt64())$index_add(1L, pl$d_idx_all, g_cat)

          b_val_parts <- list()
          for (sl in seq_len(pl$max_slot)) {
            sl_terms <- list()
            sl_meta <- list()
            for (sid in pl$used_steps) {
              sl_list <- pl$step_slots[[as.character(sid)]]
              if (sl <= length(sl_list)) {
                it <- sl_list[[sl]]
                sl_terms[[length(sl_terms) + 1L]] <- torch::torch_sum(g_2d[[it$e]][, it$c])
                sl_meta[[length(sl_meta) + 1L]] <- list(sid = sid, e = it$e, c = it$c)
              }
            }
            tot_sl <- Reduce(`+`, sl_terms)
            h_sl <- torch::autograd_grad(tot_sl, val_list,
              create_graph = create_graph, retain_graph = TRUE, allow_unused = TRUE)
            for (mt in sl_meta) {
              sid <- mt$sid
              sl_list <- pl$step_slots[[as.character(sid)]]
              pi_row <- pi_qn_flat$index_select(1L, rec$step_qu[[sid]])
              for (it2 in sl_list) {
                h_e2 <- h_sl[[it2$e]]
                s_row <- if (is_undefined_tensor(h_e2)) {
                  torch::torch_zeros_like(pi_row)
                } else {
                  h_e2$reshape(c(pl$n_rows_vec[it2$e], pl$n_cols_vec[it2$e]))[, it2$c]
                }
                b_val_parts[[length(b_val_parts) + 1L]] <- pi_row * s_row
              }
            }
          }
          B_mat <- torch::torch_zeros(K * K, dtype = dt64())$index_add(1L, pl$b_idx_ad,
            torch::torch_cat(b_val_parts, dim = 1L))$view(c(K, K))
        }

        # Louis C 項：後驗加權的逐單位梯度共變異
        d_qnk <- d_flat$view(c(Q, n_unit, K))
        g_bar <- torch::torch_einsum("qn,qnk->nk", list(pi_qn, d_qnk))
        d_c <- d_qnk - g_bar$unsqueeze(1L)
        d_mat <- d_c$reshape(c(Q * n_unit, K))
        w_vec <- pi_qn$reshape(c(Q * n_unit, 1L))
        C_mat <- torch::torch_matmul((d_mat * w_vec)$t(), d_mat)

        # 先驗 Hessian H_prior（利用 ul_info 區塊著色，最多 d_b 次反傳；對角先驗僅 1 次）
        g_pr <- torch::autograd_grad(-outer_ll, u_t, create_graph = TRUE, retain_graph = TRUE, allow_unused = TRUE)[[1L]]
        if (is_undefined_tensor(g_pr)) {
          H_prior <- torch::torch_zeros(c(K, K), dtype = dt64())
        } else if (!is.null(ul_info) && ul_info$max_blk == 1L) {
          h_d <- torch::autograd_grad(torch::torch_sum(g_pr), u_t,
            create_graph = create_graph, retain_graph = TRUE)[[1L]]
          H_prior <- torch::torch_diag(h_d)
        } else if (!is.null(ul_info) && ul_info$max_blk <= 16L) {
          H_pr_flat <- torch::torch_zeros(K * K, dtype = dt64())
          for (cid in seq_len(ul_info$max_blk)) {
            c_info <- ul_info$colors[[cid]]
            h_c <- torch::autograd_grad(torch::torch_sum(g_pr$index_select(1L, c_info$idx_t)), u_t,
              create_graph = create_graph, retain_graph = TRUE)[[1L]]
            H_pr_flat <- H_pr_flat$index_add(1L, c_info$flat_idx_t, h_c$index_select(1L, c_info$row_idx_t))
          }
          H_prior <- H_pr_flat$view(c(K, K))
        } else {
          pr_cols <- lapply(seq_len(K), \(j) {
            torch::autograd_grad(g_pr[j], u_t,
              create_graph = create_graph, retain_graph = TRUE)[[1L]]
          })
          H_prior <- torch::torch_stack(pr_cols, dim = 2L)
        }

        H <- H_prior - B_mat - C_mat
        H <- tt(0.5) * (H + H$t())
        list(f = f_val, H = H)
      }
      # 前向段在中心凍結後追蹤（TE88）。第一次呼叫（建 plan、驗證結構）照常直譯；之後同一組中心與形狀只追蹤一次。
      # 追蹤函數把前向段的張量攤平輸出（f、outer_ll、log_post_q、錄製的取值、各步 lp、閉式局部導數），
      # 呼叫時依追蹤當下記下的結構還原 rec，再交給組裝段（autograd 在追蹤之外，對追蹤輸出的中間張量求導可行）。
      # 追蹤點與一個擾動點都比對直譯的 f 與 H，不一致就不用。options(jaba.torch.jit = FALSE) 關掉
      louis_flat <- function(fw) {
        rec <- fw$rec
        out <- list(fw$f_val, fw$outer_ll, fw$log_post_q)
        spec <- list(ent = integer(), lp = integer(), ana = list())
        for (ei in seq_along(rec$entries)) { out[[length(out) + 1L]] <- rec$entries[[ei]]$val; spec$ent <- c(spec$ent, ei) }
        for (sid in seq_along(rec$step_lp)) {
          if (!is.null(rec$step_lp[[sid]])) { out[[length(out) + 1L]] <- rec$step_lp[[sid]]; spec$lp <- c(spec$lp, sid) }
        }
        for (key in names(rec$step_analytic)) {
          ana <- rec$step_analytic[[key]]
          n_g <- length(ana$g_list)
          for (g_e in ana$g_list) out[[length(out) + 1L]] <- g_e
          shp <- lapply(ana$S_blocks, length)
          for (row in ana$S_blocks) for (blk in row) out[[length(out) + 1L]] <- blk
          spec$ana[[key]] <- list(n_g = n_g, shp = unlist(shp))
        }
        list(out = out, spec = spec)
      }
      louis_unflat <- function(tens, spec, rec_tpl) {
        rec <- new.env(parent = emptyenv())
        for (nm in ls(rec_tpl, all.names = TRUE)) rec[[nm]] <- rec_tpl[[nm]]
        i <- 4L
        ents <- rec_tpl$entries
        for (ei in spec$ent) { ents[[ei]]$val <- tens[[i]]; i <- i + 1L }
        rec$entries <- ents
        slp <- rec_tpl$step_lp
        for (sid in spec$lp) { slp[[sid]] <- tens[[i]]; i <- i + 1L }
        rec$step_lp <- slp
        sa <- list()
        for (key in names(spec$ana)) {
          sp_a <- spec$ana[[key]]
          g_list <- lapply(seq_len(sp_a$n_g), \(k) tens[[i + k - 1L]])
          i <- i + sp_a$n_g
          S_blocks <- lapply(sp_a$shp, \(nb) { r <- lapply(seq_len(nb), \(k) tens[[i + k - 1L]]); i <<- i + nb; r })
          sa[[key]] <- list(g_list = g_list, S_blocks = S_blocks)
        }
        rec$step_analytic <- sa
        list(f_val = tens[[1L]], outer_ll = tens[[2L]], log_post_q = tens[[3L]], rec = rec)
      }
      louis_jit <- new.env(parent = emptyenv())
      obj$eval_louis_fn <- function(p_t, u_list, u_t, rnd_specs, K, ul_info = NULL, create_graph = FALSE) {
        core <- function(fw = NULL) louis_core(p_t, u_list, u_t, rnd_specs, K, ul_info = ul_info, create_graph = create_graph, fw = fw)
        if (!isTRUE(getOption("jaba.torch.jit", FALSE)) || is.null(mode_cache$frozen) || is.null(louis_cache$plan) ||
            !is_t(p_t) || !is_t(u_t) || !all(vapply(u_list, is_t, logical(1)))) {
          return(core())
        }
        nms <- names(u_list)
        key <- paste(c(mode_cache$frozen_ver %||% 0L, nms, paste(u_t$shape, collapse = "x"),
          vapply(u_list, \(t) paste(t$shape, collapse = "x"), character(1))), collapse = ";")
        if (!identical(louis_jit$key, key)) {
          louis_jit$key <- key
          louis_jit$fn <- NULL
          louis_jit$u_steps <- louis_u_steps(nms)
          f_tr <- function(p, ut, ...) {
            ul <- list(...)
            names(ul) <- nms
            fw <- louis_core(p, ul, ut, rnd_specs, K, ul_info = ul_info, forward_only = TRUE)
            fl <- louis_flat(fw)
            louis_jit$spec <- fl$spec
            louis_jit$rec_tpl <- fw$rec
            fl$out
          }
          mk_args <- function(dp, du) {
            ut <- (u_t$detach() + du)$requires_grad_(TRUE)
            c(list(p_t$detach() + dp, ut), unname(lapply(u_list, \(t) (t$detach() + du)$requires_grad_(TRUE))))
          }
          via_tr <- function(tr, args) {
            tens <- do.call(tr, args)
            fw <- louis_unflat(tens, louis_jit$spec, louis_jit$rec_tpl)
            ul <- args[-(1:2)]
            names(ul) <- nms
            fw$outer_ll <- louis_outer(args[[1L]], ul, louis_jit$u_steps)$outer_ll
            louis_core(args[[1L]], ul, args[[2L]], rnd_specs, K, ul_info = ul_info, create_graph = create_graph, fw = fw)
          }
          via_eager <- function(args) {
            ul <- args[-(1:2)]
            names(ul) <- nms
            louis_core(args[[1L]], ul, args[[2L]], rnd_specs, K, ul_info = ul_info, create_graph = create_graph)
          }
          same <- function(a, b) {
            if (isTRUE(getOption("jaba.torch.jit_debug")) && !is.null(a) && !is.null(b)) {
              message(sprintf("jaba.torch jit (Louis): |df| %.3e |dH| %.3e |H| %.3e", abs(as.numeric(a$f$item()) - as.numeric(b$f$item())),
                as.numeric((a$H - b$H)$abs()$max()$item()), as.numeric(a$H$abs()$max()$item())))
            }
            !is.null(a) && !is.null(b) &&
              abs(as.numeric(a$f$item()) - as.numeric(b$f$item())) <= 1e-10 * max(1, abs(as.numeric(a$f$item()))) &&
              as.numeric((a$H - b$H)$abs()$max()$item()) <= 1e-9 * max(1, as.numeric(a$H$abs()$max()$item()))
          }
          safe <- function(expr) tryCatch(torch::with_enable_grad(expr), error = function(e) {
            if (isTRUE(getOption("jaba.torch.jit_debug"))) message("jaba.torch jit (Louis): ", conditionMessage(e))
            NULL
          })
          args <- mk_args(0, 0)
          # 追蹤用不帶 requires_grad 的輸入（最早用帶梯度的輸入時追蹤圖和直譯不一致，可能就是 jtp_trace 說明的 gc 問題，
          # 沒有再回頭驗證）。追蹤出的圖照樣可以對帶梯度的輸入求導，下面用帶梯度的輸入在兩點驗證
          args_plain <- c(list(p_t$detach(), u_t$detach()), unname(lapply(u_list, \(t) t$detach())))
          args2 <- mk_args(0.013, 0.021)
          ref1 <- safe(via_eager(args))
          ref2 <- safe(via_eager(args2))
          tr <- torch::with_enable_grad(jtp_trace(f_tr, args_plain, check = function(tr) {
            ok1 <- same(ref1, safe(via_tr(tr, args)))
            ok1 && same(ref2, safe(via_tr(tr, args2)))
          }))
          louis_jit$fn <- tr
        }
        if (is.null(louis_jit$fn)) return(core())
        tens <- do.call(louis_jit$fn, c(list(p_t, u_t), unname(u_list)))
        fw <- louis_unflat(tens, louis_jit$spec, louis_jit$rec_tpl)
        fw$outer_ll <- louis_outer(p_t, u_list, louis_jit$u_steps)$outer_ll
        core(fw = fw)
      }
    }
  }
  obj
}
