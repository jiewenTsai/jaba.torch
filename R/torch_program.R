# M0: 純 torch 編譯層（IR -> torch_program，完全不經過 RTMB::MakeADFun）
# 產出通用的 {par, fn, gr, he, report, scores, env} 目標物件契約。

# 將 IR 變數張量（column-major 扁平或原始形狀）包裝成支援 R 多維與 cbind 元素索引的輕量容器
jtp_arr <- function(t, dims) {
  structure(list(t = t, dims = as.integer(dims)), class = "jtp_arr")
}

as_jtp_t <- function(x) {
  if (inherits(x, "jtp_arr")) return(x$t)
  if (is_t(x)) return(x)
  tt(as.numeric(x))
}

#' @export
`[.jtp_arr` <- function(x, i, j, ...) {
  dims <- x$dims
  to_long_t <- function(v) {
    if (is_t(v)) {
      if (v$dtype == torch::torch_long()) v else v$to(dtype = torch::torch_long())
    } else {
      tl(as.integer(v))
    }
  }
  if (missing(j)) {
    if (missing(i)) return(x$t)
    if (inherits(i, "jtp_cbind") || is.matrix(i)) {
      cols <- if (inherits(i, "jtp_cbind")) {
        unclass(i)
      } else {
        lapply(seq_len(ncol(i)), \(ax) unlist(i[, ax], use.names = FALSE))
      }
      stride <- as.integer(c(1L, cumprod(dims[-length(dims)])))
      col_ts <- lapply(cols, to_long_t)
      lens <- vapply(col_ts, \(ct) ct$numel(), integer(1))
      m_ax <- length(col_ts)
      if (m_ax == 3L && lens[1L] > 1L && lens[2L] > 1L && lens[3L] > max(lens[1L], lens[2L])) {
        # (N, K1, K2) 批次矩陣切片，例如 ibpsi[1:3, 1:3, g[1:N]]
        k1 <- lens[1L]
        k2 <- lens[2L]
        n_b <- lens[3L]
        flat_t <- (col_ts[[1L]]$view(c(1L, k1, 1L)) +
          (col_ts[[2L]]$view(c(1L, 1L, k2)) - 1L) * stride[2L] +
          (col_ts[[3L]]$view(c(n_b, 1L, 1L)) - 1L) * stride[3L])$
          reshape(c(-1L))$to(dtype = torch::torch_long())
        return(x$t$reshape(c(-1L))$index_select(1L, flat_t)$view(c(n_b, k1, k2)))
      }
      if (m_ax >= 2L && lens[m_ax] > 1L) {
        head_lens <- lens[-m_ax]
        n_row <- max(head_lens)
        if (n_row > 1L && n_row != lens[m_ax] && all(head_lens == n_row | head_lens == 1L)) {
          # (N, M) 矩陣切片，例如 cut[item[1:N], 1:Km1] 或 e[p[1:N], j[1:N], 1:K]
          base_flat <- col_ts[[1L]]
          if (m_ax > 2L) {
            for (ax in seq.int(2L, m_ax - 1L)) {
              base_flat <- base_flat + (col_ts[[ax]] - 1L) * stride[ax]
            }
          }
          flat_t <- (base_flat$unsqueeze(2L) + (col_ts[[m_ax]]$unsqueeze(1L) - 1L) * stride[m_ax])$
            reshape(c(-1L))$to(dtype = torch::torch_long())
          return(x$t$reshape(c(-1L))$index_select(1L, flat_t)$view(c(n_row, lens[m_ax])))
        }
      }
      flat_t <- col_ts[[1L]]
      if (length(col_ts) > 1L) {
        for (ax in seq_along(col_ts)[-1L]) {
          flat_t <- flat_t + (col_ts[[ax]] - 1L) * stride[ax]
        }
      }
      flat_t <- flat_t$to(dtype = torch::torch_long())
      return(x$t$reshape(c(-1L))$index_select(1L, flat_t))
    }
    idx_t <- to_long_t(i)
    if (idx_t$ndim == 0L) idx_t <- idx_t$unsqueeze(1L)
    if (length(dims) == 1L) {
      return(x$t$index_select(1L, idx_t))
    }
    return(x$t$reshape(c(-1L))$index_select(1L, idx_t))
  }
  # 2D 索引 x[i, j]（可能是 x[i, ] 整列切片，或 x[i, k]）
  if (missing(i)) i <- seq_len(dims[1L])
  if (missing(j)) j <- seq_len(dims[2L])
  to_int <- function(v) if (is_t(v)) as.integer(v$to(device = "cpu")) else as.integer(v)
  ii <- to_int(i)
  jj <- to_int(j)
  if (length(ii) == 1L && length(jj) == 1L) {
    flat <- ii + (jj - 1L) * dims[1L]
    return(x$t$reshape(c(-1L))$index_select(1L, tl(flat))$squeeze(1L))
  }
  # 回傳 (length(ii), length(jj)) 張量（column-major 展開）
  grid <- expand.grid(ii = ii, jj = jj)
  flat <- grid$ii + (grid$jj - 1L) * dims[1L]
  out <- x$t$reshape(c(-1L))$index_select(1L, tl(flat))
  if (length(ii) == 1L || length(jj) == 1L) return(out)
  out$view(c(length(jj), length(ii)))$t()
}

# 根據 ir$layer$transform、ir$values 與 map 建立初始無限制向量 par 與解包器
torch_prog_phi_spec <- function(ir, map = list()) {
  tr_plan <- ir$layer$transform %||% list()
  fixed <- names(tr_plan)
  bayes <- isTRUE(ir$layer$bayes)

  par_vec <- numeric(0)
  par_names <- character(0)
  entries <- list()
  const_vals <- numeric(0)

  for (v in fixed) {
    tr <- tr_plan[[v]]
    kind <- tr$kind
    info <- tr$info
    val0 <- ir$values[[v]]
    dims <- ir$vars[[v]]$dims %||% length(val0)
    n_tot <- length(val0)

    if (kind %in% c("identity", "log", "logit")) {
      est_idx <- as.integer(info$idx)
      raw_th <- value_tr[[kind]]$forward(val0, info, v)
      fm <- map[[v]]
      if (is.null(fm)) {
        pos <- length(par_vec) + seq_along(raw_th)
        par_vec <- c(par_vec, raw_th)
        par_names <- c(par_names, rep(v, length(raw_th)))
        entries[[v]] <- list(kind = kind, n_tot = n_tot, dims = dims, est_idx = est_idx,
          free_pos = pos, free_pos_t = tl(pos), fix_idx = integer(0), fix_const_idx = integer(0))
      } else {
        # 支援 |> fix() 的 factor 遮罩
        sel <- !is.na(fm)
        lev <- as.integer(factor(fm[sel]))
        n_free <- if (length(lev) > 0L) max(lev) else 0L
        free_th <- if (n_free > 0L) {
          vapply(seq_len(n_free), \(k) raw_th[which(sel)[which(lev == k)[1L]]], numeric(1))
        } else {
          numeric(0)
        }
        pos <- length(par_vec) + seq_len(n_free)
        par_vec <- c(par_vec, free_th)
        par_names <- c(par_names, rep(v, n_free))

        # est_idx 對應到 fm 的位置
        free_map_pos <- pos[lev]
        fix_local <- which(!sel)
        fix_vals <- as.numeric(val0)[est_idx[fix_local]]
        fix_c_idx <- if (length(fix_vals) > 0L) {
          c_start <- length(const_vals) + 1L
          const_vals <- c(const_vals, fix_vals)
          seq.int(c_start, length(const_vals))
        } else {
          integer(0)
        }
        entries[[v]] <- list(kind = kind, n_tot = n_tot, dims = dims, est_idx = est_idx,
          sel = sel, free_pos = free_map_pos,
          free_pos_t = if (any(sel)) tl(free_map_pos) else NULL,
          fix_local = fix_local, fix_const_idx = fix_c_idx,
          all_raw = as.numeric(val0))
      }
      # 若變數中還有未估計到的元素（例如部份元素是資料），補進常數區
      rem <- setdiff(seq_len(n_tot), est_idx)
      if (length(rem) > 0L) {
        c_start <- length(const_vals) + 1L
        const_vals <- c(const_vals, as.numeric(val0)[rem])
        entries[[v]]$rem_idx <- rem
        entries[[v]]$rem_const_idx <- seq.int(c_start, length(const_vals))
      } else {
        entries[[v]]$rem_idx <- integer(0)
      }
    } else if (kind == "simplex") {
      raw_th <- value_tr$simplex$forward(val0, info, v)
      pos <- length(par_vec) + seq_along(raw_th)
      par_vec <- c(par_vec, raw_th)
      par_names <- c(par_names, rep(v, length(raw_th)))
      entries[[v]] <- list(kind = "simplex", n_tot = n_tot, dims = dims,
        blocks = info$blocks, free_pos = pos, free_pos_t = tl(pos), val0 = as.numeric(val0))
    } else if (kind == "pd") {
      raw_th <- value_tr$pd$forward(val0, info, v)
      pos <- length(par_vec) + seq_along(raw_th)
      par_vec <- c(par_vec, raw_th)
      par_names <- c(par_names, rep(v, length(raw_th)))
      entries[[v]] <- list(kind = "pd", n_tot = n_tot, dims = dims,
        blocks = info$blocks, free_pos = pos, free_pos_t = tl(pos), val0 = as.numeric(val0))
    } else {
      stop("torch_program: unsupported transform kind `", kind, "` on `", v, "`", call. = FALSE)
    }
  }

  names(par_vec) <- par_names
  const_t <- if (length(const_vals) > 0L) tt(const_vals) else NULL

  unpack <- function(p_t) {
    ph <- list()
    jac_t <- if (bayes) tt(0) else NULL
    for (v in fixed) {
      e <- entries[[v]]
      if (e$kind %in% c("identity", "log", "logit")) {
        if (is.null(e$sel)) {
          th <- p_t$index_select(1L, e$free_pos_t)
          if (e$kind == "log") {
            vals <- torch::torch_exp(th)
            if (bayes) jac_t <- jac_t + torch::torch_sum(th)
          } else if (e$kind == "logit") {
            res <- t_logit_constrain(th)
            vals <- res$x
            if (bayes) jac_t <- jac_t + res$jac
          } else {
            vals <- th
          }
        } else {
          # map / fix() 遮罩：組裝自由元素與固定常數元素
          n_est <- length(e$est_idx)
          slots <- vector("list", n_est)
          ord <- integer(0)
          parts <- list()
          if (any(e$sel)) {
            th_free <- p_t$index_select(1L, e$free_pos_t)
            if (e$kind == "log") {
              vals_free <- torch::torch_exp(th_free)
              if (bayes) jac_t <- jac_t + torch::torch_sum(th_free)
            } else if (e$kind == "logit") {
              res <- t_logit_constrain(th_free)
              vals_free <- res$x
              if (bayes) jac_t <- jac_t + res$jac
            } else {
              vals_free <- th_free
            }
            ord <- c(ord, which(e$sel))
            parts <- c(parts, list(vals_free))
          }
          if (length(e$fix_local) > 0L) {
            c_fix <- const_t$index_select(1L, tl(e$fix_const_idx))
            ord <- c(ord, e$fix_local)
            parts <- c(parts, list(c_fix))
          }
          vals <- torch::torch_cat(parts, dim = 1L)$index_select(1L, tl(order(ord)))
        }
        if (length(e$rem_idx) > 0L) {
          c_rem <- const_t$index_select(1L, tl(e$rem_const_idx))
          full <- torch::torch_cat(list(vals, c_rem), dim = 1L)$index_select(
            1L, tl(order(c(e$est_idx, e$rem_idx))))
        } else {
          full <- vals
        }
        ph[[v]] <- full
      } else if (e$kind == "simplex") {
        th_all <- p_t$index_select(1L, e$free_pos_t)
        off <- 0L
        if (length(e$blocks) == 1L && length(e$blocks[[1L]]) == e$n_tot &&
            identical(as.integer(e$blocks[[1L]]), seq_len(e$n_tot))) {
          res <- t_simplex_constrain(th_all)
          ph[[v]] <- res$x
          if (bayes) jac_t <- jac_t + res$jac
        } else {
          out_parts <- list()
          out_pos <- integer(0)
          for (blk in e$blocks) {
            n_th <- length(blk) - 1L
            th_b <- th_all$index_select(1L, tl(off + seq_len(n_th)))
            res <- t_simplex_constrain(th_b)
            out_parts <- c(out_parts, list(res$x))
            out_pos <- c(out_pos, blk)
            if (bayes) jac_t <- jac_t + res$jac
            off <- off + n_th
          }
          ph[[v]] <- torch::torch_cat(out_parts, dim = 1L)$index_select(1L, tl(order(out_pos)))
        }
      } else if (e$kind == "pd") {
        th_all <- p_t$index_select(1L, e$free_pos_t)
        off <- 0L
        out_parts <- list()
        out_pos <- integer(0)
        for (bi in e$blocks) {
          n_th <- length(bi$lt)
          th_b <- th_all$index_select(1L, tl(off + seq_len(n_th)))
          res <- t_pd_cholesky_constrain(th_b, bi$p, bi$lt, bi$dg)
          out_parts <- c(out_parts, list(res$x))
          out_pos <- c(out_pos, bi$pos)
          if (bayes) jac_t <- jac_t + res$jac
          off <- off + n_th
        }
        ph[[v]] <- torch::torch_cat(out_parts, dim = 1L)$index_select(1L, tl(order(out_pos)))
      }
    }
    list(ph = ph, jac_t = jac_t)
  }

  par_list <- function(p = par_vec) {
    out <- list()
    for (v in fixed) {
      e <- entries[[v]]
      th <- unname(as.numeric(p[names(p) == v]))
      if (e$kind %in% c("identity", "log", "logit")) {
        if (is.null(e$sel)) {
          vals <- if (e$kind == "log") exp(th) else if (e$kind == "logit") stats::plogis(th) else th
          x <- e$all_raw %||% numeric(e$n_tot)
          x[e$est_idx] <- vals
        } else {
          x <- e$all_raw
          if (any(e$sel)) {
            lev <- as.integer(factor(map[[v]][e$sel]))
            vals <- if (e$kind == "log") exp(th[lev]) else if (e$kind == "logit") stats::plogis(th[lev]) else th[lev]
            x[e$est_idx[e$sel]] <- vals
          }
        }
      } else {
        tr <- tr_plan[[v]]
        x <- value_tr[[tr$kind]]$backward(th, e$val0, tr$info)$x
      }
      if (length(e$dims) > 1L) dim(x) <- e$dims
      out[[v]] <- x
    }
    out
  }

  list(par = par_vec, bayes = bayes, fixed = fixed, entries = entries,
    unpack = unpack, par_list = par_list)
}

# 把單一宣告編譯成純 torch 向量化求值步驟（不經由 RTMB）
torch_prog_compile_decl <- function(d, ir, k, row_in_obj, need_det) {
  rows <- ir_decl_rows(ir, k)
  if (d$type == "stoch") {
    active <- which(row_in_obj[rows])
    if (length(active) == 0L) return(NULL)
  } else {
    active <- which(need_det[rows])
    if (length(active) == 0L) return(NULL)
  }

  grid <- d$grid[active, , drop = FALSE]
  sub <- if (ncol(grid) > 0L) {
    stats::setNames(lapply(seq_len(ncol(grid)), \(j) as.integer(grid[, j])), colnames(grid))
  } else {
    list()
  }
  const_env <- list2env(ir$inputs, parent = baseenv())

  vectorize_expr_torch <- function(e, sub) {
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
      idx <- lapply(raw_idx, vectorize_expr_torch, sub = sub)
      if (length(idx) == 1L || !has_loop) return(as.call(c(list(as.name("["), var), idx)))
      return(as.call(list(as.name("["), var, as.call(c(list(as.name("cbind")), idx)))))
    }
    as.call(c(list(e[[1L]]), lapply(as.list(e)[-1L], vectorize_expr_torch, sub = sub)))
  }

  prep_expr <- function(e) {
    e <- expand_ranges(e, const_env)
    vectorize_expr_torch(e, sub)
  }

  if (d$type == "determ") {
    n_tot <- length(ir$values[[d$target]])
    lhs_elems <- as.integer(unlist(lapply(rows[active], \(g) ir_row_elems(ir, g))))
    # 若 RHS 參照目標變數本身（例如 cut[k + 1] <- cut[k] + gap[k]），逐列依序更新
    is_rec <- (length(active) > 1L) && (d$target %in% all.vars(d$rhs))
    if (is_rec) {
      rhs_list <- lapply(seq_along(active), \(ii) {
        sub_i <- if (ncol(grid) > 0L) {
          stats::setNames(lapply(seq_len(ncol(grid)), \(j) as.integer(grid[ii, j])), colnames(grid))
        } else {
          list()
        }
        vectorize_expr_torch(expand_ranges(d$rhs, const_env), sub_i)
      })
      elem_list <- lapply(rows[active], \(g) as.integer(ir_row_elems(ir, g)))
      return(list(type = "determ", target = d$target, recursive = TRUE,
        rhs_list = rhs_list, elem_list = elem_list, n_tot = n_tot))
    }
    rhs_v <- prep_expr(d$rhs)
    is_full <- (length(lhs_elems) == n_tot && identical(lhs_elems, seq_len(n_tot)))
    return(list(type = "determ", target = d$target, recursive = FALSE, rhs = rhs_v,
      full = is_full, elems = if (is_full) NULL else lhs_elems,
      n_tot = n_tot))
  }

  # 設限資料（dinterval）：t 缺失的列換成 log P(lo < y <= hi)
  if (identical(d$dist, "dinterval")) {
    d_args <- as.list(d$rhs)[-1L]
    t_expr <- d_args[[1L]]
    c_expr <- d_args[[2L]]
    y_var <- all.vars(t_expr)[1L]
    yk <- which(vapply(ir$decls, \(dd) identical(dd$type, "stoch") && identical(all.vars(dd$lhs)[1L], y_var), logical(1L)))[1L]
    if (is.na(yk)) stop("torch_program: dinterval() target `", y_var, "` has no `~` declaration", call. = FALSE)
    dy <- ir$decls[[yk]]
    y_idx <- as.list(dy$lhs)[-(1:2)]
    y_dims <- ir$vars[[y_var]]$dims %||% length(ir$values[[y_var]])
    idx_names <- colnames(grid)
    env_vals <- list2env(c(ir$inputs, ir$values), parent = baseenv())
    obs_y <- ir$observed[[y_var]]

    is_na <- logical(nrow(grid))
    lo <- numeric(nrow(grid))
    hi <- numeric(nrow(grid))
    for (r in seq_len(nrow(grid))) {
      for (ax in seq_along(idx_names)) env_vals[[idx_names[ax]]] <- as.integer(grid[r, ax])
      y_sub <- lapply(as.list(t_expr)[-(1:2)], \(e) as.integer(eval(e, env_vals)))
      y_elem <- ir_linear_index(y_sub, y_dims)
      if (!isTRUE(obs_y[y_elem])) {
        is_na[r] <- TRUE
        cval <- as.numeric(eval(d$lhs, env_vals))
        cuts <- as.numeric(eval(c_expr, env_vals))
        lo[r] <- if (cval == 0) -Inf else cuts[cval]
        hi[r] <- if (cval >= length(cuts)) Inf else cuts[cval + 1L]
      }
    }
    na_pos <- which(is_na)
    if (length(na_pos) == 0L) return(NULL)

    sub_y <- stats::setNames(as.list(t_expr)[-(1:2)], vapply(y_idx, as.character, character(1L)))
    sub_na <- if (ncol(grid) > 0L) {
      stats::setNames(lapply(seq_len(ncol(grid)), \(j) as.integer(grid[na_pos, j])), colnames(grid))
    } else {
      list()
    }
    y_args_raw <- ir_dist_args(dy)
    y_args_v <- lapply(y_args_raw, \(ae) {
      ae_sub <- do.call(substitute, list(ae, sub_y))
      vectorize_expr_torch(expand_ranges(ae_sub, const_env), sub_na)
    })
    return(list(
      type = "censor", target = d$target, y_dist = dy$dist, y_args = y_args_v,
      lo = lo[na_pos], hi = hi[na_pos],
      lo_t = tt(lo[na_pos]), hi_t = tt(hi[na_pos]),
      is_left = is.infinite(lo[na_pos]), is_right = is.infinite(hi[na_pos]),
      na_pos = na_pos, na_pos_t = tl(na_pos), n_active = nrow(grid), trunc_add = 0
    ))
  }

  # stoch 宣告
  lhs_v <- prep_expr(d$lhs)
  args_raw <- ir_dist_args(d)
  args_v <- lapply(args_raw, prep_expr)

  # 處理 link 改寫 -> 優先用數值穩定的 log-scale 密度
  dist_name <- d$dist
  if (identical(dist_name, "dbern") && is.call(args_v$prob)) {
    fn_nm <- as.character(args_v$prob[[1L]])
    if (identical(fn_nm, "ilogit")) {
      dist_name <- "dbern_logit"
      args_v <- list(eta = args_v$prob[[2L]])
    } else if (identical(fn_nm, "phi")) {
      dist_name <- "dbern_probit"
      args_v <- list(eta = args_v$prob[[2L]])
    } else if (identical(fn_nm, "icloglog")) {
      dist_name <- "dbern_cloglog"
      args_v <- list(eta = args_v$prob[[2L]])
    }
  } else if (identical(dist_name, "dbin") && is.call(args_v$prob)) {
    fn_nm <- as.character(args_v$prob[[1L]])
    if (identical(fn_nm, "ilogit")) {
      dist_name <- "dbin_logit"
      args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
    } else if (identical(fn_nm, "phi")) {
      dist_name <- "dbin_probit"
      args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
    }
  } else if (identical(dist_name, "dpois") && is.call(args_v$lambda) &&
             identical(args_v$lambda[[1L]], as.name("exp"))) {
    dist_name <- "dpois_log"
    args_v <- list(log_lambda = args_v$lambda[[2L]])
  }

  # 截斷常數（例如 half_normal: T(dnorm(0, sd), 0, Inf) -> + log(2) per row）
  trunc_add <- 0
  if (isTRUE(d$truncated)) {
    rhs_list <- as.list(d$rhs)
    lo <- rhs_list[["lower_"]]
    hi <- rhs_list[["upper_"]]
    if (identical(dist_name, "dnorm") && identical(as.numeric(lo), 0) &&
        identical(as.numeric(hi), Inf)) {
      if (is.numeric(args_raw$mean) && all(args_raw$mean == 0)) {
        trunc_add <- length(active) * log(2)
      }
    }
  }

  list(type = "stoch", target = d$target, dist = dist_name,
    lhs = lhs_v, args = args_v, trunc_add = trunc_add)
}

# 編譯期把資料與常數轉為 float64 jtp_arr（供 torch_program 與 torch_enum_obj 共用）
torch_prog_static_env <- function(ir) {
  static_env <- list()
  for (nm in names(ir$inputs)) {
    val <- ir$inputs[[nm]]
    if (is.numeric(val) || is.logical(val)) {
      if (length(dim(val)) > 1L) {
        static_env[[nm]] <- jtp_arr(tt(as.numeric(val)), dim(val))
      } else {
        static_env[[nm]] <- jtp_arr(tt(as.numeric(val)), length(val))
      }
    }
  }
  for (nm in names(ir$vars)) {
    if (isTRUE(ir$vars[[nm]]$data) && !nm %in% names(static_env)) {
      val <- ir$values[[nm]]
      dims <- ir$vars[[nm]]$dims %||% length(val)
      static_env[[nm]] <- jtp_arr(tt(as.numeric(val)), dims)
    }
  }
  static_env
}

# R 的循環規則翻成 torch 廣播（任務 golden 對拍：g315、g323、g332、g335）：
# - (N, K) 矩陣 op 長度 N 向量：R 沿欄循環，向量對齊每一列 → 向量補成 (N, 1)
# - 長度 N 的迴圈向量 op 長度 K 的常數範圍（如 k01[1:2] * eta[i]、cut[1:3] / s[g[i]]）：
#   向量化後兩邊都是 1D 但長度不同 → 外積成 (N, K)，較長的一邊當列（迴圈索引）
t_bcast <- function(a, b) {
  a <- as_jtp_t(a)
  b <- as_jtp_t(b)
  da <- a$ndim
  db <- b$ndim
  if (da == 2L && db == 1L) {
    nb <- b$shape[1L]
    if (nb > 1L && nb == a$shape[1L]) b <- b$unsqueeze(2L)
  } else if (da == 1L && db == 2L) {
    na <- a$shape[1L]
    if (na > 1L && na == b$shape[1L]) a <- a$unsqueeze(2L)
  } else if (da == 1L && db == 1L) {
    na <- a$shape[1L]
    nb <- b$shape[1L]
    if (na > 1L && nb > 1L && na != nb) {
      if (na > nb) {
        a <- a$unsqueeze(2L)
        b <- b$unsqueeze(1L)
      } else {
        a <- a$unsqueeze(1L)
        b <- b$unsqueeze(2L)
      }
    }
  }
  list(a, b)
}

# 純 torch 數學環境（供 torch_program 與 torch_enum_obj 共用）
torch_prog_math_env <- function() {
  bin_op <- function(f) {
    function(a, b) {
      ab <- t_bcast(a, b)
      f(ab[[1L]], ab[[2L]])
    }
  }
  env <- list2env(list(
    ilogit = function(x) torch::torch_sigmoid(as_jtp_t(x)),
    expit = function(x) torch::torch_sigmoid(as_jtp_t(x)),
    logit = function(p) {
      pt <- torch::torch_clamp(as_jtp_t(p), min = 1e-15, max = 1 - 1e-15)
      torch::torch_log(pt) - torch::torch_log(1 - pt)
    },
    phi = function(x) torchkit::t_log_ndtr(as_jtp_t(x))$exp(),
    iprobit = function(x) torchkit::t_log_ndtr(as_jtp_t(x))$exp(),
    pnorm = function(q, mean = 0, sd = 1) {
      torchkit::t_log_ndtr((as_jtp_t(q) - as_jtp_t(mean)) / as_jtp_t(sd))$exp()
    },
    probit = function(p) {
      pt <- torch::torch_clamp(as_jtp_t(p), min = 1e-15, max = 1 - 1e-15)
      tt(sqrt(2)) * torch::torch_erfinv(tt(2) * pt - tt(1))
    },
    icloglog = function(x) -torch::torch_expm1(-torch::torch_exp(as_jtp_t(x))),
    cloglog = function(p) torch::torch_log(-torch::torch_log1p(-as_jtp_t(p))),
    log_mix = function(p, lp1, lp2) {
      pt <- torch::torch_clamp(as_jtp_t(p), min = 1e-15, max = 1 - 1e-15)
      l1 <- as_jtp_t(lp1)
      l2 <- as_jtp_t(lp2)
      m <- torch::torch_maximum(l1, l2)
      m + torch::torch_log(pt * torch::torch_exp(l1 - m) + (tt(1) - pt) * torch::torch_exp(l2 - m))
    },
    stukel = function(x, a1, a2) {
      xt <- as_jtp_t(x)
      a1t <- as_jtp_t(a1)
      a2t <- as_jtp_t(a2)
      a1_nz <- torch::torch_abs(a1t) > tt(1e-6)
      a2_nz <- torch::torch_abs(a2t) > tt(1e-6)
      a1_s <- torch::torch_where(a1_nz, a1t, tt(1))
      a2_s <- torch::torch_where(a2_nz, a2t, tt(1))
      # x >= 0 branch
      s_pos_gt <- torch::torch_expm1(a1_s * xt) / a1_s
      s_pos_lt <- -torch::torch_log(torch::torch_clamp(tt(1) - a1_s * xt, min = 1e-12)) / a1_s
      s_pos <- torch::torch_where(a1_nz, torch::torch_where(a1t > tt(0), s_pos_gt, s_pos_lt), xt)
      # x < 0 branch
      s_neg_gt <- -torch::torch_expm1(-a2_s * xt) / a2_s
      s_neg_lt <- torch::torch_log(torch::torch_clamp(tt(1) + a2_s * xt, min = 1e-12)) / a2_s
      s_neg <- torch::torch_where(a2_nz, torch::torch_where(a2t > tt(0), s_neg_gt, s_neg_lt), xt)
      torch::torch_where(xt >= tt(0), s_pos, s_neg)
    },
    inprod = function(a, b) {
      ab <- t_bcast(a, b)
      torch::torch_sum(ab[[1L]] * ab[[2L]], dim = -1L)
    },
    inverse = function(x) {
      if (inherits(x, "jtp_arr") && length(x$dims) == 2L && x$t$ndim == 1L) {
        m <- x$t$reshape(c(x$dims[2L], x$dims[1L]))$t()
        return(torch::linalg_inv(m))
      }
      torch::linalg_inv(as_jtp_t(x))
    },
    `:` = function(a, b) {
      to_s <- function(v) {
        if (inherits(v, "jtp_arr")) v <- v$t
        if (is_t(v)) as.integer(v$to(device = "cpu")$item()) else as.integer(v)
      }
      base::`:`(to_s(a), to_s(b))
    },
    exp = function(x) torch::torch_exp(as_jtp_t(x)),
    log = function(x) torch::torch_log(as_jtp_t(x)),
    log1p = function(x) torch::torch_log1p(as_jtp_t(x)),
    expm1 = function(x) torch::torch_expm1(as_jtp_t(x)),
    sqrt = function(x) torch::torch_sqrt(as_jtp_t(x)),
    abs = function(x) torch::torch_abs(as_jtp_t(x)),
    sign = function(x) torch::torch_sign(as_jtp_t(x)),
    lgamma = function(x) torch::torch_lgamma(as_jtp_t(x)),
    gamma = function(x) torch::torch_exp(torch::torch_lgamma(as_jtp_t(x))),
    lfactorial = function(x) torch::torch_lgamma(as_jtp_t(x) + tt(1)),
    lchoose = function(n, k) {
      nk <- t_bcast(n, k)
      torch::torch_lgamma(nk[[1L]] + tt(1)) - torch::torch_lgamma(nk[[2L]] + tt(1)) -
        torch::torch_lgamma(nk[[1L]] - nk[[2L]] + tt(1))
    },
    tanh = function(x) torch::torch_tanh(as_jtp_t(x)),
    atanh = function(x) torch::torch_atanh(as_jtp_t(x)),
    sin = function(x) torch::torch_sin(as_jtp_t(x)),
    cos = function(x) torch::torch_cos(as_jtp_t(x)),
    step = function(x) (as_jtp_t(x) >= 0)$to(dtype = dt64()),
    nimStep = function(x) (as_jtp_t(x) >= 0)$to(dtype = dt64()),
    equals = function(a, b) {
      ab <- t_bcast(a, b)
      (ab[[1L]] == ab[[2L]])$to(dtype = dt64())
    },
    nimEquals = function(a, b) {
      ab <- t_bcast(a, b)
      (ab[[1L]] == ab[[2L]])$to(dtype = dt64())
    },
    # max()/min()：兩個引數逐元素（同 jaba 的 vec_fun），一個引數是全體最大／最小
    max = function(a, b) {
      if (missing(b)) return(torch::torch_max(as_jtp_t(a)))
      ab <- t_bcast(a, b)
      torch::torch_maximum(ab[[1L]], ab[[2L]])
    },
    min = function(a, b) {
      if (missing(b)) return(torch::torch_min(as_jtp_t(a)))
      ab <- t_bcast(a, b)
      torch::torch_minimum(ab[[1L]], ab[[2L]])
    },
    pmax = function(a, b) {
      ab <- t_bcast(a, b)
      torch::torch_maximum(ab[[1L]], ab[[2L]])
    },
    pmin = function(a, b) {
      ab <- t_bcast(a, b)
      torch::torch_minimum(ab[[1L]], ab[[2L]])
    },
    pow = bin_op(function(a, b) a^b),
    `+` = function(a, b) if (missing(b)) as_jtp_t(a) else bin_op(function(x, y) x + y)(a, b),
    `-` = function(a, b) if (missing(b)) -as_jtp_t(a) else bin_op(function(x, y) x - y)(a, b),
    `*` = bin_op(function(a, b) a * b),
    `/` = bin_op(function(a, b) a / b),
    `^` = bin_op(function(a, b) a^b),
    sum = function(x) torch::torch_sum(as_jtp_t(x)),
    prod = function(x) torch::torch_prod(as_jtp_t(x)),
    mean = function(x) torch::torch_mean(as_jtp_t(x)),
    cbind = function(...) structure(list(...), class = "jtp_cbind"),
    c = function(...) {
      xs <- lapply(list(...), as_jtp_t)
      torch::torch_cat(lapply(xs, \(v) if (v$ndim == 0L) v$unsqueeze(1L) else v), dim = 1L)
    }
  ), parent = baseenv())
  dists_lpdf <- make_t_dist(list(n_x = 0L, xcache = list()))
  for (dnm in names(dists_lpdf)) {
    local({
      fn <- dists_lpdf[[dnm]]
      env[[paste0("lpdf_", dnm)]] <- function(...) {
        do.call(fn, lapply(list(...), as_jtp_t))
      }
    })
  }
  env
}

# 精確對應每個潛在變數宣告列所屬的獨立單位（支援 N x K 矩陣，不會產生長度截斷警告）
ir_lat_row_units <- function(ir, lat_vars, ul) {
  elem_to_unit <- list()
  off <- 0L
  for (v in lat_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    n_v <- length(idx_v)
    u_map <- rep(NA_integer_, length(ir$values[[v]]))
    if (n_v > 0L) u_map[idx_v] <- ul$elem_unit[off + seq_len(n_v)]
    elem_to_unit[[v]] <- u_map
    off <- off + n_v
  }
  lat_rows <- ir_var_rows(ir, lat_vars)
  row_unit <- rep(NA_integer_, ir_n_rows(ir))
  for (r in lat_rows) {
    v_r <- ir$decls[[ir$row_decl[r]]]$target
    u_r <- unique(stats::na.omit(elem_to_unit[[v_r]][ir_row_elems(ir, r)]))
    if (length(u_r) >= 1L) row_unit[r] <- u_r[1L]
  }
  list(lat_rows = lat_rows, row_unit = row_unit)
}

# 評估單一編譯步驟；回傳 NULL（determ）或每列對數密度向量（stoch）
torch_prog_eval_step <- function(sp, var_env, dists, ir) {
  if (sp$type == "determ") {
    dims <- ir$vars[[sp$target]]$dims %||% sp$n_tot
    if (isTRUE(sp$recursive)) {
      prev_t <- get0(sp$target, envir = var_env, inherits = TRUE)
    if (!inherits(prev_t, "jtp_arr") && !is_t(prev_t)) prev_t <- NULL
    cur <- as_jtp_t(prev_t %||% torch::torch_zeros(sp$n_tot, dtype = dt64()))$reshape(c(-1L))
      for (ii in seq_along(sp$rhs_list)) {
        var_env[[sp$target]] <- jtp_arr(cur, dims)
        v_i <- as_jtp_t(eval(sp$rhs_list[[ii]], var_env))
        if (v_i$ndim == 0L) v_i <- v_i$unsqueeze(1L)
        if (v_i$ndim > 1L) v_i <- v_i$reshape(c(-1L))
        el_i <- sp$elem_list[[ii]]
        if (v_i$numel() == 1L && length(el_i) > 1L) v_i <- v_i$expand(length(el_i))
        cur <- cur$scatter(1L, tl(el_i), v_i)
      }
      var_env[[sp$target]] <- jtp_arr(cur, dims)
      return(NULL)
    }
    val <- as_jtp_t(eval(sp$rhs, var_env))
    if (sp$full) {
      var_env[[sp$target]] <- jtp_arr(val, dims)
    } else {
      if (val$ndim == 0L) val <- val$unsqueeze(1L)
      if (val$ndim > 1L) val <- val$reshape(c(-1L))
      if (val$numel() == 1L && length(sp$elems) > 1L) val <- val$expand(length(sp$elems))
      prev_t <- get0(sp$target, envir = var_env, inherits = TRUE)
    if (!inherits(prev_t, "jtp_arr") && !is_t(prev_t)) prev_t <- NULL
    cur <- as_jtp_t(prev_t %||% torch::torch_zeros(sp$n_tot, dtype = dt64()))$reshape(c(-1L))
      upd <- cur$scatter(1L, tl(sp$elems), val)
      var_env[[sp$target]] <- jtp_arr(upd, dims)
    }
    return(NULL)
  }
  if (identical(sp$type, "censor")) {
    arg_vals <- lapply(sp$y_args, \(ae) as_jtp_t(eval(ae, var_env)))
    t_log_cdf <- function(dist, a, x_t) {
      switch(dist,
        dnorm = torchkit::t_log_ndtr((x_t - a$mean) / a$sd),
        dlnorm = torchkit::t_log_ndtr((torch::torch_log(torch::torch_clamp(x_t, min = 1e-300)) - a$meanlog) / a$sdlog),
        dlogis = -torch::nnf_softplus(-(x_t - a$location) / a$scale),
        dexp = torch::torch_log(torch::torch_clamp(-torch::torch_expm1(-a$rate * x_t), min = 1e-300)),
        dweib = torch::torch_log(torch::torch_clamp(-torch::torch_expm1(-(x_t / a$scale)^a$shape), min = 1e-300)),
        stop("torch_program: dinterval() censoring does not support distribution `", dist, "` yet", call. = FALSE)
      )
    }
    t_log_sf <- function(dist, a, x_t) {
      switch(dist,
        dnorm = torchkit::t_log_ndtr(-(x_t - a$mean) / a$sd),
        dlnorm = torchkit::t_log_ndtr(-(torch::torch_log(torch::torch_clamp(x_t, min = 1e-300)) - a$meanlog) / a$sdlog),
        dlogis = -torch::nnf_softplus((x_t - a$location) / a$scale),
        dexp = -a$rate * x_t,
        dweib = -(x_t / a$scale)^a$shape,
        stop("torch_program: dinterval() censoring does not support distribution `", dist, "` yet", call. = FALSE)
      )
    }
    lp_c <- if (all(sp$is_left)) {
      t_log_cdf(sp$y_dist, arg_vals, sp$hi_t)
    } else if (all(sp$is_right)) {
      t_log_sf(sp$y_dist, arg_vals, sp$lo_t)
    } else {
      f_hi <- t_log_cdf(sp$y_dist, arg_vals, sp$hi_t)
      f_lo <- t_log_cdf(sp$y_dist, arg_vals, sp$lo_t)
      lp_int <- f_hi + torch::torch_log(torch::torch_clamp(-torch::torch_expm1(f_lo - f_hi), min = 1e-300))
      lp_r <- t_log_sf(sp$y_dist, arg_vals, sp$lo_t)
      out_c <- torch::torch_where(tt(sp$is_left)$to(dtype = torch::torch_bool()), f_hi, lp_int)
      torch::torch_where(tt(sp$is_right)$to(dtype = torch::torch_bool()), lp_r, out_c)
    }
    if (length(sp$na_pos) == sp$n_active) return(lp_c)
    return(torch::torch_zeros(sp$n_active, dtype = dt64())$scatter(1L, sp$na_pos_t, lp_c))
  }
  x_val <- as_jtp_t(eval(sp$lhs, var_env))
  arg_vals <- lapply(sp$args, \(ae) as_jtp_t(eval(ae, var_env)))
  fn_dist <- dists[[sp$dist]]
  if (is.null(fn_dist)) {
    stop("torch_program: distribution `", sp$dist, "` is not supported yet", call. = FALSE)
  }
  do.call(fn_dist, c(list(x_val), arg_vals))
}

#' Compile a jaba IR directly into a pure-torch program (no RTMB)
#' @noRd
torch_program <- function(ir, map = list()) {
  phi_spec <- torch_prog_phi_spec(ir, map = map)
  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det

  steps <- Filter(Negate(is.null), lapply(ir$order, \(k) {
    torch_prog_compile_decl(ir$decls[[k]], ir, k, row_in_obj, need_det)
  }))
  static_env <- torch_prog_static_env(ir)
  math_env <- torch_prog_math_env()
  static_parent <- list2env(static_env, parent = math_env)
  dists <- make_t_dist(list(n_x = 0L, xcache = list()))

  eval_total <- function(p_t, u_list = NULL) {
    up <- phi_spec$unpack(p_t)
    var_env <- new.env(parent = static_parent)
    for (v in names(up$ph)) {
      dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
      var_env[[v]] <- jtp_arr(up$ph[[v]], dims)
    }
    if (!is.null(u_list)) {
      for (v in names(u_list)) {
        dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
        var_env[[v]] <- jtp_arr(u_list[[v]], dims)
      }
    }

    ll <- tt(0)
    for (sp in steps) {
      lp <- torch_prog_eval_step(sp, var_env, dists, ir)
      if (!is.null(lp)) {
        ll <- ll + torch::torch_sum(lp)
        if (sp$trunc_add != 0) ll <- ll + sp$trunc_add
      }
    }

    if (!is.null(up$jac_t)) ll <- ll + up$jac_t
    -ll
  }

  list(
    par = phi_spec$par,
    map = map,
    bayes = phi_spec$bayes,
    unpack = phi_spec$unpack,
    par_list = phi_spec$par_list,
    eval_total = eval_total,
    meta = list(ir = ir, steps = steps, static_env = static_env,
      math_env = math_env, static_parent = static_parent, dists = dists)
  )
}

#' Build a universal MakeADFun-compatible torch objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_make_obj <- function(prog, eval_fn, report_fn = NULL, scores_fn = NULL,
                           he_mode = c("auto", "exact", "none"), he_max_d = 30L) {
  he_mode <- match.arg(he_mode)
  par0 <- prog$par
  d <- length(par0)

  env <- new.env(parent = emptyenv())
  env$map <- prog$map
  env$last.par <- par0
  env$parList <- function(x = env$last.par) prog$par_list(x)
  env$program <- prog

  fn <- function(p = par0) {
    p_num <- unname(as.numeric(p))
    env$last.par <- stats::setNames(p_num, names(par0))
    torch::with_no_grad({
      as.numeric(eval_fn(tt(p_num))$item())
    })
  }

  gr <- function(p = par0) {
    torch_state$used <- TRUE
    p_num <- unname(as.numeric(p))
    env$last.par <- stats::setNames(p_num, names(par0))
    p_t <- tt(p_num)$requires_grad_(TRUE)
    val <- eval_fn(p_t)
    g_t <- torch::autograd_grad(val, p_t)[[1L]]
    as.numeric(g_t$to(device = "cpu"))
  }

  use_exact_he <- (he_mode == "exact") || (he_mode == "auto" && d <= he_max_d)
  he <- if (use_exact_he && d > 0L) {
    function(p = par0) {
      torch_state$used <- TRUE
      p_num <- unname(as.numeric(p))
      p_t <- tt(p_num)$requires_grad_(TRUE)
      val <- eval_fn(p_t)
      g_t <- torch::autograd_grad(val, p_t, create_graph = TRUE)[[1L]]
      cols <- lapply(seq_len(d), \(j) {
        h_j <- torch::autograd_grad(g_t[j], p_t, retain_graph = j < d)[[1L]]
        as.numeric(h_j$to(device = "cpu"))
      })
      do.call(cbind, cols)
    }
  } else {
    NULL
  }

  report <- if (!is.null(report_fn)) {
    function(p = env$last.par) report_fn(p)
  } else {
    function(p = env$last.par) prog$par_list(p)
  }

  list(
    par = par0,
    fn = fn,
    gr = gr,
    he = he,
    report = report,
    scores = scores_fn,
    env = env
  )
}

#' Outer-only pure torch objective (no latent variables)
#' @noRd
torch_outer_obj <- function(prog, he_mode = "auto") {
  obj <- torch_make_obj(prog, eval_fn = prog$eval_total, he_mode = he_mode)
  ir <- prog$meta$ir
  steps <- prog$meta$steps
  static_parent <- prog$meta$static_parent
  dists <- prog$meta$dists
  obj$env$unit_ll_t <- function(p_t) {
    up <- prog$unpack(p_t)
    var_env <- new.env(parent = static_parent)
    for (v in names(up$ph)) {
      dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
      var_env[[v]] <- jtp_arr(up$ph[[v]], dims)
    }
    obs_lps <- list()
    for (sp in steps) {
      lp <- torch_prog_eval_step(sp, var_env, dists, ir)
      if (!is.null(lp) && isTRUE(ir$vars[[sp$target]]$data)) {
        obs_lps[[length(obs_lps) + 1L]] <- lp$reshape(c(-1L))
      }
    }
    if (length(obs_lps) == 0L) return(tt(0)$unsqueeze(1L))
    if (length(obs_lps) == 1L) return(obs_lps[[1L]])
    torch::torch_cat(obs_lps, dim = 1L)
  }
  obj
}

#' End-to-end pure torch builder from jaba_model() without touching RTMB
#' @noRd
jaba_torch_program <- function(dsl, data, inits = list(), bayes = FALSE, compiled = NULL) {
  if (!inherits(dsl, "jaba_dsl")) {
    stop("jaba_torch_program: `dsl` must come from jaba_model()", call. = FALSE)
  }
  if (!is.null(compiled)) {
    tr <- compiled$tr
    ir <- compiled$ir
    data_used <- compiled$data_used
    dat_all <- compiled$dat_all
  } else {
    tr <- jaba.ir::dsl_translate(dsl, data)
    constants <- tr$constants %||% list()
    for (v in names(tr$data)) {
      if (!is.null(constants[[v]])) constants[[v]] <- tr$data[[v]] else data[[v]] <- tr$data[[v]]
    }
    used <- all.names(tr$code)
    data_used <- data[names(data) %in% used]
    const_used <- constants[names(constants) %in% used]
    for (v in names(tr$fix)) {
      fv <- tr$fix[[v]]
      x <- inits[[v]] %||% fv
      x[!is.na(fv)] <- fv[!is.na(fv)]
      inits[[v]] <- x
    }
    dat_all <- c(data_used, const_used)
    ir <- jaba.ir::ir_compile(tr$code, dat_all, inits = inits)
  }

  # 使用既有 auto_layers() 依 IR 自動分層與設定 log_par / pd_par，並補齊起始值
  latent_vars <- unlist(tr$latent, use.names = FALSE) %||% character()
  auto <- auto_layers(ir, names(data_used), latent = latent_vars, bayes = bayes)
  fixed <- auto$fixed
  log_par <- auto$log_par
  pd_par <- auto$pd_par

  roles <- prior_roles(tr$code, fixed)
  scale <- lapply(stats::setNames(fixed, fixed), \(v) {
    if (roles[[v]] %in% c("sd", "prec", "var")) prior_scale(ir, v, data_used)
  })
  ir <- fill_inits(ir, fixed, mult = product_factors(tr$code, names(dat_all)), roles = roles, scale = scale)

  has_explicit <- length(latent_vars) > 0L
  rnd_vars <- if (has_explicit) unique(c(tr$latent$random, tr$latent$laplace)) else (auto$random %||% character())
  sr_vars <- if (has_explicit) unique(c(tr$latent$sr, tr$latent$quadrature, tr$latent$grid)) else (auto$sr %||% character())
  mz_vars <- if (has_explicit) unique(c(tr$latent$marginalize, tr$latent$sum)) else (auto$marginalize %||% character())
  ir <- jaba.ir::ir_layer(ir, data_used,
    fixed = fixed,
    random = rnd_vars %||% character(),
    sr = sr_vars %||% character(),
    marginalize = mz_vars %||% character(),
    log_par = log_par,
    pd_par = pd_par,
    bayes = bayes
  )
  jaba.ir::ir_validate(ir)
  prog <- torch_program(ir, map = tr$map %||% list())
  prog$meta$sr_adaptive <- tr$sr_adaptive
  prog
}
