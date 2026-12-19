# M0: 純 torch 編譯層（IR -> torch_program，完全不經過 RTMB::MakeADFun）
# 產出通用的 {par, fn, gr, he, report, scores, env} 目標物件契約。

# 將 IR 變數張量（column-major 扁平或原始形狀）包裝成支援 R 多維與切片索引的輕量容器
jtp_arr <- function(t, dims, t_long = NULL, rec = NULL, vname = NULL) {
  structure(list(t = t, dims = as.integer(dims), t_long = t_long, rec = rec, vname = vname), class = "jtp_arr")
}

jtp_record <- function(x, out, flat_t) {
  rec <- x$rec
  if (!is.null(rec)) {
    rec$n <- rec$n + 1L
    rec$entries[[rec$n]] <- list(val = out, flat = flat_t$reshape(out$shape), vname = x$vname, step = rec$cur_step)
  }
  out
}

# 標記多列迴圈（n_loop > 1）內的「每列長度 K 切片」（如 k01[1:2]、cut[1:3]），避免與一般 1D 向量混淆
jtp_rowvec <- function(x, n_loop) {
  t <- as_jtp_t(x)
  if (n_loop > 1L && t$ndim == 1L && t$numel() > 1L) {
    return(structure(list(t = t, n_loop = as.integer(n_loop)), class = "jtp_rowvec"))
  }
  t
}

# 每列一個純量的分配：敘述的每個引數都是長度 n_r 的列向量，純量引數展開成 n_r 列不改變結果
jtp_row_scalar_dists <- c("dbern", "dbern_logit", "dbern_probit", "dbern_cloglog", "dbin", "dbin_logit", "dbin_probit",
  "dbin_cloglog", "dpois", "dpois_log", "dnorm", "dlnorm", "dlogis")

as_jtp_t <- function(x) {
  if (inherits(x, "jtp_arr")) {
    if (!is.null(x$rec)) {
      # Louis 錄製中，純量的 laplace() 變數（例如 INLA 慣例移進 ψ 的 gam）直接用名字取值：展開成每列一份並記成取值，
      # 逐列梯度才拿得到。以前一律標成 bare，Louis 整個放棄、默默退回 AD 批次 Hessian（TE116）。
      # 只在每列一個純量的隨機敘述裡展開：矩陣形狀的敘述（例如 dtppcm 的 cut）展開成 n_r 會廣播錯
      rec <- x$rec
      sp <- rec$cur_sp
      if (x$t$numel() == 1L && !is.null(sp) && identical(sp$type, "stoch") && sp$dist %in% jtp_row_scalar_dists &&
          rec$cur_step > 0L && !is.null(rec$step_qu[[rec$cur_step]])) {
        n_r <- rec$step_qu[[rec$cur_step]]$numel()
        return(jtp_record(x, x$t$reshape(c(-1L))$expand(n_r), tl(1L)$expand(n_r)))
      }
      rec$bare <- TRUE
    }
    return(x$t)
  }
  if (inherits(x, "jtp_rowvec")) return(x$t)
  if (is_t(x)) return(x)
  tt(as.numeric(x))
}

jtp_to_long_t <- function(v) {
  if (inherits(v, "jtp_arr")) {
    if (!is.null(v$t_long)) return(v$t_long)
    return(v$t$to(dtype = torch::torch_long()))
  }
  if (inherits(v, "jtp_rowvec")) v <- v$t
  if (is_t(v)) {
    if (v$dtype == torch::torch_long()) v else v$to(dtype = torch::torch_long())
  } else {
    tl(as.integer(v))
  }
}

# 第一級優化（TE85）：x[a:b] 這種連續區段（含整段 1:n，向量化敘述的迴圈索引）不轉 long 張量、不做 index_select：
# 整段直接回傳，部分區段用 narrow（view，不複製）。只在不需要記錄（x$rec 為 NULL）時走這條
jtp_range <- function(v) {
  if (!is.numeric(v) || length(v) < 2L || !is.null(dim(v))) return(NULL)
  a <- v[[1L]]
  b <- v[[length(v)]]
  if (!is.finite(a) || !is.finite(b) || b - a + 1 != length(v) || is.unsorted(v, strictly = TRUE)) return(NULL)
  c(as.integer(a), as.integer(b))
}
jtp_range_take <- function(flat, r) {
  n <- flat$size(1L)
  if (r[1L] == 1L && r[2L] == n) return(flat)
  if (r[1L] < 1L || r[2L] > n) return(NULL)
  flat$narrow(1L, r[1L], r[2L] - r[1L] + 1L)
}

# 編譯期明確標註哪些軸含迴圈變數（loop_axes），消除 N <= K 或 N == Km1 時的長度猜測歧義
jtp_slice <- function(x, idx_list, loop_axes, n_loop) {
  if (!inherits(x, "jtp_arr")) {
    return(do.call(`[`, c(list(x), idx_list)))
  }
  dims <- x$dims
  m_ax <- length(idx_list)
  if (m_ax == 1L) {
    if (is.null(x$rec)) {
      r <- jtp_range(idx_list[[1L]])
      if (!is.null(r)) {
        if (length(dims) == 1L && r[1L] == 1L && r[2L] == dims[1L]) return(x)
        out <- jtp_range_take(x$t$reshape(c(-1L)), r)
        if (!is.null(out)) return(out)
      }
    }
    idx_t <- jtp_to_long_t(idx_list[[1L]])$reshape(c(-1L))
    return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, idx_t), idx_t))
  }
  stride <- as.integer(c(1L, cumprod(dims[-length(dims)])))
  col_ts <- lapply(seq_len(m_ax), \(ax) {
    ix <- idx_list[[ax]]
    if (is.null(ix)) return(tl(seq_len(dims[ax])))
    jtp_to_long_t(ix)$reshape(c(-1L))
  })
  lens <- vapply(col_ts, \(ct) ct$numel(), integer(1))
  is_slice_ax <- (!loop_axes) & (lens > 1L)

  if (!any(is_slice_ax)) {
    flat_t <- col_ts[[1L]]
    for (ax in seq.int(2L, m_ax)) {
      flat_t <- flat_t + (col_ts[[ax]] - 1L) * stride[ax]
    }
    return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, flat_t), flat_t))
  }

  if (m_ax == 3L && is_slice_ax[1L] && is_slice_ax[2L] && !is_slice_ax[3L]) {
    k1 <- lens[1L]
    k2 <- lens[2L]
    n_b <- lens[3L]
    flat_t <- (col_ts[[1L]]$view(c(1L, k1, 1L)) +
      (col_ts[[2L]]$view(c(1L, 1L, k2)) - 1L) * stride[2L] +
      (col_ts[[3L]]$view(c(n_b, 1L, 1L)) - 1L) * stride[3L])$reshape(c(-1L))
    return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, flat_t)$view(c(n_b, k1, k2)), flat_t))
  }

  if (is_slice_ax[m_ax] && !any(is_slice_ax[-m_ax])) {
    n_row <- max(lens[-m_ax])
    base_flat <- col_ts[[1L]]
    if (m_ax > 2L) {
      for (ax in seq.int(2L, m_ax - 1L)) {
        base_flat <- base_flat + (col_ts[[ax]] - 1L) * stride[ax]
      }
    }
    if (base_flat$numel() == 1L && n_row > 1L) base_flat <- base_flat$expand(n_row)
    flat_t <- (base_flat$unsqueeze(2L) + (col_ts[[m_ax]]$unsqueeze(1L) - 1L) * stride[m_ax])$reshape(c(-1L))
    return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, flat_t)$view(c(max(1L, base_flat$numel()), lens[m_ax])), flat_t))
  }

  n_row <- max(c(1L, lens[!is_slice_ax]))
  base_flat <- tl(1L)
  for (ax in which(!is_slice_ax)) {
    base_flat <- base_flat + (col_ts[[ax]] - 1L) * stride[ax]
  }
  if (base_flat$numel() == 1L && n_row > 1L) base_flat <- base_flat$expand(n_row)
  sl_axes <- which(is_slice_ax)
  cur <- base_flat
  out_dims <- cur$numel()
  for (ax in sl_axes) {
    m_k <- lens[ax]
    cur <- (cur$unsqueeze(2L) + (col_ts[[ax]]$unsqueeze(1L) - 1L) * stride[ax])$reshape(c(-1L))
    out_dims <- c(out_dims, m_k)
  }
  jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, cur)$view(out_dims), cur)
}

#' @export
`[.jtp_arr` <- function(x, i, j, ...) {
  dims <- x$dims
  n_call <- nargs() - 1L
  if (n_call == 0L) {
    if (!is.null(x$rec)) x$rec$bare <- TRUE
    return(x$t)
  }
  if (n_call == 1L) {
    if (missing(i)) {
      if (!is.null(x$rec)) x$rec$bare <- TRUE
      return(x$t)
    }
    if (inherits(i, "jtp_cbind") || is.matrix(i)) {
      cols <- if (inherits(i, "jtp_cbind")) {
        unclass(i)
      } else {
        lapply(seq_len(ncol(i)), \(ax) unlist(i[, ax], use.names = FALSE))
      }
      stride <- as.integer(c(1L, cumprod(dims[-length(dims)])))
      col_ts <- lapply(cols, \(v) jtp_to_long_t(v)$reshape(c(-1L)))
      lens <- vapply(col_ts, \(ct) ct$numel(), integer(1))
      m_ax <- length(col_ts)
      if (m_ax == 3L && lens[1L] > 1L && lens[2L] > 1L && lens[3L] > max(lens[1L], lens[2L])) {
        k1 <- lens[1L]
        k2 <- lens[2L]
        n_b <- lens[3L]
        flat_t <- (col_ts[[1L]]$view(c(1L, k1, 1L)) +
          (col_ts[[2L]]$view(c(1L, 1L, k2)) - 1L) * stride[2L] +
          (col_ts[[3L]]$view(c(n_b, 1L, 1L)) - 1L) * stride[3L])$reshape(c(-1L))
        return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, flat_t)$view(c(n_b, k1, k2)), flat_t))
      }
      if (m_ax >= 2L && lens[m_ax] > 1L) {
        head_lens <- lens[-m_ax]
        n_row <- max(head_lens)
        if (n_row > 1L && n_row != lens[m_ax] && all(head_lens == n_row | head_lens == 1L)) {
          base_flat <- col_ts[[1L]]
          if (m_ax > 2L) {
            for (ax in seq.int(2L, m_ax - 1L)) {
              base_flat <- base_flat + (col_ts[[ax]] - 1L) * stride[ax]
            }
          }
          flat_t <- (base_flat$unsqueeze(2L) + (col_ts[[m_ax]]$unsqueeze(1L) - 1L) * stride[m_ax])$reshape(c(-1L))
          return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, flat_t)$view(c(n_row, lens[m_ax])), flat_t))
        }
      }
      flat_t <- col_ts[[1L]]
      if (length(col_ts) > 1L) {
        for (ax in seq_along(col_ts)[-1L]) {
          flat_t <- flat_t + (col_ts[[ax]] - 1L) * stride[ax]
        }
      }
      return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, flat_t), flat_t))
    }
    if (is.null(x$rec)) {
      r <- jtp_range(i)
      if (!is.null(r)) {
        # 一維整段：回傳 x 本身，保留編譯期快取的 long 版本（當索引用時不必再轉型）
        if (length(dims) == 1L && r[1L] == 1L && r[2L] == dims[1L]) return(x)
        out <- jtp_range_take(x$t$reshape(c(-1L)), r)
        if (!is.null(out)) return(out)
      }
    }
    idx_t <- jtp_to_long_t(i)
    if (idx_t$ndim == 0L) idx_t <- idx_t$unsqueeze(1L)
    if (length(dims) == 1L) {
      return(jtp_record(x, x$t$index_select(1L, idx_t), idx_t))
    }
    return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, idx_t), idx_t))
  }

  mc <- match.call(expand.dots = FALSE)
  raw_dots <- as.list(mc$`...`)
  m_tot <- 2L + length(raw_dots)
  if (m_tot != length(dims)) {
    stop(sprintf("jaba.torch: incorrect number of dimensions (%d given for %dD array)", m_tot, length(dims)),
      call. = FALSE)
  }
  eval_env <- parent.frame()
  idx_vecs <- vector("list", m_tot)
  idx_vecs[[1L]] <- if (missing(i)) seq_len(dims[1L]) else i
  idx_vecs[[2L]] <- if (missing(j)) seq_len(dims[2L]) else j
  for (d_k in seq_along(raw_dots)) {
    ek <- raw_dots[[d_k]]
    if (is.symbol(ek) && !nzchar(as.character(ek))) {
      idx_vecs[[2L + d_k]] <- seq_len(dims[2L + d_k])
    } else {
      idx_vecs[[2L + d_k]] <- eval(ek, eval_env)
    }
  }
  idx_ts <- lapply(idx_vecs, \(v) jtp_to_long_t(v)$reshape(c(-1L)))
  lens <- vapply(idx_ts, \(ct) ct$numel(), integer(1))
  stride <- as.integer(c(1L, cumprod(dims[-length(dims)])))
  if (all(lens == 1L)) {
    flat_t <- idx_ts[[1L]]
    for (ax in seq.int(2L, m_tot)) {
      flat_t <- flat_t + (idx_ts[[ax]] - 1L) * stride[ax]
    }
    return(jtp_record(x, x$t$reshape(c(-1L))$index_select(1L, flat_t)$squeeze(1L), flat_t))
  }
  rev_shape <- rev(lens)
  flat_grid <- tl(1L)$view(rep(1L, m_tot))
  for (ax in seq_len(m_tot)) {
    sh_ax <- rep(1L, m_tot)
    sh_ax[m_tot - ax + 1L] <- lens[ax]
    term <- ((idx_ts[[ax]] - 1L) * stride[ax])$view(sh_ax)
    flat_grid <- flat_grid + term
  }
  out <- x$t$reshape(c(-1L))$index_select(1L, flat_grid$reshape(c(-1L)))$view(rev_shape)
  out <- out$permute(rev(seq_len(m_tot)))$contiguous()
  keep_dims <- lens[lens > 1L]
  res <- if (length(keep_dims) == 1L) out$reshape(c(keep_dims)) else out$view(keep_dims)
  if (!is.null(x$rec)) {
    flat_perm <- flat_grid$permute(rev(seq_len(m_tot)))$contiguous()
    jtp_record(x, res, flat_perm)
  } else {
    res
  }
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

        # est_idx 對應到 fm 的位置；unique_pos_t 只含唯一自由參數（防止綁定參數重複計入 Jacobian）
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
        ord_vec <- c(if (any(sel)) which(sel) else integer(0), fix_local)
        entries[[v]] <- list(kind = kind, n_tot = n_tot, dims = dims, est_idx = est_idx,
          sel = sel, free_pos = free_map_pos, unique_pos = pos,
          free_pos_t = if (any(sel)) tl(free_map_pos) else NULL,
          unique_pos_t = if (n_free > 0L) tl(pos) else NULL,
          fix_local = fix_local, fix_const_idx = fix_c_idx,
          fix_const_t = if (length(fix_c_idx) > 0L) tl(fix_c_idx) else NULL,
          ord_t = if (length(ord_vec) > 0L) tl(order(ord_vec)) else NULL,
          free_elem_idx = if (n_free > 0L) {
            vapply(seq_len(n_free), \(k) est_idx[which(sel)[which(lev == k)[1L]]], integer(1))
          } else {
            integer(0)
          },
          all_raw = as.numeric(val0))
      }
      if (is.null(fm)) {
        entries[[v]]$unique_pos <- entries[[v]]$free_pos
        entries[[v]]$unique_pos_t <- entries[[v]]$free_pos_t
        entries[[v]]$free_elem_idx <- est_idx
      }
      rem <- setdiff(seq_len(n_tot), est_idx)
      if (length(rem) > 0L) {
        c_start <- length(const_vals) + 1L
        const_vals <- c(const_vals, as.numeric(val0)[rem])
        rem_c_idx <- seq.int(c_start, length(const_vals))
        entries[[v]]$rem_idx <- rem
        entries[[v]]$rem_const_idx <- rem_c_idx
        entries[[v]]$rem_const_t <- tl(rem_c_idx)
        entries[[v]]$rem_ord_t <- tl(order(c(est_idx, rem)))
      } else {
        entries[[v]]$rem_idx <- integer(0)
      }
    } else if (kind %in% c("simplex", "pd", "ordered")) {
      fm <- map[[v]]
      if (!is.null(fm)) {
        if (all(is.na(fm))) {
          c_start <- length(const_vals) + 1L
          const_vals <- c(const_vals, as.numeric(val0))
          c_idx <- seq.int(c_start, length(const_vals))
          entries[[v]] <- list(kind = "fixed_const", n_tot = n_tot, dims = dims,
            const_t = tl(c_idx), val0 = as.numeric(val0), free_pos = integer(0))
          next
        }
        stop("jaba.torch: partial elementwise `fix()` on `", v, "` (", kind,
          " constraint) is not supported; fix the entire variable or parameterize elementwise", call. = FALSE)
      }
      if (kind == "simplex") {
        raw_th <- value_tr$simplex$forward(val0, info, v)
        pos <- length(par_vec) + seq_along(raw_th)
        par_vec <- c(par_vec, raw_th)
        par_names <- c(par_names, rep(v, length(raw_th)))
        blk_slices <- list()
        off_b <- 0L
        out_pos_b <- integer(0)
        for (bi_k in seq_along(info$blocks)) {
          blk <- info$blocks[[bi_k]]
          n_th <- length(blk) - 1L
          blk_slices[[bi_k]] <- tl(off_b + seq_len(n_th))
          out_pos_b <- c(out_pos_b, blk)
          off_b <- off_b + n_th
        }
        entries[[v]] <- list(kind = "simplex", n_tot = n_tot, dims = dims,
          blocks = info$blocks, blk_slices = blk_slices, out_ord_t = tl(order(out_pos_b)),
          free_pos = pos, free_pos_t = tl(pos), val0 = as.numeric(val0))
      } else if (kind == "ordered") {
        raw_th <- value_tr$ordered$forward(val0, info, v)
        pos <- length(par_vec) + seq_along(raw_th)
        par_vec <- c(par_vec, raw_th)
        par_names <- c(par_names, rep(v, length(raw_th)))
        blk_slices <- list()
        off_b <- 0L
        out_pos_b <- integer(0)
        for (bi_k in seq_along(info$blocks)) {
          blk <- info$blocks[[bi_k]]
          n_th <- length(blk)
          blk_slices[[bi_k]] <- tl(off_b + seq_len(n_th))
          out_pos_b <- c(out_pos_b, blk)
          off_b <- off_b + n_th
        }
        rem_ord <- setdiff(seq_len(n_tot), out_pos_b)
        rem_c_idx <- if (length(rem_ord) > 0L) {
          c_start <- length(const_vals) + 1L
          const_vals <- c(const_vals, as.numeric(val0)[rem_ord])
          seq.int(c_start, length(const_vals))
        } else {
          integer(0)
        }
        entries[[v]] <- list(kind = "ordered", positive = isTRUE(info$positive), n_tot = n_tot, dims = dims,
          blocks = info$blocks, blk_slices = blk_slices,
          out_ord_t = tl(order(c(out_pos_b, rem_ord))),
          rem_const_t = if (length(rem_c_idx) > 0L) tl(rem_c_idx) else NULL,
          free_pos = pos, free_pos_t = tl(pos), val0 = as.numeric(val0))
      } else {
        raw_th <- value_tr$pd$forward(val0, info, v)
        pos <- length(par_vec) + seq_along(raw_th)
        par_vec <- c(par_vec, raw_th)
        par_names <- c(par_names, rep(v, length(raw_th)))
        blk_slices <- list()
        off_b <- 0L
        out_pos_b <- integer(0)
        for (bi_k in seq_along(info$blocks)) {
          bi <- info$blocks[[bi_k]]
          n_th <- length(bi$lt)
          blk_slices[[bi_k]] <- tl(off_b + seq_len(n_th))
          out_pos_b <- c(out_pos_b, bi$pos)
          off_b <- off_b + n_th
        }
        entries[[v]] <- list(kind = "pd", n_tot = n_tot, dims = dims,
          blocks = info$blocks, blk_slices = blk_slices, out_ord_t = tl(order(out_pos_b)),
          free_pos = pos, free_pos_t = tl(pos), val0 = as.numeric(val0))
      }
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
      if (e$kind == "fixed_const") {
        ph[[v]] <- const_t$index_select(1L, e$const_t)
      } else if (e$kind %in% c("identity", "log", "logit")) {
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
          parts <- list()
          if (any(e$sel)) {
            th_free <- p_t$index_select(1L, e$free_pos_t)
            th_uniq <- p_t$index_select(1L, e$unique_pos_t)
            if (e$kind == "log") {
              vals_free <- torch::torch_exp(th_free)
              if (bayes) jac_t <- jac_t + torch::torch_sum(th_uniq)
            } else if (e$kind == "logit") {
              vals_free <- t_logit_constrain(th_free)$x
              if (bayes) jac_t <- jac_t + t_logit_constrain(th_uniq)$jac
            } else {
              vals_free <- th_free
            }
            parts <- c(parts, list(vals_free))
          }
          if (length(e$fix_local) > 0L) {
            c_fix <- const_t$index_select(1L, e$fix_const_t)
            parts <- c(parts, list(c_fix))
          }
          vals <- if (length(parts) == 1L) {
            parts[[1L]]$index_select(1L, e$ord_t)
          } else {
            torch::torch_cat(parts, dim = 1L)$index_select(1L, e$ord_t)
          }
        }
        if (length(e$rem_idx) > 0L) {
          c_rem <- const_t$index_select(1L, e$rem_const_t)
          full <- torch::torch_cat(list(vals, c_rem), dim = 1L)$index_select(1L, e$rem_ord_t)
        } else {
          full <- vals
        }
        ph[[v]] <- full
      } else if (e$kind == "simplex") {
        th_all <- p_t$index_select(1L, e$free_pos_t)
        if (length(e$blocks) == 1L && length(e$blocks[[1L]]) == e$n_tot &&
            identical(as.integer(e$blocks[[1L]]), seq_len(e$n_tot))) {
          res <- t_simplex_constrain(th_all)
          ph[[v]] <- res$x
          if (bayes) jac_t <- jac_t + res$jac
        } else {
          out_parts <- vector("list", length(e$blocks))
          for (bi_k in seq_along(e$blocks)) {
            th_b <- th_all$index_select(1L, e$blk_slices[[bi_k]])
            res <- t_simplex_constrain(th_b)
            out_parts[[bi_k]] <- res$x
            if (bayes) jac_t <- jac_t + res$jac
          }
          ph[[v]] <- torch::torch_cat(out_parts, dim = 1L)$index_select(1L, e$out_ord_t)
        }
      } else if (e$kind == "ordered") {
        th_all <- p_t$index_select(1L, e$free_pos_t)
        out_parts <- vector("list", length(e$blocks))
        is_pos_o <- isTRUE(e$positive)
        for (bi_k in seq_along(e$blocks)) {
          th_b <- th_all$index_select(1L, e$blk_slices[[bi_k]])
          m_b <- th_b$numel()
          first_raw <- th_b$narrow(1L, 1L, 1L)
          first_val <- if (is_pos_o) torch::torch_exp(first_raw) else first_raw
          if (is_pos_o && bayes) jac_t <- jac_t + torch::torch_sum(first_raw)
          if (m_b <= 1L) {
            out_parts[[bi_k]] <- first_val
          } else {
            rest_b <- th_b$narrow(1L, 2L, m_b - 1L)
            out_parts[[bi_k]] <- torch::torch_cumsum(
              torch::torch_cat(list(first_val, torch::torch_exp(rest_b)), dim = 1L),
              dim = 1L
            )
            if (bayes) jac_t <- jac_t + torch::torch_sum(rest_b)
          }
        }
        if (!is.null(e$rem_const_t)) {
          out_parts <- c(out_parts, list(const_t$index_select(1L, e$rem_const_t)))
        }
        ph[[v]] <- torch::torch_cat(out_parts, dim = 1L)$index_select(1L, e$out_ord_t)
      } else if (e$kind == "pd") {
        th_all <- p_t$index_select(1L, e$free_pos_t)
        out_parts <- vector("list", length(e$blocks))
        for (bi_k in seq_along(e$blocks)) {
          bi <- e$blocks[[bi_k]]
          th_b <- th_all$index_select(1L, e$blk_slices[[bi_k]])
          res <- t_pd_cholesky_constrain(th_b, bi$p, bi$lt, bi$dg)
          out_parts[[bi_k]] <- res$x
          if (bayes) jac_t <- jac_t + res$jac
        }
        ph[[v]] <- torch::torch_cat(out_parts, dim = 1L)$index_select(1L, e$out_ord_t)
      }
    }
    list(ph = ph, jac_t = jac_t)
  }

  par_list <- function(p = par_vec) {
    if (is.null(names(p)) && length(p) == length(par_vec)) {
      names(p) <- names(par_vec)
    }
    out <- list()
    for (v in fixed) {
      e <- entries[[v]]
      th <- unname(as.numeric(p[names(p) == v]))
      if (e$kind == "fixed_const") {
        x <- e$val0
      } else if (e$kind %in% c("identity", "log", "logit")) {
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

  # 每個自由參數的自然支撐界限（identity 尺度的 half_normal / T(L, U) / uniform(a, b) / dhalfflat）
  lower_vec <- rep(-Inf, length(par_vec))
  upper_vec <- rep(Inf, length(par_vec))
  for (v in fixed) {
    e <- entries[[v]]
    if (!identical(e$kind, "identity") || length(e$unique_pos) == 0L) next
    elem_idx <- e$free_elem_idx
    pos_u <- e$unique_pos
    for (ii in seq_along(pos_u)) {
      el <- elem_idx[ii]
      g <- ir$def[[v]][el]
      if (is.null(g) || is.na(g) || !isTRUE(ir$row_stoch[g])) next
      dk <- ir$row_decl[g]
      d_row <- ir$decls[[dk]]
      r_local <- g - ir$gid0[dk]
      env_b <- list2env(c(ir$inputs, ir$values), parent = baseenv())
      if (ncol(d_row$grid) > 0L && r_local >= 1L && r_local <= nrow(d_row$grid)) {
        for (ax in seq_len(ncol(d_row$grid))) {
          env_b[[colnames(d_row$grid)[ax]]] <- as.integer(d_row$grid[r_local, ax])
        }
      }
      if (d_row$dist %in% c(positive_dists, "dbeta")) {
        lower_vec[pos_u[ii]] <- max(lower_vec[pos_u[ii]], 1e-8)
      }
      if (identical(d_row$dist, "dbeta")) {
        upper_vec[pos_u[ii]] <- min(upper_vec[pos_u[ii]], 1 - 1e-8)
      }
      if (identical(d_row$dist, "dunif")) {
        da <- ir_dist_args(d_row)
        lo_u <- tryCatch(as.numeric(eval(da$min, env_b))[1L], error = function(e) NA_real_)
        hi_u <- tryCatch(as.numeric(eval(da$max, env_b))[1L], error = function(e) NA_real_)
        if (is.finite(lo_u) && is.finite(hi_u) && hi_u > lo_u) {
          w_u <- hi_u - lo_u
          lower_vec[pos_u[ii]] <- max(lower_vec[pos_u[ii]], lo_u + 1e-8 * w_u)
          upper_vec[pos_u[ii]] <- min(upper_vec[pos_u[ii]], hi_u - 1e-8 * w_u)
        }
      }
      if (isTRUE(d_row$truncated)) {
        va <- as.list(d_row$rhs)
        lo_e <- va[["lower_"]]
        hi_e <- va[["upper_"]]
        if (!is.null(lo_e) && !(is.symbol(lo_e) && !nzchar(as.character(lo_e)))) {
          lo_t <- tryCatch(as.numeric(eval(lo_e, env_b))[1L], error = function(e) NA_real_)
          if (is.finite(lo_t)) lower_vec[pos_u[ii]] <- max(lower_vec[pos_u[ii]], lo_t + 1e-8)
        }
        if (!is.null(hi_e) && !(is.symbol(hi_e) && !nzchar(as.character(hi_e)))) {
          hi_t <- tryCatch(as.numeric(eval(hi_e, env_b))[1L], error = function(e) NA_real_)
          if (is.finite(hi_t)) upper_vec[pos_u[ii]] <- min(upper_vec[pos_u[ii]], hi_t - 1e-8)
        }
      }
    }
  }
  names(lower_vec) <- par_names
  names(upper_vec) <- par_names

  list(par = par_vec, lower = lower_vec, upper = upper_vec, bayes = bayes, fixed = fixed, entries = entries,
    unpack = unpack, par_list = par_list)
}

# 逐列評估截斷分配對數密度 log p(x) - log(F(hi) - F(lo))，對所有不支援微分的情形立即 fail-fast
torch_eval_trunc_lp <- function(dist_name, x_val, arg_vals, lo_val, hi_val, dists) {
  if (identical(dist_name, "dnorm")) {
    return(lumos::td_norm_trunc(x_val, arg_vals$mean, arg_vals$sd, lo_val, hi_val))
  }
  lp_base <- do.call(dists[[dist_name]], c(list(x_val), arg_vals))
  in_bounds <- (x_val >= lo_val) & (x_val <= hi_val) & (hi_val > lo_val)

  if (identical(dist_name, "dlnorm")) {
    lo_pos <- lo_val > ts(0)
    lo_log <- torch::torch_where(lo_pos, torch::torch_log(torch::torch_where(lo_pos, lo_val, ts(1))), ts(-Inf))
    hi_pos <- hi_val > ts(0)
    hi_fin <- torch::torch_isfinite(hi_val)
    hi_log <- torch::torch_where((!hi_fin) & hi_pos, ts(Inf),
      torch::torch_where(hi_pos, torch::torch_log(torch::torch_where(hi_pos & hi_fin, hi_val, ts(1))), ts(-Inf)))
    log_mass <- lumos::td_log_ndtr_diff_safe(lo_log, hi_log, arg_vals$meanlog, arg_vals$sdlog)
    return(torch::torch_where(in_bounds & (x_val > ts(0)), lp_base - log_mass, ts(-Inf)))
  }

  if (dist_name %in% c("dexp", "dpc_sd")) {
    rt <- if (identical(dist_name, "dexp")) arg_vals$rate else (-torch::torch_log(arg_vals$alpha) / arg_vals$u)
    a <- torch::torch_maximum(lo_val, ts(0))
    b <- hi_val
    b_fin <- torch::torch_isfinite(b)
    ok_ab <- b > a
    b_safe <- torch::torch_where(b_fin & ok_ab, b, a + ts(1))
    log_mass_fin <- -rt * a + lumos::td_log1mexp(-rt * (b_safe - a))
    log_mass <- torch::torch_where(torch::torch_isposinf(b), -rt * a, log_mass_fin)
    return(torch::torch_where(in_bounds & (x_val >= a) & ok_ab, lp_base - log_mass, ts(-Inf)))
  }

  if (identical(dist_name, "dlogis")) {
    loc <- arg_vals$location
    sc <- arg_vals$scale
    lo_inf <- torch::torch_isneginf(lo_val)
    hi_inf <- torch::torch_isposinf(hi_val)
    both_inf <- lo_inf & hi_inf
    only_lo <- (!lo_inf) & hi_inf
    only_hi <- lo_inf & (!hi_inf)
    both_fin <- (!lo_inf) & (!hi_inf)
    lo_s <- torch::torch_where(lo_inf, loc$detach(), lo_val)
    hi_s <- torch::torch_where(hi_inf, loc$detach() + ts(1), hi_val)
    l_hi <- -torch::nnf_softplus(-(hi_s - loc) / sc)
    l_lo <- -torch::nnf_softplus(-(lo_s - loc) / sc)
    diff_l <- torch::torch_where(both_fin & (hi_s > lo_s), l_lo - l_hi, ts(-1))
    lm_fin <- l_hi + lumos::td_log1mexp(diff_l)
    lm_only_lo <- -torch::nnf_softplus((lo_s - loc) / sc)
    lm_only_hi <- l_hi
    log_mass <- torch::torch_where(both_inf, ts(0),
      torch::torch_where(only_lo, lm_only_lo, torch::torch_where(only_hi, lm_only_hi, lm_fin)))
    return(torch::torch_where(in_bounds, lp_base - log_mass, ts(-Inf)))
  }

  if (identical(dist_name, "dweib")) {
    sh <- arg_vals$shape
    sc <- arg_vals$scale
    a <- torch::torch_maximum(lo_val, ts(0))
    b <- hi_val
    ok_ab <- b > a
    a_pos <- a > ts(0)
    a_safe <- torch::torch_where(a_pos, a, sc$detach())
    ua <- torch::torch_where(a_pos, (a_safe / sc)^sh, ts(0))
    b_fin <- torch::torch_isfinite(b)
    b_safe <- torch::torch_where(b_fin & ok_ab, b, a + sc$detach())
    ub <- (b_safe / sc)^sh
    diff_u <- torch::torch_where(b_fin & ok_ab, ua - ub, ts(-1))
    log_mass <- torch::torch_where(torch::torch_isposinf(b), -ua, -ua + lumos::td_log1mexp(diff_u))
    return(torch::torch_where(in_bounds & (x_val >= a) & ok_ab, lp_base - log_mass, ts(-Inf)))
  }

  if (identical(dist_name, "dunif")) {
    a <- torch::torch_maximum(lo_val, arg_vals$min)
    b <- torch::torch_minimum(hi_val, arg_vals$max)
    ok_ab <- b > a
    b_safe <- torch::torch_where(ok_ab, b, a + ts(1))
    return(torch::torch_where((x_val >= a) & (x_val <= b) & ok_ab, -torch::torch_log(b_safe - a), ts(-Inf)))
  }

  if (dist_name %in% c("dflat", "dhalfflat")) {
    a <- if (identical(dist_name, "dhalfflat")) torch::torch_maximum(lo_val, ts(0)) else lo_val
    return(torch::torch_where((x_val >= a) & (x_val <= hi_val) & (hi_val > a), x_val * ts(0), ts(-Inf)))
  }

  has_grad <- function(t) is_t(t) && isTRUE(t$requires_grad)
  to_num <- function(t) as.numeric(t$detach()$to(device = "cpu"))

  if (identical(dist_name, "dt")) {
    if (!has_grad(arg_vals$mu) && !has_grad(lo_val) && !has_grad(hi_val)) {
      mu_n <- to_num(arg_vals$mu)
      lo_n <- to_num(lo_val)
      hi_n <- to_num(hi_val)
      if ((all(lo_n == mu_n) && all(is.infinite(hi_n) & hi_n > 0)) ||
          (all(hi_n == mu_n) && all(is.infinite(lo_n) & lo_n < 0))) {
        return(torch::torch_where(in_bounds, lp_base + ts(log(2)), ts(-Inf)))
      }
      if (!has_grad(arg_vals$df) && !has_grad(arg_vals$sigma)) {
        df_n <- to_num(arg_vals$df)
        sg_n <- to_num(arg_vals$sigma)
        mass <- stats::pt((hi_n - mu_n) / sg_n, df = df_n) - stats::pt((lo_n - mu_n) / sg_n, df = df_n)
        if (any(!is.finite(mass) | mass <= 0)) {
          stop("jaba.torch: truncated `student_t` interval has zero probability mass", call. = FALSE)
        }
        return(torch::torch_where(in_bounds, lp_base - tt(log(mass)), ts(-Inf)))
      }
    }
    stop("jaba.torch: asymmetric truncation on `student_t` with unknown distribution parameters is not differentiable in libtorch",
      call. = FALSE)
  }

  if (dist_name %in% c("dgamma", "dinvgamma", "dbeta")) {
    any_g <- any(vapply(arg_vals, has_grad, logical(1))) || has_grad(lo_val) || has_grad(hi_val)
    if (!any_g) {
      lo_n <- to_num(lo_val)
      hi_n <- to_num(hi_val)
      mass <- if (identical(dist_name, "dgamma")) {
        stats::pgamma(hi_n, shape = to_num(arg_vals$shape), scale = to_num(arg_vals$scale)) -
          stats::pgamma(lo_n, shape = to_num(arg_vals$shape), scale = to_num(arg_vals$scale))
      } else if (identical(dist_name, "dinvgamma")) {
        sh_n <- to_num(arg_vals$shape)
        rt_n <- to_num(arg_vals$rate)
        # X ~ InvGamma(shape, rate=rt) => 1/X ~ Gamma(shape, scale = rt) (since d_invgamma uses sc = 1/rt, lp has -sc/x)
        sc_ig <- 1 / rt_n
        p_inv <- function(q) ifelse(q <= 0, 0, ifelse(is.infinite(q), 1, stats::pgamma(1 / q, shape = sh_n, rate = sc_ig, lower.tail = FALSE)))
        p_inv(hi_n) - p_inv(lo_n)
      } else {
        stats::pbeta(hi_n, shape1 = to_num(arg_vals$shape1), shape2 = to_num(arg_vals$shape2)) -
          stats::pbeta(lo_n, shape1 = to_num(arg_vals$shape1), shape2 = to_num(arg_vals$shape2))
      }
      if (any(!is.finite(mass) | mass <= 0)) {
        stop("jaba.torch: truncated `", dist_name, "` interval has zero probability mass", call. = FALSE)
      }
      return(torch::torch_where(in_bounds, lp_base - tt(log(mass)), ts(-Inf)))
    }
    stop("jaba.torch: truncation on `", dist_name, "` with unknown distribution parameters is not differentiable in libtorch",
      call. = FALSE)
  }

  stop("jaba.torch: truncation is not supported for distribution `", dist_name, "`", call. = FALSE)
}

# 把單一宣告編譯成純 torch 向量化求值步驟（不經由 RTMB）
# 有潛在變數的宣告 d 裡，哪些列算進單位的聯合密度。資料變數只算有觀測的列，加上缺失元素自己的先驗那一列
# （部分缺失的共變量：缺失元素是潛在變數，lat_rows 是它們的列，不是觀測列）
unit_obj_rows <- function(ir, d, in_lat, lat_rows) {
  if (identical(d$type, "stoch") && isTRUE(ir$vars[[d$target]]$data) && !identical(d$dist, "dinterval")) {
    in_lat & (ir$row_obs | seq_along(in_lat) %in% lat_rows)
  } else {
    in_lat
  }
}

# 不屬於任何單位的步驟。宣告整個不碰潛在變數的照舊。宣告只有部分列碰潛在變數時（例如共變量有觀測到的人），
# 其餘的列也放這裡，連同它們用到的決定性變數。block_k：有潛在變數的宣告
outer_prog_steps <- function(ir, block_k, in_lat, need_det_outer = ir$layer$need_det, skip = integer(0)) {
  row_obj_eff <- ir$layer$row_in_obj
  for (dk_i in seq_along(ir$decls)) {
    if (identical(ir$decls[[dk_i]]$dist, "dinterval")) {
      rr <- ir_decl_rows(ir, dk_i)
      row_obj_eff[rr] <- row_obj_eff[rr] | ir$row_obs[rr]
    }
  }
  rest <- row_obj_eff & !in_lat & ir$row_stoch
  has_rest <- any(rest[unlist(lapply(block_k, \(k) ir_decl_rows(ir, k)), use.names = FALSE)])
  ks <- setdiff(if (has_rest) ir$order else ir$order[!ir$order %in% block_k], skip)
  Filter(Negate(is.null), lapply(ks, \(k) {
    if (k %in% block_k) {
      torch_prog_compile_decl(ir$decls[[k]], ir, k, rest, ir$layer$need_det & !in_lat)
    } else {
      torch_prog_compile_decl(ir$decls[[k]], ir, k, row_obj_eff, need_det_outer)
    }
  }))
}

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

  n_loop <- nrow(grid)

  vectorize_expr_torch <- function(e, sub, is_lhs = FALSE) {
    if (is.name(e)) {
      nm <- as.character(e)
      if (nm %in% names(sub)) return(sub[[nm]])
      if (!is_lhs && n_loop > 1L && nm %in% names(ir$vars)) {
        vd <- ir$vars[[nm]]$dims
        if (length(vd) == 1L && vd[1L] > 1L) {
          return(call("jtp_rowvec", e, n_loop))
        }
      }
      return(e)
    }
    if (!is.call(e)) return(e)
    if (identical(e[[1L]], as.name("["))) {
      var <- e[[2L]]
      raw_idx <- as.list(e)[-(1:2)]
      loop_axes <- vapply(raw_idx, \(ix) {
        !(is.symbol(ix) && !nzchar(as.character(ix))) &&
          length(sub) > 0L && any(all.vars(ix) %in% names(sub))
      }, logical(1))
      has_loop <- any(loop_axes)
      idx <- lapply(raw_idx, \(ix) {
        if (is.symbol(ix) && !nzchar(as.character(ix))) return(NULL)
        vectorize_expr_torch(ix, sub, is_lhs = TRUE)
      })
      if (!has_loop) {
        idx_clean <- lapply(raw_idx, \(ix) {
          if (is.symbol(ix) && !nzchar(as.character(ix))) return(quote(expr = ))
          vectorize_expr_torch(ix, sub, is_lhs = TRUE)
        })
        br_call <- as.call(c(list(as.name("["), var), idx_clean))
        if (!is_lhs && n_loop > 1L && length(raw_idx) == 1L) {
          return(call("jtp_rowvec", br_call, n_loop))
        }
        return(br_call)
      }
      if (length(idx) == 1L) return(as.call(list(as.name("["), var, idx[[1L]])))
      return(call("jtp_slice", var, as.call(c(list(as.name("list")), idx)), loop_axes, n_loop))
    }
    as.call(c(list(e[[1L]]), lapply(as.list(e)[-1L], vectorize_expr_torch, sub = sub, is_lhs = is_lhs)))
  }

  prep_expr <- function(e, is_lhs = FALSE) {
    e <- expand_ranges(e, const_env)
    vectorize_expr_torch(e, sub, is_lhs = is_lhs)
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
        if (anyNA(cval) || anyNA(cuts)) {
          stop("jaba.torch: dinterval() censoring indicator and cutpoints must not contain NA where `",
            y_var, "` is missing", call. = FALSE)
        }
        lo[r] <- if (cval == 0) -Inf else cuts[cval]
        hi[r] <- if (cval >= length(cuts)) Inf else cuts[cval + 1L]
      }
    }
    na_pos <- which(is_na)
    if (length(na_pos) == 0L) return(NULL)
    if (anyNA(c(lo[na_pos], hi[na_pos]))) {
      stop("jaba.torch: dinterval() censoring bounds resolved to NA for `", y_var, "`", call. = FALSE)
    }

    sub_y <- stats::setNames(as.list(t_expr)[-(1:2)], vapply(y_idx, as.character, character(1L)))
    sub_na <- if (ncol(grid) > 0L) {
      stats::setNames(lapply(seq_len(ncol(grid)), \(j) as.integer(grid[na_pos, j])), colnames(grid))
    } else {
      list()
    }
    n_na <- length(na_pos)
    vec_na <- function(e) {
      if (is.name(e)) {
        nm <- as.character(e)
        if (nm %in% names(sub_na)) return(sub_na[[nm]])
        return(e)
      }
      if (!is.call(e)) return(e)
      if (identical(e[[1L]], as.name("["))) {
        var <- e[[2L]]
        raw_idx <- as.list(e)[-(1:2)]
        loop_axes <- vapply(raw_idx, \(ix) {
          !(is.symbol(ix) && !nzchar(as.character(ix))) &&
            length(sub_na) > 0L && any(all.vars(ix) %in% names(sub_na))
        }, logical(1))
        idx <- lapply(raw_idx, \(ix) {
          if (is.symbol(ix) && !nzchar(as.character(ix))) return(NULL)
          vec_na(ix)
        })
        if (!any(loop_axes)) {
          idx_clean <- lapply(raw_idx, \(ix) if (is.symbol(ix) && !nzchar(as.character(ix))) quote(expr = ) else vec_na(ix))
          return(as.call(c(list(as.name("["), var), idx_clean)))
        }
        if (length(idx) == 1L) return(as.call(list(as.name("["), var, idx[[1L]])))
        return(call("jtp_slice", var, as.call(c(list(as.name("list")), idx)), loop_axes, n_na))
      }
      as.call(c(list(e[[1L]]), lapply(as.list(e)[-1L], vec_na)))
    }
    y_args_raw <- ir_dist_args(dy)
    y_args_v <- lapply(y_args_raw, \(ae) {
      ae_sub <- do.call(substitute, list(ae, sub_y))
      vec_na(expand_ranges(ae_sub, const_env))
    })
    lo_na <- lo[na_pos]
    hi_na <- hi[na_pos]
    lo_log_na <- ifelse(lo_na <= 0, -Inf, log(pmax(lo_na, 1e-300)))
    hi_log_na <- ifelse(is.infinite(hi_na) & hi_na > 0, Inf, ifelse(hi_na <= 0, -Inf, log(pmax(hi_na, 1e-300))))
    return(list(
      type = "censor", target = d$target, y_dist = dy$dist, y_args = y_args_v,
      lo = lo_na, hi = hi_na,
      lo_t = tt(lo_na), hi_t = tt(hi_na),
      lo_log_t = tt(lo_log_na), hi_log_t = tt(hi_log_na),
      is_left = is.infinite(lo_na), is_right = is.infinite(hi_na),
      is_left_t = torch::torch_tensor(is.infinite(lo_na), dtype = torch::torch_bool())$clone(),
      is_right_t = torch::torch_tensor(is.infinite(hi_na), dtype = torch::torch_bool())$clone(),
      na_pos = na_pos, na_pos_t = tl(na_pos), n_active = nrow(grid), trunc_add = 0
    ))
  }

  # stoch 宣告
  lhs_v <- prep_expr(d$lhs, is_lhs = TRUE)
  args_raw <- ir_dist_args(d)
  args_v <- lapply(args_raw, prep_expr)

  # 處理 link 改寫 -> 優先用數值穩定的 log-scale 密度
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

  # 截斷規範（在求值階段逐列計算 -log(F(hi) - F(lo))，不再靜默遺漏正規化常數）
  trunc_spec <- NULL
  if (isTRUE(d$truncated)) {
    rhs_list <- as.list(d$rhs)
    lo_raw <- rhs_list[["lower_"]]
    hi_raw <- rhs_list[["upper_"]]
    is_empty_sym <- function(z) is.null(z) || (is.symbol(z) && !nzchar(as.character(z)))
    lo_expr <- if (is_empty_sym(lo_raw)) -Inf else prep_expr(lo_raw)
    hi_expr <- if (is_empty_sym(hi_raw)) Inf else prep_expr(hi_raw)
    trunc_spec <- list(lo = lo_expr, hi = hi_expr)
  }

  list(type = "stoch", target = d$target, dist = dist_name,
    lhs = lhs_v, args = args_v, trunc = trunc_spec, trunc_add = 0, n_active = length(active))
}

# 編譯期把資料與常數轉為 float64 jtp_arr（整數同時快取 torch_long 以省去每步轉型）
torch_prog_static_env <- function(ir) {
  make_static_arr <- function(val, dims) {
    num <- as.numeric(val)
    is_int_like <- is.integer(val) || (length(num) > 0L && all(is.finite(num) & num == floor(num) & abs(num) <= .Machine$integer.max))
    t_l <- if (is_int_like) tl(as.integer(num)) else NULL
    jtp_arr(tt(num), dims, t_long = t_l)
  }
  static_env <- list()
  for (nm in names(ir$inputs)) {
    val <- ir$inputs[[nm]]
    if (is.numeric(val) || is.logical(val)) {
      dims <- if (length(dim(val)) > 1L) dim(val) else length(val)
      static_env[[nm]] <- make_static_arr(val, dims)
    }
  }
  for (nm in names(ir$vars)) {
    if (isTRUE(ir$vars[[nm]]$data) && !nm %in% names(static_env)) {
      val <- ir$values[[nm]]
      dims <- ir$vars[[nm]]$dims %||% length(val)
      static_env[[nm]] <- make_static_arr(val, dims)
    }
  }
  static_env
}

# R 廣播規則（嚴格區分 jtp_rowvec 與一般 1D 向量，對不匹配的 1D 向量直接報錯而非靜默外積）
t_bcast <- function(a, b) {
  a_rv <- inherits(a, "jtp_rowvec")
  b_rv <- inherits(b, "jtp_rowvec")
  at <- as_jtp_t(a)
  bt <- as_jtp_t(b)
  if (a_rv && b_rv) {
    na <- at$numel()
    nb <- bt$numel()
    if (na > 1L && nb > 1L && na != nb) {
      stop(sprintf("jaba.torch: incompatible slice lengths (%d vs %d) in binary operation", na, nb), call. = FALSE)
    }
    return(list(at, bt, rowvec_n = a$n_loop))
  }
  if (a_rv && !b_rv) {
    k <- at$numel()
    if (bt$ndim <= 1L) {
      nb <- bt$numel()
      if (nb > 1L && nb != a$n_loop) {
        stop(sprintf("jaba.torch: incompatible vector length (%d vs loop length %d)", nb, a$n_loop), call. = FALSE)
      }
      if (nb == 1L) return(list(at, bt, rowvec_n = a$n_loop))
      return(list(at$unsqueeze(1L), bt$reshape(c(nb, 1L))))
    }
    return(list(at$unsqueeze(1L), bt))
  }
  if (!a_rv && b_rv) {
    k <- bt$numel()
    if (at$ndim <= 1L) {
      na <- at$numel()
      if (na > 1L && na != b$n_loop) {
        stop(sprintf("jaba.torch: incompatible vector length (%d vs loop length %d)", na, b$n_loop), call. = FALSE)
      }
      if (na == 1L) return(list(at, bt, rowvec_n = b$n_loop))
      return(list(at$reshape(c(na, 1L)), bt$unsqueeze(1L)))
    }
    return(list(at, bt$unsqueeze(1L)))
  }

  da <- at$ndim
  db <- bt$ndim
  if (da == 2L && db == 1L) {
    nb <- bt$shape[1L]
    if (nb > 1L && nb == at$shape[1L] && nb != at$shape[2L]) {
      bt <- bt$unsqueeze(2L)
    } else if (nb > 1L && nb == at$shape[1L] && nb == at$shape[2L]) {
      # (N, N) op (N)：R 沿欄循環，長度 N 對齊列
      bt <- bt$unsqueeze(2L)
    } else if (nb > 1L && nb != at$shape[2L]) {
      stop(sprintf("jaba.torch: incompatible 2D/1D shapes (%dx%d vs %d)", at$shape[1L], at$shape[2L], nb), call. = FALSE)
    }
  } else if (da == 1L && db == 2L) {
    na <- at$shape[1L]
    if (na > 1L && na == bt$shape[1L]) {
      at <- at$unsqueeze(2L)
    } else if (na > 1L && na != bt$shape[2L]) {
      stop(sprintf("jaba.torch: incompatible 1D/2D shapes (%d vs %dx%d)", na, bt$shape[1L], bt$shape[2L]), call. = FALSE)
    }
  } else if (da == 1L && db == 1L) {
    na <- at$shape[1L]
    nb <- bt$shape[1L]
    if (na > 1L && nb > 1L && na != nb) {
      stop(sprintf("jaba.torch: incompatible 1D tensor lengths (%d vs %d) in binary operation", na, nb), call. = FALSE)
    }
  }
  list(at, bt)
}

# 純 torch 數學環境（供 torch_program 與 torch_enum_obj 共用）
torch_prog_math_env <- function() {
  bin_op <- function(f) {
    function(a, b) {
      ab <- t_bcast(a, b)
      out <- f(ab[[1L]], ab[[2L]])
      if (!is.null(ab$rowvec_n)) return(jtp_rowvec(out, ab$rowvec_n))
      out
    }
  }
  add_op <- bin_op(function(x, y) x + y)
  sub_op <- bin_op(function(x, y) x - y)
  env <- list2env(list(
    jtp_slice = jtp_slice,
    jtp_rowvec = jtp_rowvec,
    ilogit = function(x) torch::torch_sigmoid(as_jtp_t(x)),
    expit = function(x) torch::torch_sigmoid(as_jtp_t(x)),
    logit = function(p) {
      pt <- torch::torch_clamp(as_jtp_t(p), min = 1e-15, max = 1 - 1e-15)
      torch::torch_log(pt) - torch::torch_log(1 - pt)
    },
    phi = function(x) lumos::t_ndtr(as_jtp_t(x)),
    iprobit = function(x) lumos::t_ndtr(as_jtp_t(x)),
    pnorm = function(q, mean = 0, sd = 1) {
      lumos::t_log_ndtr((as_jtp_t(q) - as_jtp_t(mean)) / as_jtp_t(sd))$exp()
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
    log_mix_k = function(w, ...) {
      wt <- torch::torch_clamp(as_jtp_t(w), min = 1e-15)
      lps <- lapply(list(...), as_jtp_t)
      K <- length(lps)
      if (wt$ndim == 1L) {
        log_w <- torch::torch_log(wt / torch::torch_sum(wt))
        terms <- lapply(seq_len(K), \(k) log_w[k] + lps[[k]])
      } else {
        log_w <- torch::torch_log(wt / torch::torch_sum(wt, dim = 2L, keepdim = TRUE))
        terms <- lapply(seq_len(K), \(k) log_w[, k] + lps[[k]])
      }
      torch::torch_logsumexp(torch::torch_stack(terms, dim = -1L), dim = -1L)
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
      at <- as_jtp_t(a)
      bt <- as_jtp_t(b)
      if (at$ndim == 2L && bt$ndim == 1L) {
        if (bt$shape[1L] != at$shape[2L]) {
          stop(sprintf("jaba.torch: inprod() length mismatch (%dx%d vs %d)", at$shape[1L], at$shape[2L], bt$shape[1L]), call. = FALSE)
        }
        return(torch::torch_sum(at * bt$unsqueeze(1L), dim = -1L))
      }
      if (at$ndim == 1L && bt$ndim == 2L) {
        if (at$shape[1L] != bt$shape[2L]) {
          stop(sprintf("jaba.torch: inprod() length mismatch (%d vs %dx%d)", at$shape[1L], bt$shape[1L], bt$shape[2L]), call. = FALSE)
        }
        return(torch::torch_sum(at$unsqueeze(1L) * bt, dim = -1L))
      }
      if (at$ndim == 1L && bt$ndim == 1L && at$shape[1L] != bt$shape[1L]) {
        stop(sprintf("jaba.torch: inprod() length mismatch (%d vs %d)", at$shape[1L], bt$shape[1L]), call. = FALSE)
      }
      torch::torch_sum(at * bt, dim = -1L)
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
    `+` = function(a, b) if (missing(b)) as_jtp_t(a) else add_op(a, b),
    `-` = function(a, b) if (missing(b)) -as_jtp_t(a) else sub_op(a, b),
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
      if (val$numel() == 1L && sp$n_tot > 1L) {
        val <- val$reshape(c(1L))$expand(sp$n_tot)$contiguous()
      }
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
    lp_c <- if (identical(sp$y_dist, "dnorm")) {
      lumos::td_log_ndtr_diff_safe(sp$lo_t, sp$hi_t, arg_vals$mean, arg_vals$sd)
    } else if (identical(sp$y_dist, "dlnorm")) {
      lumos::td_log_ndtr_diff_safe(sp$lo_log_t, sp$hi_log_t, arg_vals$meanlog, arg_vals$sdlog)
    } else if (identical(sp$y_dist, "dlogis")) {
      loc <- arg_vals$location
      sc <- arg_vals$scale
      lo_s <- torch::torch_where(sp$is_left_t, loc$detach(), sp$lo_t)
      hi_s <- torch::torch_where(sp$is_right_t, loc$detach() + ts(1), sp$hi_t)
      f_hi <- -torch::nnf_softplus(-(hi_s - loc) / sc)
      f_lo <- -torch::nnf_softplus(-(lo_s - loc) / sc)
      lp_r <- -torch::nnf_softplus((lo_s - loc) / sc)
      both_fin <- (!sp$is_left_t) & (!sp$is_right_t) & (hi_s > lo_s)
      diff_l <- torch::torch_where(both_fin, f_lo - f_hi, ts(-1))
      lp_int <- f_hi + lumos::td_log1mexp(diff_l)
      torch::torch_where(sp$is_left_t, f_hi, torch::torch_where(sp$is_right_t, lp_r, lp_int))
    } else if (identical(sp$y_dist, "dexp")) {
      rt <- arg_vals$rate
      lo_s <- torch::torch_where(sp$is_left_t, ts(0), torch::torch_maximum(sp$lo_t, ts(0)))
      hi_s <- torch::torch_where(sp$is_right_t, lo_s + ts(1), torch::torch_maximum(sp$hi_t, ts(0)))
      ok_hi <- hi_s > ts(0)
      hi_pos <- torch::torch_where(ok_hi, hi_s, ts(1))
      f_hi <- torch::torch_where(ok_hi, lumos::td_log1mexp(-rt * hi_pos), ts(-Inf))
      lp_r <- -rt * lo_s
      both_fin <- (!sp$is_left_t) & (!sp$is_right_t) & (hi_s > lo_s)
      diff_e <- torch::torch_where(both_fin, -rt * (hi_s - lo_s), ts(-1))
      lp_int <- -rt * lo_s + lumos::td_log1mexp(diff_e)
      torch::torch_where(sp$is_left_t, f_hi, torch::torch_where(sp$is_right_t, lp_r, lp_int))
    } else if (identical(sp$y_dist, "dweib")) {
      sh <- arg_vals$shape
      sc <- arg_vals$scale
      lo_s <- torch::torch_where(sp$is_left_t, ts(0), torch::torch_maximum(sp$lo_t, ts(0)))
      hi_s <- torch::torch_where(sp$is_right_t, lo_s + sc$detach(), torch::torch_maximum(sp$hi_t, ts(0)))
      lo_pos <- lo_s > ts(0)
      lo_p <- torch::torch_where(lo_pos, lo_s, sc$detach())
      u_lo <- torch::torch_where(lo_pos, (lo_p / sc)^sh, ts(0))
      hi_pos <- hi_s > ts(0)
      hi_p <- torch::torch_where(hi_pos, hi_s, sc$detach())
      u_hi <- torch::torch_where(hi_pos, (hi_p / sc)^sh, ts(0))
      f_hi <- torch::torch_where(hi_pos, lumos::td_log1mexp(-u_hi), ts(-Inf))
      lp_r <- -u_lo
      both_fin <- (!sp$is_left_t) & (!sp$is_right_t) & (hi_s > lo_s)
      diff_w <- torch::torch_where(both_fin, u_lo - u_hi, ts(-1))
      lp_int <- -u_lo + lumos::td_log1mexp(diff_w)
      torch::torch_where(sp$is_left_t, f_hi, torch::torch_where(sp$is_right_t, lp_r, lp_int))
    } else if (identical(sp$y_dist, "dshash")) {
      mu <- arg_vals$mu
      sg <- arg_vals$sigma
      nu <- arg_vals$nu
      ta <- arg_vals$tau
      to_z <- function(x, is_inf, sign_inf) {
        xs <- torch::torch_where(is_inf, mu$detach(), x)
        zs <- torch::torch_sinh(ta * torch::torch_asinh((xs - mu) / sg) - nu)
        torch::torch_where(is_inf, ts(sign_inf * Inf), zs)
      }
      z_lo <- to_z(sp$lo_t, sp$is_left_t, -1)
      z_hi <- to_z(sp$hi_t, sp$is_right_t, 1)
      lumos::td_log_ndtr_diff_safe(z_lo, z_hi, ts(0), ts(1))
    } else {
      stop("torch_program: dinterval() censoring does not support distribution `", sp$y_dist, "` yet", call. = FALSE)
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
  lp <- if (!is.null(sp$trunc)) {
    lo_val <- as_jtp_t(eval(sp$trunc$lo, var_env))
    hi_val <- as_jtp_t(eval(sp$trunc$hi, var_env))
    torch_eval_trunc_lp(sp$dist, x_val, arg_vals, lo_val, hi_val, dists)
  } else {
    do.call(fn_dist, c(list(x_val), arg_vals))
  }
  if (!is.null(sp$n_active)) {
    mv_dists <- c("dmnorm", "dmnorm_rows", "ddirch", "dwish", "dinvwish",
      "dcat", "dcat_sum_one", "dcatlogit", "dcatlogit_cols",
      "dordlogit", "dordlogit_cols", "dordprobit", "dordprobit_cols",
      "dpcm", "dpcm_cols", "dtppcm", "dtppcm_cols")
    expected_n <- if (sp$dist %in% mv_dists) sp$n_active else max(sp$n_active, x_val$numel())
    if (lp$numel() != expected_n) {
      stop(sprintf("jaba.torch: log-density shape mismatch on `%s` (%s): got %d elements, expected %d",
        sp$target %||% "<unknown>", sp$dist, lp$numel(), expected_n), call. = FALSE)
    }
  }
  lp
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
    lower = phi_spec$lower,
    upper = phi_spec$upper,
    map = map,
    bayes = phi_spec$bayes,
    unpack = phi_spec$unpack,
    par_list = phi_spec$par_list,
    eval_total = eval_total,
    meta = list(ir = ir, steps = steps, static_env = static_env,
      math_env = math_env, static_parent = static_parent, dists = dists,
      phi_entries = phi_spec$entries)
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
  env$eval_fn <- eval_fn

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
    lower = prog$lower %||% stats::setNames(rep(-Inf, d), names(par0)),
    upper = prog$upper %||% stats::setNames(rep(Inf, d), names(par0)),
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
    obs_lens <- vapply(obs_lps, \(t) as.integer(t$numel()), integer(1))
    if (length(unique(obs_lens)) == 1L && obs_lens[1L] > 1L) {
      return(Reduce(`+`, obs_lps))
    }
    torch::torch_cat(obs_lps, dim = 1L)
  }

  # 單次反向傳播參數複製（TE46）快速通道：純純量參數之迴歸／GLM／存活模式直接以 [N, d] 張量一次反傳取得全體分數矩陣！
  tr_plan <- ir$layer$transform %||% list()
  obs_steps <- Filter(\(sp) sp$type %in% c("stoch", "censor") && isTRUE(ir$vars[[sp$target]]$data), steps)
  det_steps <- Filter(\(sp) identical(sp$type, "determ"), steps)
  all_scalar_par <- length(prog$par) > 0L &&
    is.null(prog$meta$map_used) &&
    length(prog$meta$map %||% list()) == 0L &&
    all(vapply(names(tr_plan), \(v) {
      (tr_plan[[v]]$kind %in% c("identity", "log", "logit")) &&
        length(ir$values[[v]]) == 1L
    }, logical(1)))
  if (all_scalar_par && length(obs_steps) == 1L && length(det_steps) == 0L) {
    sp1 <- obs_steps[[1L]]
    n_obs1 <- as.integer(sp1$n_active %||% 0L)
    if (n_obs1 > 1L) {
      par_vars <- names(prog$par)
      par_kinds <- vapply(par_vars, \(v) tr_plan[[v]]$kind %||% "identity", character(1))
      fast_scores_try <- function(p = obj$par) {
        p_num <- unname(as.numeric(p))
        d_p <- length(p_num)
        P_rep <- tt(matrix(rep(p_num, each = n_obs1), nrow = n_obs1, ncol = d_p))$requires_grad_(TRUE)
        ve <- new.env(parent = static_parent)
        for (j in seq_len(d_p)) {
          col_j <- P_rep[, j]
          val_j <- switch(par_kinds[j],
            log = torch::torch_exp(col_j),
            logit = torch::torch_sigmoid(col_j),
            col_j
          )
          ve[[par_vars[j]]] <- jtp_arr(val_j, n_obs1)
        }
        lp_v <- torch_prog_eval_step(sp1, ve, dists, ir)
        g_mat <- torch::autograd_grad(torch::torch_sum(lp_v), P_rep)[[1L]]
        out_m <- as.matrix(g_mat$detach()$to(device = "cpu"))
        colnames(out_m) <- make.unique(names(prog$par), sep = "_")
        out_m
      }
      # 編譯期對照總概似梯度驗證一次，百分之百相符才掛載快速通道
      ok_fast <- tryCatch({
        sc0 <- fast_scores_try(prog$par)
        p0_t <- tt(unname(as.numeric(prog$par)))$requires_grad_(TRUE)
        ll0 <- torch::torch_sum(obj$env$unit_ll_t(p0_t))
        g0_ref <- as.numeric(torch::autograd_grad(ll0, p0_t)[[1L]]$to(device = "cpu"))
        is.matrix(sc0) && nrow(sc0) == n_obs1 && max(abs(colSums(sc0) - g0_ref)) < 1e-10
      }, error = function(e) FALSE)
      if (isTRUE(ok_fast)) {
        obj$scores <- fast_scores_try
      }
    }
  }
  obj
}

#' End-to-end pure torch builder from jaba_model() without touching RTMB
#' @noRd
jaba_torch_program <- function(dsl, data, inits = list(), bayes = FALSE, compiled = NULL,
                               coords = NULL, inference = NULL) {
  if (!inherits(dsl, "jaba_dsl")) {
    stop("jaba_torch_program: `dsl` must come from jaba_model()", call. = FALSE)
  }
  user_init_vars <- if (!is.null(compiled)) (compiled$user_init_vars %||% names(inits)) else names(inits)
  if (!is.null(compiled)) {
    tr <- compiled$tr
    ir <- compiled$ir
    data_used <- compiled$data_used
    dat_all <- compiled$dat_all
  } else {
    tr <- jaba.ir::dsl_translate(dsl, data, coords = coords, inference = inference)
    tie_norm <- normalize_tie_inits(inits, tr, caller = "jaba_torch_program")
    inits <- tie_norm$inits
    user_init_vars <- unique(c(user_init_vars, tie_norm$mapped_free))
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
  auto_lat <- tr$latent$auto %||% character()
  explicit_lat <- setdiff(latent_vars, auto_lat)
  auto <- auto_layers(ir, names(data_used), latent = latent_vars, bayes = bayes, assigned = explicit_lat)
  fixed <- auto$fixed
  ordered_par <- tr$ordered %||% list()
  ord_names <- names(ordered_par) %||% character()
  log_par <- auto$log_par %||% character()
  pd_par <- setdiff(auto$pd_par, ord_names)

  roles <- prior_roles(tr$code, fixed)
  scale <- lapply(stats::setNames(fixed, fixed), \(v) {
    if (roles[[v]] %in% c("sd", "prec", "var")) prior_scale(ir, v, data_used)
  })
  ir <- fill_inits(ir, fixed, mult = product_factors(tr$code, names(dat_all)), roles = roles, scale = scale)

  # 為 ordered() 參數自動填入嚴格遞增起始值（若先驗為正值支撐域，則使用正數遞增起點）
  pos_dists_ord <- c("dgamma", "dexp", "dlnorm", "dinvgamma", "dweib", "dchisq", "dpar",
    "dhalfflat", "dpc_sd", "dpc_prec")
  for (v in intersect(ord_names, fixed)) {
    entry <- ordered_par[[v]]
    dims_v <- ir$vars[[v]]$dims
    blks <- if (is.list(entry) && !is.null(entry$blocks)) {
      entry$blocks
    } else {
      jaba.ir::ordered_blocks(dims_v, axis = if (is.list(entry)) entry$axis else NULL)
    }
    is_pos_ord <- FALSE
    for (rr in jaba.ir::ir_var_rows(ir, v)) {
      dd_o <- ir$decls[[ir$row_decl[rr]]]
      if (identical(dd_o$type, "stoch")) {
        if (dd_o$dist %in% pos_dists_ord) { is_pos_ord <- TRUE; break }
        if (isTRUE(dd_o$truncated)) {
          lo_e <- as.list(dd_o$rhs)[["lower_"]]
          if (is.numeric(lo_e) && length(lo_e) == 1L && is.finite(lo_e) && lo_e >= 0) {
            is_pos_ord <- TRUE; break
          }
        }
      }
    }
    x_v <- as.numeric(ir$values[[v]])
    if ((v %in% user_init_vars) && !anyNA(x_v)) next
    need_fill <- FALSE
    for (blk in blks) {
      vals_b <- x_v[blk]
      bad_pos <- is_pos_ord && any(!is.na(vals_b) & vals_b <= 0)
      if (anyNA(vals_b) || bad_pos || (length(vals_b) > 1L && any(diff(vals_b) <= 0))) {
        x_v[blk] <- if (is_pos_ord) {
          seq(0.5, by = 0.5, length.out = length(blk))
        } else {
          seq(-1, 1, length.out = length(blk))
        }
        need_fill <- TRUE
      }
    }
    if (need_fill) {
      ir$values[[v]] <- if (length(dims_v) > 1L) array(x_v, dim = dims_v) else x_v
    }
  }

  has_explicit <- length(explicit_lat) > 0L || length(auto_lat) > 0L
  rnd_vars <- if (has_explicit) {
    unique(c(tr$latent$random, tr$latent$laplace, intersect(auto$random, auto_lat)))
  } else {
    auto$random %||% character()
  }
  sr_vars <- if (has_explicit) {
    unique(c(tr$latent$sr, tr$latent$quadrature, tr$latent$grid, intersect(auto$sr, auto_lat)))
  } else {
    auto$sr %||% character()
  }
  mz_vars <- if (has_explicit) {
    unique(c(tr$latent$marginalize, tr$latent$sum, intersect(auto$marginalize, auto_lat)))
  } else {
    auto$marginalize %||% character()
  }
  ir <- jaba.ir::ir_layer(ir, data_used,
    fixed = fixed,
    random = rnd_vars %||% character(),
    sr = sr_vars %||% character(),
    marginalize = mz_vars %||% character(),
    log_par = log_par,
    pd_par = pd_par,
    ordered_par = ordered_par,
    bayes = bayes
  )
  jaba.ir::ir_validate(ir)
  prog <- torch_program(ir, map = tr$map %||% list())
  prog$meta$map <- tr$map %||% list()
  prog$meta$tr <- tr
  prog$meta$data_used <- data_used
  prog$meta$sr_adaptive <- tr$sr_adaptive
  prog$meta$sr_grid <- tr$sr_grid
  prog$meta$vi <- tr$vi
  prog
}
