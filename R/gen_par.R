# 外層參數：未受限尺度的參數向量 par、自然支撐的界限 lower／upper，與把 par 拆回各變數自然尺度值的 unpack()。
# 轉換的種類照 ir$layer$transform：identity、log、logit、simplex、ordered、pd；|> fix() 的遮罩在 map。
# 轉換本身用 lumos 的 bijector。torch 的小建構子（dt64、tt、tl）也放這裡，全套件共用。

`%||%` <- function(x, y) if (is.null(x)) y else x
dt64 <- function() torch_float64()
# 一律 $clone()：R torch 的 torch_tensor(<矩陣>) 有一維是 1 時借用 R 的記憶體，暫存被回收後張量變成垃圾值
tt <- function(x) torch_tensor(x, dtype = dt64())$clone()
tl <- function(x) torch_tensor(as.integer(x), dtype = torch_long())$clone()

# IR → 外層參數規格：par、lower、upper、bayes、unpack、entries，與 meta$ir
gen_program <- function(ir, map = list()) {
  tr_plan <- ir$layer$transform %||% list()
  fixed <- names(tr_plan)
  bayes <- isTRUE(ir$layer$bayes)
  par_vec <- numeric(0)
  par_names <- character(0)
  entries <- list()
  const_vals <- numeric(0)
  add_const <- function(x) {
    if (length(x) == 0L) return(integer(0))
    const_vals <<- c(const_vals, x)
    length(const_vals) - length(x) + seq_along(x)
  }
  add_par <- function(v, x) {
    pos <- length(par_vec) + seq_along(x)
    par_vec <<- c(par_vec, x)
    par_names <<- c(par_names, rep(v, length(x)))
    pos
  }
  for (v in fixed) {
    kind <- tr_plan[[v]]$kind
    info <- tr_plan[[v]]$info
    val0 <- ir$values[[v]]
    dims <- ir$vars[[v]]$dims %||% length(val0)
    n_tot <- length(val0)
    fm <- map[[v]]
    if (kind %in% c("identity", "log", "logit")) {
      est_idx <- as.integer(info$idx)
      raw_th <- value_tr[[kind]]$forward(val0, info, v)
      if (is.null(fm)) {
        pos <- add_par(v, raw_th)
        e <- list(kind = kind, n_tot = n_tot, dims = dims, est_idx = est_idx, free_pos_t = tl(pos), unique_pos = pos,
          unique_pos_t = tl(pos), free_elem_idx = est_idx)
      } else {
        # |> fix() 的 factor 遮罩：NA 是固定值，相同的水準綁成一個參數（Jacobian 只算一次）
        sel <- !is.na(fm)
        lev <- as.integer(factor(fm[sel]))
        n_free <- if (length(lev) > 0L) max(lev) else 0L
        first <- vapply(seq_len(n_free), \(k) which(sel)[which(lev == k)[1L]], integer(1))
        pos <- add_par(v, raw_th[first])
        fix_local <- which(!sel)
        fix_c <- add_const(as.numeric(val0)[est_idx[fix_local]])
        e <- list(kind = kind, n_tot = n_tot, dims = dims, est_idx = est_idx, sel = sel, unique_pos = pos,
          free_pos_t = if (any(sel)) tl(pos[lev]), unique_pos_t = if (n_free > 0L) tl(pos),
          fix_const_t = if (length(fix_c) > 0L) tl(fix_c), ord_t = tl(order(c(which(sel), fix_local))),
          free_elem_idx = est_idx[first])
      }
      rem <- setdiff(seq_len(n_tot), est_idx)
      if (length(rem) > 0L) {
        e$rem_const_t <- tl(add_const(as.numeric(val0)[rem]))
        e$rem_ord_t <- tl(order(c(est_idx, rem)))
      }
      entries[[v]] <- e
    } else if (kind %in% c("simplex", "pd", "ordered")) {
      if (!is.null(fm)) {
        if (!all(is.na(fm))) {
          stop("jaba.torch: partial elementwise `fix()` on `", v, "` (", kind,
            " constraint) is not supported; fix the entire variable or parameterize elementwise", call. = FALSE)
        }
        entries[[v]] <- list(kind = "fixed_const", n_tot = n_tot, dims = dims, const_t = tl(add_const(as.numeric(val0))))
        next
      }
      pos <- add_par(v, value_tr[[kind]]$forward(val0, info, v))
      # 每一塊在這個變數的參數裡佔的位置，與塊的元素在變數裡的位置
      n_th <- switch(kind, simplex = lengths(info$blocks) - 1L, ordered = lengths(info$blocks),
        pd = vapply(info$blocks, \(b) length(b$lt), integer(1)))
      out_pos <- unlist(if (kind == "pd") lapply(info$blocks, `[[`, "pos") else info$blocks)
      rem <- if (kind == "ordered") setdiff(seq_len(n_tot), out_pos) else integer(0)
      rem_c <- add_const(as.numeric(val0)[rem])
      ends <- cumsum(n_th)
      entries[[v]] <- list(kind = kind, positive = isTRUE(info$positive), n_tot = n_tot, dims = dims, blocks = info$blocks,
        blk_slices = lapply(seq_along(n_th), \(i) tl(ends[i] - n_th[i] + seq_len(n_th[i]))),
        out_ord_t = tl(order(c(out_pos, rem))), rem_const_t = if (length(rem_c) > 0L) tl(rem_c), free_pos_t = tl(pos))
    } else {
      stop("jaba.torch: unsupported transform kind `", kind, "` on `", v, "`", call. = FALSE)
    }
  }
  names(par_vec) <- par_names
  bounds <- gen_bounds(ir, entries, length(par_vec))
  list(par = par_vec, lower = stats::setNames(bounds$lower, par_names), upper = stats::setNames(bounds$upper, par_names),
    bayes = bayes, entries = entries,
    unpack = gen_unpack(fixed, entries, if (length(const_vals) > 0L) tt(const_vals), bayes),
    meta = list(ir = ir, map = map))
}

# identity 尺度的自由參數的自然支撐（正值分配、dbeta、dunif、T(L, U)）：界限往內縮 1e-8
gen_bounds <- function(ir, entries, n_par) {
  lower <- rep(-Inf, n_par)
  upper <- rep(Inf, n_par)
  empty <- function(z) is.null(z) || (is.symbol(z) && !nzchar(as.character(z)))
  for (v in names(entries)) {
    e <- entries[[v]]
    if (!identical(e$kind, "identity")) next
    for (ii in seq_along(e$unique_pos)) {
      p <- e$unique_pos[ii]
      g <- ir$def[[v]][e$free_elem_idx[ii]]
      if (is.null(g) || is.na(g) || !isTRUE(ir$row_stoch[g])) next
      dk <- ir$row_decl[g]
      d <- ir$decls[[dk]]
      r <- g - ir$gid0[dk]
      env <- list2env(c(ir$inputs, ir$values), parent = baseenv())
      if (ncol(d$grid) > 0L && r >= 1L && r <= nrow(d$grid)) {
        for (ax in seq_len(ncol(d$grid))) env[[colnames(d$grid)[ax]]] <- as.integer(d$grid[r, ax])
      }
      num <- function(z) tryCatch(as.numeric(eval(z, env))[1L], error = function(err) NA_real_)
      if (d$dist %in% c(positive_dists, "dbeta")) lower[p] <- max(lower[p], 1e-8)
      if (identical(d$dist, "dbeta")) upper[p] <- min(upper[p], 1 - 1e-8)
      if (identical(d$dist, "dunif")) {
        da <- ir_dist_args(d)
        lo <- num(da$min)
        hi <- num(da$max)
        if (is.finite(lo) && is.finite(hi) && hi > lo) {
          lower[p] <- max(lower[p], lo + 1e-8 * (hi - lo))
          upper[p] <- min(upper[p], hi - 1e-8 * (hi - lo))
        }
      }
      if (isTRUE(d$truncated)) {
        va <- as.list(d$rhs)
        lo <- if (empty(va[["lower_"]])) NA_real_ else num(va[["lower_"]])
        hi <- if (empty(va[["upper_"]])) NA_real_ else num(va[["upper_"]])
        if (is.finite(lo)) lower[p] <- max(lower[p], lo + 1e-8)
        if (is.finite(hi)) upper[p] <- min(upper[p], hi - 1e-8)
      }
    }
  }
  list(lower = lower, upper = upper)
}

# 外層參數向量 p_t（未受限尺度）→ 各變數的值（自然尺度，行優先攤平）與 bayes 時的 log|Jacobian|。
# 工廠函數：回傳的閉包只帶 fixed、entries、const_t、bayes，不帶 IR
gen_unpack <- function(fixed, entries, const_t, bayes) {
  force(fixed)
  force(entries)
  force(const_t)
  force(bayes)
  # 逐元素的轉換：回傳值與 log|Jacobian|
  scalar_tr <- function(kind, th) {
    if (kind == "log") return(list(x = torch::torch_exp(th), jac = torch::torch_sum(th)))
    if (kind == "logit") return(lumos::lumos_bijector_unit(th))
    list(x = th, jac = NULL)
  }
  function(p_t) {
    ph <- list()
    jac_t <- if (bayes) tt(0) else NULL
    add_jac <- function(j) if (bayes && !is.null(j)) jac_t <<- jac_t + j
    for (v in fixed) {
      e <- entries[[v]]
      if (e$kind == "fixed_const") {
        ph[[v]] <- const_t$index_select(1L, e$const_t)
      } else if (e$kind %in% c("identity", "log", "logit")) {
        if (is.null(e$sel)) {
          res <- scalar_tr(e$kind, p_t$index_select(1L, e$free_pos_t))
          vals <- res$x
          add_jac(res$jac)
        } else {
          parts <- list()
          if (any(e$sel)) {
            parts <- list(scalar_tr(e$kind, p_t$index_select(1L, e$free_pos_t))$x)
            add_jac(scalar_tr(e$kind, p_t$index_select(1L, e$unique_pos_t))$jac)
          }
          if (!is.null(e$fix_const_t)) parts <- c(parts, list(const_t$index_select(1L, e$fix_const_t)))
          vals <- (if (length(parts) == 1L) parts[[1L]] else torch::torch_cat(parts, dim = 1L))$index_select(1L, e$ord_t)
        }
        ph[[v]] <- if (is.null(e$rem_const_t)) vals else {
          torch::torch_cat(list(vals, const_t$index_select(1L, e$rem_const_t)), dim = 1L)$index_select(1L, e$rem_ord_t)
        }
      } else {
        th_all <- p_t$index_select(1L, e$free_pos_t)
        parts <- lapply(seq_along(e$blocks), function(b) {
          th <- th_all$index_select(1L, e$blk_slices[[b]])
          if (e$kind == "simplex") {
            res <- lumos::lumos_bijector_simplex(th)
          } else if (e$kind == "pd") {
            bi <- e$blocks[[b]]
            res <- lumos::lumos_bijector_pd(th, bi$p, bi$lt, bi$dg)
          } else {
            # ordered：第一個元素自由（positive 時取 exp），其餘是正的增量的累加
            m <- th$numel()
            first <- th$narrow(1L, 1L, 1L)
            res <- list(x = if (e$positive) torch::torch_exp(first) else first, jac = if (e$positive) torch::torch_sum(first))
            if (m > 1L) {
              rest <- th$narrow(1L, 2L, m - 1L)
              res$x <- torch::torch_cumsum(torch::torch_cat(list(res$x, torch::torch_exp(rest)), dim = 1L), dim = 1L)
              res$jac <- if (is.null(res$jac)) torch::torch_sum(rest) else res$jac + torch::torch_sum(rest)
            }
          }
          add_jac(res$jac)
          res$x
        })
        if (!is.null(e$rem_const_t)) parts <- c(parts, list(const_t$index_select(1L, e$rem_const_t)))
        ph[[v]] <- torch::torch_cat(parts, dim = 1L)$index_select(1L, e$out_ord_t)
      }
    }
    list(ph = ph, jac_t = jac_t)
  }
}
