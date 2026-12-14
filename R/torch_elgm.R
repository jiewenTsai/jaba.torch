# jaba.torch 任務 Z7（lab/jaba_torch/eng_Z7.md；使用者 TD42、TD43；研究組 audit_Z6 §5–§6）：單一 ELGM 樣板。
# 模式結構當資料傳入：每個區塊（一個單位行，同一分配族）是一組長格式張量，每一列 r 的線性式
#   s_r = c_r + Σ_k G_rk z[unit_r, k]，c_r = cbase_r + Σ_p Xs_rp φ[xidx_p]，G_rk = Gs0_rk + As_rk φ[gidx_rk]
# 常態列是殘差形式（s = 反應 − η；潛在變數的事前列，反應就是 z 自己那一維），其他分配族 s = η。
# 常態的 sd、序位的切點：v_r = v0_r + vs_r φ[vidx_r]。φ = c(外層參數, map 與固定值)（同 D1 的 z）。
# 結構張量由 torch_elgm_build() 從 jaba 模式探測得到（D1 求值器對每個引數求值），並驗證重建的值和求值器相同。
# 計算：內層是閉式的批次 Newton（g = −Σ ll′ G，H = −Σ ll″ G Gᵀ），積分層是 AGHQ（Q = 1 即 Laplace），
# 外層梯度用隱函數技巧，每單位分數用參數複製（TE46）。D1 的 torch_laplace_obj() 不動，當對照答案與退路。

elgm_fams <- c(dnorm = 1L, dbern_logit = 2L, dbin_logit = 3L, dordlogit_cols = 4L)

# Gauss–Hermite（權重 e^{−x²}）：Golub–Welsch
elgm_gh <- function(q) {
  if (q == 1) return(list(x = 0, w = sqrt(pi)))
  i <- seq_len(q - 1)
  jm <- matrix(0, q, q)
  jm[cbind(i, i + 1)] <- sqrt(i / 2)
  jm[cbind(i + 1, i)] <- sqrt(i / 2)
  e <- eigen(jm, symmetric = TRUE)
  o <- order(e$values)
  list(x = e$values[o], w = sqrt(pi) * e$vectors[1, o]^2)
}

# ---- 從 jaba 模式產生樣板的輸入（探測 + 驗證）----
torch_elgm_build <- function(model, par = model$obj$par, max_dim = 8L) {
  fail <- function(why) stop("jaba.torch elgm: ", why, call. = FALSE)
  why <- torch_laplace_why(model)
  if (!is.null(why)) fail(why)
  tmb <- model$obj
  rnd <- model$layers$random
  ul <- unit_labels(model$ir, rnd, character(), model$idx)
  n_unit <- ul$n_unit
  eu <- ul$elem_unit
  if (anyNA(eu) || any(eu > n_unit)) fail("some Laplace elements belong to no unit")
  dims <- tabulate(eu, n_unit)
  if (max(dims) > max_dim) fail(sprintf("a unit has %d Laplace elements (at most %d)", max(dims), max_dim))
  prep <- tryCatch(torch_prepare(model, ul), error = function(e) fail(sub("^jaba\\.torch: ", "", conditionMessage(e))))
  lay <- torch_layout(prep)
  k <- lay$k
  # φ 的排列與 Layer 1 IR 變換（z0 為受限尺度）
  par_names <- names(par)
  n_par <- length(par)
  base <- eng_par_list(tmb, par)
  map <- eng_map(tmb)
  phi_vars <- setdiff(names(base), rnd)
  ir_spec <- torch_ir_phi_spec(phi_vars, tmb, model$ir, par = par, fail = fail)
  phi_pos <- ir_spec$phi_pos
  phi_idx <- ir_spec$phi_idx
  z0 <- ir_spec$z0_tr
  n_phi <- length(z0)
  tail_val <- numeric(0)
  for (v in rnd) {
    pos <- lay$info[[v]]$pos
    miss <- which(is.na(pos))
    if (length(miss) == 0) next
    pos[miss] <- k + length(tail_val) + seq_along(miss)
    tail_val <- c(tail_val, as.numeric(base[[v]])[miss])
    lay$info[[v]]$pos <- pos
  }
  psi_build <- unlist(lapply(rnd, \(v) as.numeric(base[[v]])[model$idx[[v]]]), use.names = FALSE)
  # 單位 × 維度的元素表（0 = 補空）
  d <- max(dims)
  elem_of_unit <- split(seq_len(k), factor(eu, levels = seq_len(n_unit)))
  e_mat <- matrix(0L, n_unit, d)
  for (u in seq_len(n_unit)) e_mat[u, seq_along(elem_of_unit[[u]])] <- elem_of_unit[[u]]
  dim_of_elem <- integer(k)
  dim_of_elem[e_mat[e_mat > 0]] <- col(e_mat)[e_mat > 0]

  shared <- new.env()
  ph_of <- function(zf) {
    zt <- tt(zf)
    lapply(phi_idx, \(ix) zt$index_select(1L, ix))
  }
  psi_of <- function(b) tt(c(b, tail_val))
  # 一個引數的探測函數：f(b, zf) → 每一列的值（R 向量）。包在 with_no_grad() 內避免建立計算圖
  arg_fun <- function(q, rows, expr) {
    ev <- torch_evaluator(prep, lay, shared, q, list(rows))
    function(b, zf) torch::with_no_grad(ev$eval_arg(psi_of(b), ph_of(zf), expr))
  }
  vars_pos <- function(expr) {
    av <- all.vars(expr)
    vs <- intersect(av, phi_vars)
    if (length(prep$det_deps) > 0L) {
      for (dv in intersect(av, names(prep$det_deps))) {
        vs <- union(vs, intersect(prep$det_deps[[dv]], phi_vars))
      }
    }
    sort(unique(unlist(phi_pos[vs], use.names = FALSE)))
  }
  b_dim <- function(kk, val = 1) {
    b <- numeric(k)
    e <- e_mat[, kk]
    b[e[e > 0]] <- val
    b
  }
  # 線性式：c(φ) 仿射於 φ；z 的係數每一列最多依賴一個 φ，而且成比例
  probe_linear <- function(f, cand) {
    b0 <- numeric(k)
    a0 <- f(b0, z0)
    n_r <- length(a0)
    cols <- list()
    offset <- a0
    for (i in cand) {
      zi <- z0
      zi[i] <- zi[i] + 1
      dx <- f(b0, zi) - a0
      if (any(dx != 0)) {
        cols[[as.character(i)]] <- dx
        offset <- offset - dx * z0[i]
      }
    }
    xidx <- as.integer(names(cols))
    x_mat <- if (length(cols)) do.call(cbind, cols) else matrix(0, n_r, 0)
    g0 <- matrix(0, n_r, d)
    a_m <- matrix(0, n_r, d)
    gidx <- matrix(0L, n_r, d)
    for (kk in seq_len(d)) {
      bk <- b_dim(kk)
      ck0 <- f(bk, z0) - a0
      for (i in cand) {
        zi <- z0
        zi[i] <- zi[i] + 1
        dx_i <- cols[[as.character(i)]]
        ai <- if (is.null(dx_i)) a0 else a0 + dx_i
        di <- (f(bk, zi) - ai) - ck0
        nz <- di != 0
        if (any(nz)) {
          if (any(gidx[nz, kk] > 0L)) fail("a latent coefficient depends on more than one parameter")
          a_m[nz, kk] <- di[nz]
          gidx[nz, kk] <- i
        }
      }
      g0[, kk] <- ck0 - ifelse(gidx[, kk] > 0, a_m[, kk] * z0[pmax(gidx[, kk], 1L)], 0)
      if (n_r >= 50000L) gc(FALSE)
    }
    list(offset = offset, x = x_mat, xidx = xidx, g0 = g0, a = a_m, gidx = gidx)
  }
  probe_scale <- function(f, cand) {
    b0 <- numeric(k)
    v0 <- f(b0, z0)
    if (any(f(b_dim(1L, 0.7), z0) != v0)) fail("a scale or cut point depends on the latent variables")
    n_r <- length(v0)
    vs <- numeric(n_r)
    vidx <- integer(n_r)
    for (i in cand) {
      zi <- z0
      zi[i] <- zi[i] + 1
      di <- f(b0, zi) - v0
      nz <- di != 0
      if (any(nz)) {
        if (any(vidx[nz] > 0L)) fail("a scale or cut point depends on more than one parameter")
        vs[nz] <- di[nz]
        vidx[nz] <- i
      }
    }
    list(v0 = v0 - ifelse(vidx > 0, vs * z0[pmax(vidx, 1L)], 0), vs = vs, vidx = vidx)
  }
  # 隨機點上驗證：重建的值和求值器相同
  rand_b <- function() {
    b <- numeric(k)
    b[] <- stats::runif(k, -1, 1)
    b
  }
  verify <- function(f, recon, what) {
    old <- if (exists(".Random.seed", globalenv())) get(".Random.seed", globalenv())
    on.exit(if (!is.null(old)) assign(".Random.seed", old, globalenv()), add = TRUE)
    set.seed(20261208)
    log_z_idx <- which(ir_spec$is_log_z)
    logit_z_idx <- which(ir_spec$is_logit_z %||% FALSE)
    for (t in 1:2) {
      b1 <- rand_b()
      dz <- stats::runif(n_phi, -0.3, 0.3)
      z1 <- z0 + dz
      if (length(log_z_idx) > 0L) z1[log_z_idx] <- z0[log_z_idx] * exp(dz[log_z_idx])
      if (length(logit_z_idx) > 0L) z1[logit_z_idx] <- stats::plogis(stats::qlogis(z0[logit_z_idx]) + dz[logit_z_idx])
      v <- f(b1, z1)
      w <- recon(b1, z1)
      if (any(!is.finite(w)) || max(abs(v - w) / (1 + abs(v))) > 1e-12) {
        fail(sprintf("the %s is not of the template form (max diff %.2g)", what, max(abs(v - w))))
      }
    }
  }
  tdist <- make_t_dist(NULL)
  blocks <- list()
  mvn <- list() # 潛在變數的多變量常態事前（精度區塊，TE91）
  glob_needed <- FALSE
  n_static <- 0L
  n_probe <- 0L
  sub_sel <- function(n_r) {
    if (n_r <= 64L) seq_len(n_r) else unique(c(seq_len(32L), seq.int(n_r - 31L, n_r)))
  }
  subset_pl <- function(pl, idx) {
    out <- list(
      offset = pl$offset[idx],
      x = if (!is.null(pl$x)) pl$x[idx, , drop = FALSE] else NULL,
      xidx = pl$xidx,
      xs_val = if (!is.null(pl$xs_val)) pl$xs_val[idx] else NULL,
      xs_idx = if (!is.null(pl$xs_idx)) pl$xs_idx[idx] else NULL,
      g0 = pl$g0[idx, , drop = FALSE],
      a = pl$a[idx, , drop = FALSE],
      gidx = pl$gidx[idx, , drop = FALSE]
    )
    out
  }
  lin_eval <- function(pl, unit_r, b, zf) {
    zb <- matrix(0, nrow(pl$g0), d)
    for (kk in seq_len(d)) {
      e <- e_mat[unit_r, kk]
      zb[e > 0, kk] <- b[e[e > 0]]
    }
    gm <- pl$g0 + ifelse(pl$gidx > 0, pl$a * zf[pmax(pl$gidx, 1L)], 0)
    x_part <- if (!is.null(pl$xs_val)) {
      ifelse(pl$xs_idx > 0L, pl$xs_val * zf[pmax(pl$xs_idx, 1L)], 0)
    } else if (length(pl$xidx)) {
      as.vector(pl$x %*% zf[pl$xidx])
    } else {
      0
    }
    as.vector(pl$offset + x_part) + rowSums(gm * zb)
  }
  scale_eval <- function(ps, zf) ps$v0 + ifelse(ps$vidx > 0, ps$vs * zf[pmax(ps$vidx, 1L)], 0)
  subset_ps <- function(ps, idx) list(v0 = ps$v0[idx], vs = ps$vs[idx], vidx = ps$vidx[idx])
  for (q in seq_along(prep$lines)) {
    l <- prep$lines[[q]]
    if (l$glob) {
      glob_needed <- TRUE
      next
    }
    rows <- which(l$unit <= n_unit)
    if (length(rows) < l$n) glob_needed <- TRUE
    if (length(rows) == 0) next
    fam_name <- sub("^\\.d_", "", as.character(l$dens[[1]]))
    # 潛在變數的多變量常態事前：不經線性式，當成內層的二次項 ½ rᵀQr − ½ log|Q|（INLA 的高斯場寫法）。
    # cov 寫成 inverse(M)（DSL 的 prec = M）時直接用 Q = M，否則 Q = cov⁻¹；Q 可以是 φ 的任意（非線性）函數，
    # 外層梯度交給 autograd（隱函數路徑），不走閉式 grad_closed（TE91）
    if (fam_name %in% c("dmnorm_rows", "dmnorm")) {
      mc <- match.call(tdist[[fam_name]], l$dens)
      args <- as.list(mc)[-1]
      if (!any(all.vars(args[["x"]]) %in% rnd)) fail("a multivariate normal on data is not in the template")
      for (a_nm in c("mean", "cov")) {
        if (any(all.vars(args[[a_nm]]) %in% rnd)) fail("the mean or covariance of a latent multivariate normal depends on latent variables")
      }
      ev_x <- torch_evaluator(prep, lay, shared, q, list(rows))
      # x 的位置：在 R 裡求值，潛在變數換成它在 ψ 的位置（不經 torch 求值器：x 的取值不是逐列對齊）
      if (length(rows) != l$n) fail("a multivariate normal prior line has rows outside the latent units")
      unit_r <- l$unit[rows]
      env_x <- new.env(parent = prep$ue)
      for (v in rnd) {
        pv <- lay$info[[v]]$pos
        dm <- dim(model$ir$values[[v]])
        assign(v, if (length(dm) >= 2L) array(pv, dm) else pv, envir = env_x)
      }
      own_m <- tryCatch(eval(args[["x"]], env_x), error = function(e) NULL)
      n_r <- length(rows)
      if (!is.matrix(own_m) && length(own_m) %% n_r == 0L) own_m <- matrix(own_m, n_r, byrow = TRUE)
      ok_m <- function(mm) is.matrix(mm) && nrow(mm) == n_r && all(mm == round(mm)) && all(mm >= 1 & mm <= k) &&
        all(eu[mm] == unit_r)
      if (!ok_m(own_m)) fail("cannot place the latent variables of a multivariate normal prior line")
      K <- ncol(own_m)
      od <- matrix(dim_of_elem[own_m], n_r, K)
      cov_e <- args[["cov"]]
      is_prec <- is.call(cov_e) && identical(cov_e[[1L]], as.name("inverse"))
      mvn[[length(mvn) + 1L]] <- list(unit = unit_r, od = od, K = K, mean = args[["mean"]],
        mat = if (is_prec) cov_e[[2L]] else cov_e, is_prec = is_prec, ev = ev_x, line = q)
      next
    }
    if (!fam_name %in% names(elgm_fams)) fail(sprintf("the distribution %s is not in the template", fam_name))
    mc <- match.call(tdist[[fam_name]], l$dens)
    args <- as.list(mc)[-1]
    nms <- names(args) %||% rep("", length(args))
    unit_r <- l$unit[rows]
    x_expr <- args[["x"]]
    is_prior <- any(all.vars(x_expr) %in% rnd)
    blk <- list(fam = elgm_fams[[fam_name]], fam_name = fam_name, unit = unit_r, n = length(rows), line = q)
    if (is_prior) {
      if (fam_name != "dnorm") fail("a latent variable has a distribution other than normal")
      lx <- ir_lower_x(x_expr, q, rows, prep, lay, TRUE, unit_r, eu, dim_of_elem)
      if (!is.null(lx)) {
        own_dim <- lx$own_dim
        y <- lx$y
      } else {
        fx <- arg_fun(q, rows, x_expr)
        own <- fx(seq_len(k), z0)
        if (any(own != round(own)) || any(eu[own] != unit_r)) fail("cannot place the latent variables of a prior line")
        own_dim <- dim_of_elem[own]
        y <- numeric(length(rows))
      }
    } else {
      lx <- ir_lower_x(x_expr, q, rows, prep, lay, FALSE, unit_r, eu, dim_of_elem)
      if (!is.null(lx)) {
        y <- lx$y
      } else {
        fx <- arg_fun(q, rows, x_expr)
        y <- fx(numeric(k), z0)
      }
    }
    eta_expr <- if (fam_name == "dnorm") args[["mean"]] else args[["eta"]]
    if (is.null(eta_expr)) fail("missing linear predictor")
    pl <- ir_lower_linear(eta_expr, q, rows, prep, lay, phi_pos, dim_of_elem, d)
    if (!is.null(pl)) {
      n_static <- n_static + 1L
      si <- sub_sel(length(rows))
      pl_sub <- subset_pl(pl, si)
      f_sub <- arg_fun(q, rows[si], eta_expr)
      verify(f_sub, \(b, zf) lin_eval(pl_sub, unit_r[si], b, zf), "linear predictor")
    } else {
      n_probe <- n_probe + 1L
      f_eta <- arg_fun(q, rows, eta_expr)
      pl <- probe_linear(f_eta, vars_pos(eta_expr))
      verify(f_eta, \(b, zf) lin_eval(pl, unit_r, b, zf), "linear predictor")
    }
    if (fam_name == "dnorm") {
      sd_expr <- args[["sd"]]
      ps <- ir_lower_scale(sd_expr, q, rows, prep, lay, phi_pos, dim_of_elem, d)
      if (!is.null(ps)) {
        si <- sub_sel(length(rows))
        ps_sub <- subset_ps(ps, si)
        f_sd_sub <- arg_fun(q, rows[si], sd_expr)
        verify(f_sd_sub, \(b, zf) scale_eval(ps_sub, zf), "standard deviation")
      } else {
        f_sd <- arg_fun(q, rows, sd_expr)
        ps <- probe_scale(f_sd, vars_pos(sd_expr))
        verify(f_sd, \(b, zf) scale_eval(ps, zf), "standard deviation")
      }
      own_m <- matrix(0, length(rows), d)
      if (is_prior) own_m[cbind(seq_along(rows), own_dim)] <- 1
      blk$cbase <- y - pl$offset
      if (!is.null(pl$xs_val)) {
        blk$xs_val <- -pl$xs_val
        blk$xs_idx <- pl$xs_idx
      } else {
        blk$xs <- -pl$x
      }
      blk$gs0 <- own_m - pl$g0
      blk$as <- -pl$a
      blk$sd <- ps
    } else {
      blk$cbase <- pl$offset
      if (!is.null(pl$xs_val)) {
        blk$xs_val <- pl$xs_val
        blk$xs_idx <- pl$xs_idx
      } else {
        blk$xs <- pl$x
      }
      blk$gs0 <- pl$g0
      blk$as <- pl$a
    }
    blk$xidx <- pl$xidx
    blk$gidx <- pl$gidx
    # 每列最多只依賴一個 φ 時壓成稀疏 1D (xs_val, xs_idx)，避免常駐稠密 [n_r, n_x]
    if (is.null(blk$xs_val) && length(pl$xidx) > 0L) {
      nz_x <- blk$xs != 0
      rc_x <- rowSums(nz_x)
      if (all(rc_x <= 1L)) {
        xs_val <- numeric(length(unit_r))
        xs_idx <- integer(length(unit_r))
        has_x <- rc_x == 1L
        if (any(has_x)) {
          jj <- max.col(nz_x[has_x, , drop = FALSE], ties.method = "first")
          xs_val[has_x] <- blk$xs[cbind(which(has_x), jj)]
          xs_idx[has_x] <- pl$xidx[jj]
        }
        blk$xs_val <- xs_val
        blk$xs_idx <- xs_idx
        blk$xs <- NULL
      }
    }
    blk$y <- y
    if (fam_name == "dbin_logit") {
      fs <- arg_fun(q, rows, args[["size"]])
      size <- fs(numeric(k), z0)
      blk$trials <- size
      blk$lc <- lchoose(size, y)
    }
    if (fam_name == "dbern_logit" && !is.null(args[["size"]])) {
      fs <- arg_fun(q, rows, args[["size"]])
      if (any(fs(numeric(k), z0) != 1)) fail("dbern_logit with size other than 1")
    }
    if (fam_name == "dordlogit_cols") {
      cut_args <- args[!nms %in% c("x", "eta")]
      blk$cuts <- lapply(cut_args, \(ce) {
        pc <- ir_lower_scale(ce, q, rows, prep, lay, phi_pos, dim_of_elem, d)
        if (!is.null(pc)) {
          si <- sub_sel(length(rows))
          pc_sub <- subset_ps(pc, si)
          fc_sub <- arg_fun(q, rows[si], ce)
          verify(fc_sub, \(b, zf) scale_eval(pc_sub, zf), "cut point")
        } else {
          fc <- arg_fun(q, rows, ce)
          pc <- probe_scale(fc, vars_pos(ce))
          verify(fc, \(b, zf) scale_eval(pc, zf), "cut point")
        }
        pc
      })
      blk$ncat <- length(cut_args) + 1L
      if (any(y < 1 | y > blk$ncat | y != round(y))) fail("ordinal responses outside 1..K")
    }
    blocks[[length(blocks) + 1]] <- blk
  }
  if (length(blocks) == 0) fail("no rows belong to the latent units")
  gc(FALSE)
  list(blocks = blocks, mvn = mvn, psi_of = psi_of, n_unit = n_unit, d = d, dims = dims, k = k, e_mat = e_mat, z0 = z0, n_par = n_par,
    n_phi = n_phi, phi_pos = ir_spec$phi_pos, phi_idx = phi_idx, ir_spec = ir_spec,
    n_static = n_static, n_probe = n_probe,
    psi_build = psi_build, tail_val = tail_val, prep = prep,
    lay = lay, glob_needed = glob_needed, par_names = par_names, map = map, tmb = tmb, rnd = rnd, model = model)
}

# ---- 樣板的計算 ----
# tl() 會丟掉矩陣的維度（as.integer）；樣板的索引矩陣要保留
tl_keep <- function(x) {
  v <- as.integer(x)
  if (!is.null(dim(x))) dim(v) <- dim(x)
  torch_tensor(v, dtype = torch_long())$clone()
}
# 區塊的張量（建一次）。gidx、vidx 的 0（固定）換成 1，係數設 0
elgm_tensors <- function(blk, d) {
  fix_idx <- function(i) {
    out <- pmax(as.integer(i), 1L)
    dim(out) <- dim(i)
    out
  }
  out <- list(fam = blk$fam, n = blk$n, unit = tl(blk$unit), unit_r = blk$unit,
    cbase = tt(blk$cbase), y = tt(blk$y),
    xs = if (!is.null(blk$xs)) tt(blk$xs), xidx = if (!is.null(blk$xs)) tl(blk$xidx),
    xs_val = if (!is.null(blk$xs_val)) tt(ifelse(blk$xs_idx > 0L, blk$xs_val, 0)),
    xs_idx = if (!is.null(blk$xs_idx)) tl(pmax(blk$xs_idx, 1L)),
    gs0 = tt(blk$gs0), as = tt(ifelse(blk$gidx > 0, blk$as, 0)), gidx = tl_keep(fix_idx(blk$gidx)),
    has_g = any(blk$gidx > 0))
  if (!is.null(blk$sd)) {
    out$sd0 <- tt(blk$sd$v0)
    out$sds <- tt(ifelse(blk$sd$vidx > 0, blk$sd$vs, 0))
    out$sdidx <- tl(fix_idx(blk$sd$vidx))
  }
  if (!is.null(blk$trials)) {
    out$trials <- tt(blk$trials)
    out$lc <- tt(blk$lc)
  }
  if (!is.null(blk$cuts)) {
    out$cut0 <- tt(do.call(cbind, lapply(blk$cuts, \(p) p$v0)))
    out$cuts <- tt(do.call(cbind, lapply(blk$cuts, \(p) ifelse(p$vidx > 0, p$vs, 0))))
    out$cutidx <- tl_keep(fix_idx(do.call(cbind, lapply(blk$cuts, \(p) p$vidx))))
    out$ncat <- blk$ncat
    out$yl <- tl(blk$y)
    out$idx_hi <- out$yl$clamp(max = blk$ncat - 1L)
    out$idx_lo <- (out$yl - 1L)$clamp(min = 1L)
    out$is_first <- out$yl == 1L
    out$is_last <- out$yl == blk$ncat
    out$is_mid <- torch::torch_logical_not(out$is_first | out$is_last)
    out$m_hi <- (out$yl < blk$ncat)$to(dtype = dt64())
    out$m_lo <- (out$yl > 1L)$to(dtype = dt64())
    out$m_mid <- out$is_mid$to(dtype = dt64())
    out$cutidx_hi <- torch_gather(out$cutidx, 2L, out$idx_hi$unsqueeze(2L))$squeeze(2L)
    out$cutidx_lo <- torch_gather(out$cutidx, 2L, out$idx_lo$unsqueeze(2L))$squeeze(2L)
    out$cuts_hi <- torch_gather(out$cuts, 2L, out$idx_hi$unsqueeze(2L))$squeeze(2L)
    out$cuts_lo <- torch_gather(out$cuts, 2L, out$idx_lo$unsqueeze(2L))$squeeze(2L)
  }
  out
}

# 取 φ：phi 是向量 [n_phi]，或參數複製時的 [U, n_phi]（每一列取自己單位那一份）
elgm_take <- function(phi, idx, tb) {
  if (phi$dim() == 1) return(phi$index_select(1L, idx$reshape(-1L))$reshape(idx$shape))
  n_phi <- phi$shape[2]
  u0 <- (tb$unit - 1L)
  shp <- idx$shape
  lin <- if (length(shp) == 1) u0 * n_phi + idx else u0$unsqueeze(2L) * n_phi + idx
  phi$reshape(-1L)$index_select(1L, lin$reshape(-1L))$reshape(shp)
}

# 序位：同 make_t_dist()$dordlogit_cols 的穩定式子；s [R] 或 [R, N]，cutv [R, K−1]
elgm_ordlogit_ll <- function(s, cutv, yl, n_cat) {
  sp <- function(v) torch::nnf_softplus(v)
  two <- s$dim() == 2
  cc <- function(j) if (two) cutv[, j]$unsqueeze(2L) else cutv[, j]
  lp <- vector("list", n_cat)
  lp[[1]] <- -sp(-(cc(1) - s))
  lp[[n_cat]] <- -sp(cc(n_cat - 1) - s)
  for (j in seq_len(n_cat)[-c(1, n_cat)]) {
    a <- cc(j) - s
    b <- cc(j - 1) - s
    lp[[j]] <- a + torch_log(-torch_expm1(b - a)) - sp(a) - sp(b)
  }
  zz <- torch_stack(torch_broadcast_tensors(lp), dim = -1L)
  idx <- if (two) yl$view(c(-1L, 1L, 1L))$expand(c(zz$shape[1], zz$shape[2], 1L)) else yl$view(c(-1L, 1L))
  torch_gather(zz, -1L, idx)$squeeze(-1L)
}

# 一個區塊在固定 φ 下和 z 無關的部分：c、G、G Gᵀ、分配族的參數。每次內層求解算一次（φ 不變）；外層梯度時帶計算圖
elgm_block_prep <- function(tb, phi) {
  gt <- if (tb$has_g) tb$gs0 + tb$as * elgm_take(phi, tb$gidx, tb) else tb$gs0
  cc <- tb$cbase
  if (!is.null(tb$xs_val)) {
    cc <- cc + tb$xs_val * elgm_take(phi, tb$xs_idx, tb)
  } else if (!is.null(tb$xs)) {
    cc <- cc + if (phi$dim() == 1) torch_matmul(tb$xs, phi$index_select(1L, tb$xidx))
      else torch_sum(tb$xs * elgm_take(phi, tb$xidx$unsqueeze(1L)$expand(c(tb$n, -1L)), tb), dim = 2L)
  }
  pb <- list(cc = cc, gt = gt, gg = gt$unsqueeze(3L) * gt$unsqueeze(2L))
  if (tb$fam == 1L) {
    sd <- tb$sd0 + tb$sds * elgm_take(phi, tb$sdidx, tb)
    pb$prec <- 1 / sd^2
    pb$lsd <- torch_log(sd) + 0.5 * log2pi
  } else if (tb$fam == 4L) {
    pb$cutv <- tb$cut0 + tb$cuts * elgm_take(phi, tb$cutidx, tb)
    pb$c_hi <- torch_gather(pb$cutv, 2L, tb$idx_hi$unsqueeze(2L))$squeeze(2L)
    pb$c_lo <- torch_gather(pb$cutv, 2L, tb$idx_lo$unsqueeze(2L))$squeeze(2L)
    pb$neg_gap <- torch::torch_where(tb$is_mid, pb$c_lo - pb$c_hi, torch::torch_full_like(pb$c_hi, -1))
    pb$log_gap <- torch_log(-torch_expm1(pb$neg_gap)) * tb$m_mid
  }
  pb
}

# s：z 是 [U, d]（回傳 [R]）或節點 [U, N, d]（回傳 [R, N]）
elgm_block_s <- function(tb, pb, z) {
  zr <- z$index_select(1L, tb$unit)
  if (z$dim() == 3) pb$cc$unsqueeze(2L) + torch_sum(pb$gt$unsqueeze(2L) * zr, dim = 3L)
  else pb$cc + torch_sum(pb$gt * zr, dim = 2L)
}

# ll（deriv = 1 時加 ll′、ll″）。graph = TRUE 時 ll′、ll″ 保留計算圖（外層梯度要 f 對 s 的三階導數）
elgm_block_ll <- function(tb, pb, s, deriv = 1L, graph = FALSE) {
  nodes <- s$dim() == 2
  ex <- function(v) if (nodes) v$unsqueeze(2L) else v
  out <- list()
  if (tb$fam == 1L) {
    prec <- ex(pb$prec)
    out$ll <- -0.5 * s^2 * prec - ex(pb$lsd)
    if (deriv >= 1) {
      out$d1 <- -s * prec
      out$d2 <- -prec
    }
  } else if (tb$fam == 2L) {
    yv <- ex(tb$y)
    out$ll <- yv * s - torch::nnf_softplus(s)
    if (deriv >= 1) {
      p <- torch_sigmoid(s)
      out$d1 <- yv - p
      out$d2 <- -p * (1 - p)
    }
  } else if (tb$fam == 3L) {
    yv <- ex(tb$y)
    nv <- ex(tb$trials)
    out$ll <- ex(tb$lc) + yv * s - nv * torch::nnf_softplus(s)
    if (deriv >= 1) {
      p <- torch_sigmoid(s)
      out$d1 <- yv - nv * p
      out$d2 <- -nv * p * (1 - p)
    }
  } else {
    # 序位累積 logit（閉式，無分支、無 ±Inf；a − b = c_hi − c_lo 與 s 無關）
    a <- ex(pb$c_hi) - s
    b <- ex(pb$c_lo) - s
    m_hi <- ex(tb$m_hi)
    m_lo <- ex(tb$m_lo)
    out$ll <- -torch::nnf_softplus(-a) * m_hi - torch::nnf_softplus(b) * m_lo + ex(pb$log_gap)
    if (deriv >= 1) {
      pa_raw <- torch_sigmoid(a)
      pb_raw <- torch_sigmoid(b)
      pa <- pa_raw * m_hi + (1 - m_hi)
      pb_v <- pb_raw * m_lo
      qa <- pa_raw * (1 - pa_raw) * m_hi
      qb <- pb_raw * (1 - pb_raw) * m_lo
      out$d1 <- pa + pb_v - 1
      out$d2 <- -(qa + qb)
    }
  }
  out
}

torch_elgm_obj <- function(model, par = model$obj$par, quad_points = 1L, n_threads = NULL, check = TRUE) {
  t_build <- proc.time()[[3]]
  torch_local_threads(n_threads)
  bd <- torch_elgm_build(model, par)
  n_unit <- bd$n_unit
  d <- bd$d
  dims <- bd$dims
  k <- bd$k
  n_par <- bd$n_par
  tbs <- lapply(bd$blocks, elgm_tensors, d = d)
  is_norm <- vapply(tbs, \(tb) tb$fam == 1L, logical(1))
  has_ord <- any(vapply(tbs, \(tb) tb$fam == 4L, logical(1)))
  # 補空的維度：H 加 1、梯度 0
  pad <- matrix(1, n_unit, d)
  for (u in seq_len(n_unit)) pad[u, seq_len(dims[u])] <- 0
  pad_t <- tt(pad)
  any_pad <- any(pad > 0)
  pad_diag <- if (any_pad) torch::torch_diag_embed(pad_t)
  dims_t <- tt(dims)
  ir_spec <- bd$ir_spec
  phi_full <- function(p, grad = FALSE) {
    pt <- tt(unname(as.numeric(p)))$requires_grad_(grad)
    up <- torch_ir_unpack_phi(pt, ir_spec)
    list(p_t = up$p_t, phi = up$z, jac_t = up$jac_t)
  }
  # 全域行（與單位行裡不屬於任何單位的列）：D1 的全域求值器
  gl <- if (bd$glob_needed) torch_chunks(bd$prep, bd$lay, new.env(), 1L)$glob
  psi_g <- tt(c(bd$psi_build, bd$tail_val))
  glob_val <- function(phi) {
    if (is.null(gl)) return(NULL)
    -gl$eval(psi_g, lapply(bd$phi_idx, \(ix) phi$index_select(1L, ix)))$glob
  }
  zeros_u <- function() torch_zeros(n_unit, dtype = dt64())
  # 事前精度區塊（TE91）：每列一個單位，P 是 [n, d, K] 的選取矩陣（單位的第 j 維 → 該先驗的第 k 維）
  mvn <- lapply(bd$mvn %||% list(), function(mv) {
    n_r <- length(mv$unit)
    P <- array(0, c(n_r, d, mv$K))
    for (kk in seq_len(mv$K)) P[cbind(seq_len(n_r), mv$od[, kk], kk)] <- 1
    c(mv, list(unit_t = tl(mv$unit), P = tt(P), n = n_r))
  })
  has_mvn <- length(mvn) > 0L
  psi_mv <- bd$psi_of(bd$psi_build)
  # 矩陣引數：`V[i, j]`（或整個 V）而 V 是矩陣型的外層或確定性變數時，直接取出整個矩陣再切子矩陣
  # （jphi 的 [i, j] 是逐元素配對，不是子矩陣）；其他式子交給求值器
  ir_vals <- bd$prep$model$ir$values
  mat_var <- function(e) is.name(e) && length(dim(ir_vals[[as.character(e)]])) == 2L
  mvn_mat <- function(mv, ph, expr, K) {
    sub <- is.call(expr) && identical(expr[[1L]], as.name("[")) && length(expr) == 4L && mat_var(expr[[2L]])
    if (sub || mat_var(expr)) {
      nm <- as.character(if (sub) expr[[2L]] else expr)
      dm <- dim(ir_vals[[nm]])
      phd <- torch_ir_apply_det(ph, bd$prep)
      M <- phd[[nm]]$reshape(c(dm[2L], dm[1L]))$t()
      if (sub) {
        i <- as.integer(eval(expr[[3L]], bd$prep$ue))
        j <- as.integer(eval(expr[[4L]], bd$prep$ue))
        M <- M$index_select(1L, tl(i))$index_select(2L, tl(j))
      }
      return(M)
    }
    v <- mv$ev$eval_arg(psi_mv, ph, expr, tensor = TRUE)
    if (v$numel() == K * K) v$reshape(c(K, K)) else if (v$numel() == K) v$reshape(K) else v
  }
  # φ（[n_phi]，或逐單位分數用的 [U, n_phi] 複製）→ 每個先驗的 Q [n, K, K]、log|Q| [n]、μ [n, K]
  mvn_prep <- function(phi) {
    if (!has_mvn) return(NULL)
    one <- function(mv, ph) {
      K <- mv$K
      M <- mvn_mat(mv, ph, mv$mat, K)
      if (M$ndim != 2L) stop("jaba.torch elgm: the covariance of a latent multivariate normal must be shared by all units")
      M <- (M + M$t()) * 0.5
      L <- linalg_cholesky(M)
      ld <- torch_sum(torch_log(torch_diagonal(L))) * 2
      Q <- if (mv$is_prec) M else torch::torch_cholesky_inverse(L)
      mu <- mvn_mat(mv, ph, mv$mean, K)
      if (mu$numel() != K) stop("jaba.torch elgm: the mean of a latent multivariate normal must be shared by all units")
      list(Q = Q, ldQ = if (mv$is_prec) ld else -ld, mu = mu$reshape(K))
    }
    lapply(mvn, function(mv) {
      if (phi$ndim == 1L) {
        o <- one(mv, lapply(bd$phi_idx, \(ix) phi$index_select(1L, ix)))
        list(Q = o$Q$unsqueeze(1L)$expand(c(mv$n, -1L, -1L)), ldQ = o$ldQ$expand(mv$n),
          mu = o$mu$unsqueeze(1L)$expand(c(mv$n, -1L)))
      } else {
        # 參數複製：每個單位用自己那一列 φ 副本，逐單位分數才分得開
        os <- lapply(seq_len(mv$n), \(i) {
          pr <- phi[mv$unit[i], ]
          one(mv, lapply(bd$phi_idx, \(ix) pr$index_select(1L, ix)))
        })
        list(Q = torch::torch_stack(lapply(os, `[[`, "Q")), ldQ = torch::torch_stack(lapply(os, `[[`, "ldQ")),
          mu = torch::torch_stack(lapply(os, `[[`, "mu")))
      }
    })
  }
  make_pbs <- function(phi) {
    pbs <- lapply(tbs, elgm_block_prep, phi = phi)
    attr(pbs, "mvn") <- mvn_prep(phi)
    pbs
  }
  # 先驗對 f_u、g 的貢獻；z：[U, d]。H 的貢獻 P Q Pᵀ 和 z 無關，放在 h_fixed
  mvn_fg <- function(pbs, z, f_u, g) {
    mp <- attr(pbs, "mvn")
    if (is.null(mp)) return(list(f_u = f_u, g = g))
    for (j in seq_along(mvn)) {
      mv <- mvn[[j]]
      m <- mp[[j]]
      zr <- z$index_select(1L, mv$unit_t)
      r <- torch_matmul(mv$P$transpose(2L, 3L), zr$unsqueeze(3L))$squeeze(3L) - m$mu
      qr <- torch_matmul(m$Q, r$unsqueeze(3L))
      f_r <- torch_sum(r * qr$squeeze(3L), dim = 2L) * 0.5 - m$ldQ * 0.5 + (0.5 * mv$K * log(2 * pi))
      f_u <- f_u$index_add(1L, mv$unit_t, f_r)
      g <- g$index_add(1L, mv$unit_t, torch_matmul(mv$P, qr)$squeeze(3L))
    }
    list(f_u = f_u, g = g)
  }
  # 節點上的先驗：zn [U, S, d] → 加到 f_un [U, S]
  mvn_f_nodes <- function(pbs, zn, f_un) {
    mp <- attr(pbs, "mvn")
    if (is.null(mp)) return(f_un)
    for (j in seq_along(mvn)) {
      mv <- mvn[[j]]
      m <- mp[[j]]
      zr <- zn$index_select(1L, mv$unit_t)
      r <- torch_matmul(zr, mv$P) - m$mu$unsqueeze(2L)
      qf <- torch_sum(torch_matmul(r, m$Q) * r, dim = 3L)
      f_un <- f_un$index_add(1L, mv$unit_t, qf * 0.5 - (m$ldQ * 0.5)$unsqueeze(2L) + (0.5 * mv$K * log(2 * pi)))
    }
    f_un
  }
  # 所有區塊的 f_u、g、H。h0：和 z 無關的 H（常態區塊與補空），只對其他區塊逐輪加
  acc_fgh <- function(pbs, z, h0, which, graph = FALSE) {
    f_u <- zeros_u()
    g <- torch_zeros(c(n_unit, d), dtype = dt64())
    h <- h0
    rows <- vector("list", length(tbs))
    for (b in seq_along(tbs)) {
      tb <- tbs[[b]]
      pb <- pbs[[b]]
      sv <- elgm_block_s(tb, pb, z)
      ll <- elgm_block_ll(tb, pb, sv, 1L, graph)
      f_u <- f_u$index_add(1L, tb$unit, -ll$ll)
      g <- g$index_add(1L, tb$unit, -ll$d1$unsqueeze(2L) * pb$gt)
      if (b %in% which) h <- h$index_add(1L, tb$unit, -ll$d2$view(c(-1L, 1L, 1L)) * pb$gg)
      rows[[b]] <- list(s = sv, d1 = ll$d1, d2 = ll$d2)
    }
    if (has_mvn) {
      fg <- mvn_fg(pbs, z, f_u, g)
      f_u <- fg$f_u
      g <- fg$g
    }
    list(f_u = f_u, g = g, h = h, rows = rows)
  }
  h_fixed <- function(pbs) {
    h <- torch_zeros(c(n_unit, d, d), dtype = dt64())
    for (b in which(is_norm)) h <- h$index_add(1L, tbs[[b]]$unit, pbs[[b]]$prec$view(c(-1L, 1L, 1L)) * pbs[[b]]$gg)
    mp <- attr(pbs, "mvn")
    for (j in seq_along(mp)) {
      P <- mvn[[j]]$P
      h <- h$index_add(1L, mvn[[j]]$unit_t, torch_matmul(torch_matmul(P, mp[[j]]$Q), P$transpose(2L, 3L)))
    }
    if (any_pad) h <- h + pad_diag
    h
  }
  f_only <- function(pbs, z) {
    f_u <- zeros_u()
    for (b in seq_along(tbs)) {
      tb <- tbs[[b]]
      f_u <- f_u$index_add(1L, tb$unit, -elgm_block_ll(tb, pbs[[b]], elgm_block_s(tb, pbs[[b]], z), 0L)$ll)
    }
    if (has_mvn) f_u <- mvn_fg(pbs, z, f_u, torch_zeros(c(n_unit, d), dtype = dt64()))$f_u
    f_u
  }
  vary <- which(!is_norm)

  stats <- new.env()
  for (nm in c("n_fn", "n_gr", "n_inner", "n_newton", "n_fail", "n_stall_stop")) stats[[nm]] <- 0L
  stats$sec_fn <- 0
  stats$sec_gr <- 0
  inner_tol <- 1e-8
  tol_now <- function() getOption("jaba.torch_inner_tol", inner_tol)
  memo <- new.env(parent = emptyenv())
  memo$z <- tt(matrix(bd$psi_build[pmax(bd$e_mat, 1L)] * (bd$e_mat > 0), n_unit, d))
  memo$key <- NULL
  t_any <- function(x) as.logical(x$any()$item())
  t_not <- function(x) torch::torch_logical_not(x)
  eps64 <- 64 * .Machine$double.eps

  # 批次 Newton（全部在張量上；每輪只取幾個純量回 R）。試探點直接算 f、g、H：整步被接受時（通常如此）就是下一輪的值，
  # 不另算 f；有單位沒下降時，那些單位再減半回溯（只算 f），最後在新點重算一次
  newton <- function(pbs, h0, z, tol) {
    g_prev <- torch::torch_full(n_unit, Inf, dtype = dt64())
    n_stall <- torch_zeros(n_unit, dtype = dt64())
    done <- torch_zeros(n_unit, dtype = torch::torch_bool())
    ev <- acc_fgh(pbs, z, h0, vary)
    for (it in seq_len(200)) {
      if (!is.finite(as.numeric(ev$f_u$sum()))) return(NULL)
      gmax <- ev$g$abs()$amax(dim = 2L)
      active <- (gmax > tol) & t_not(done)
      if (!t_any(active)) {
        return(list(z = z, ev = ev, steps = it - 1L, gmax = as.numeric(gmax$max()$item())))
      }
      ch <- linalg_cholesky_ex(ev$h)
      if (t_any((ch[[2]] != 0L) & active)) {
        # 不正定的單位加阻尼（這些分配族都是對數凹，正常不會發生）
        absd <- torch_diagonal(ev$h, dim1 = 2L, dim2 = 3L)$abs()$clamp(min = 1)
        tau <- 1e-8
        for (a in 1:12) {
          ch <- linalg_cholesky_ex(ev$h + torch::torch_diag_embed(tau * absd))
          if (!t_any((ch[[2]] != 0L) & active)) break
          tau <- tau * 10
        }
        if (t_any((ch[[2]] != 0L) & active)) return(NULL)
      }
      step <- torch::torch_cholesky_solve(ev$g$unsqueeze(3L), ch[[1]])$squeeze(3L) * active$unsqueeze(2L)
      dec <- torch_sum(step * ev$g, dim = 2L)
      fa <- ev$f_u$abs()$clamp(min = 1)
      stalled <- active & (dec / 2 < eps64 * fa) & (gmax > 0.5 * g_prev)
      n_stall <- torch::torch_where(stalled, n_stall + 1, torch_zeros_like(n_stall))
      newly <- active & (n_stall >= 2)
      if (t_any(newly)) {
        if (t_any(newly & (gmax > sqrt(tol)))) return(NULL)
        stats$n_stall_stop <- stats$n_stall_stop + as.integer(newly$sum()$item())
        done <- done | newly
        active <- active & t_not(newly)
        step <- step * t_not(newly)$unsqueeze(2L)
        if (!t_any(active)) next
      }
      z_try <- z - step
      ev_try <- acc_fgh(pbs, z_try, h0, vary)
      thr <- ev$f_u + 1e-10 * ev$f_u$abs()
      ok <- torch::torch_isfinite(ev_try$f_u) & (ev_try$f_u <= thr)
      bad <- active & t_not(ok)
      if (t_any(bad)) {
        a_u <- torch::torch_ones(n_unit, dtype = dt64())
        z_new <- torch::torch_where(bad$unsqueeze(2L), z, z_try)
        for (h in seq_len(30)) {
          if (!t_any(bad)) break
          a_u <- torch::torch_where(bad, a_u / 2, a_u)
          zt2 <- torch::torch_where(bad$unsqueeze(2L), z - a_u$unsqueeze(2L) * step, z_new)
          f2 <- f_only(pbs, zt2)
          ok2 <- bad & torch::torch_isfinite(f2) & (f2 <= thr)
          z_new <- torch::torch_where(ok2$unsqueeze(2L), zt2, z_new)
          bad <- bad & t_not(ok2)
        }
        if (t_any(bad)) return(NULL)
        z_try <- z_new
        ev_try <- acc_fgh(pbs, z_try, h0, vary)
      }
      stats$n_newton <- stats$n_newton + 1L
      g_prev <- torch::torch_where(active, gmax, g_prev)
      z <- z_try
      ev <- ev_try
    }
    NULL
  }

  if (quad_points > 1) {
    if (any(dims != d)) stop("jaba.torch elgm: quadrature needs the same number of latent variables in every unit")
    gh <- elgm_gh(quad_points)
    grid <- as.matrix(expand.grid(rep(list(seq_len(quad_points)), d)))
    xi <- matrix(gh$x[grid], ncol = d)
    log_w_t <- tt(rowSums(matrix(log(gh$w[grid]), ncol = d)) + rowSums(xi^2))
    xi_t <- tt(t(xi))
  }
  # 每單位的 −log 邊際 L_u。ev：ẑ 上的 f_u、g、H（graph 時帶計算圖）
  unit_l <- function(pbs, z_t, ev) {
    lt <- linalg_cholesky(ev$h)
    half_ld <- torch_sum(torch_log(torch_diagonal(lt, dim1 = 2L, dim2 = 3L)), dim = 2L)
    if (quad_points == 1) {
      l_u <- ev$f_u + half_ld - dims_t * (0.5 * log(2 * pi))
    } else {
      # AGHQ：z_n = ẑ + √2 L⁻ᵀ ξ_n（常數不能放張量運算左側，否則 R torch 先轉 float32；TE52）
      off <- torch::linalg_solve_triangular(lt$transpose(2L, 3L), xi_t$unsqueeze(1L)$expand(c(n_unit, -1L, -1L)),
        upper = TRUE)
      zn <- z_t$unsqueeze(2L) + off$transpose(2L, 3L) * sqrt(2)
      f_un <- torch_zeros(c(n_unit, xi_t$shape[2]), dtype = dt64())
      for (b in seq_along(tbs)) {
        tb <- tbs[[b]]
        f_un <- f_un$index_add(1L, tb$unit, -elgm_block_ll(tb, pbs[[b]], elgm_block_s(tb, pbs[[b]], zn), 0L)$ll)
      }
      f_un <- mvn_f_nodes(pbs, zn, f_un)
      l_u <- -(tt(d / 2 * log(2)) - half_ld + torch_logsumexp(log_w_t$unsqueeze(1L) - f_un, dim = 2L))
    }
    list(l_u = l_u, lt = lt)
  }

  inner <- function(p) {
    tol <- tol_now()
    key <- c(as.numeric(p), tol)
    if (!is.null(memo$key) && identical(memo$key, key)) return(memo$st)
    stats$n_inner <- stats$n_inner + 1L
    st <- with_no_grad({
      phi <- phi_full(p)$phi
      pbs <- make_pbs(phi)
      h0 <- h_fixed(pbs)
      r <- newton(pbs, h0, memo$z, tol)
      if (is.null(r)) r <- newton(pbs, h0, torch_zeros(c(n_unit, d), dtype = dt64()), tol)
      if (is.null(r)) {
        list(ok = FALSE)
      } else {
        ul <- unit_l(pbs, r$z, r$ev)
        list(ok = TRUE, z = r$z, steps = r$steps, gmax = r$gmax, val = as.numeric(torch_sum(ul$l_u)), ev = r$ev,
          pbs = pbs, lt = ul$lt)
      }
    })
    if (st$ok && st$gmax > 1e3 * tol) {
      warning(sprintf("jaba.torch elgm: inner Newton stopped at floating-point floor with max |g| = %.3e (tol = %.1e)",
        st$gmax, tol), call. = FALSE)
    }
    if (!st$ok) stats$n_fail <- stats$n_fail + 1L else memo$z <- st$z
    memo$key <- key
    memo$st <- st
    st
  }
  fn <- function(p = par) {
    torch_local_threads(n_threads)
    t0 <- proc.time()[[3]]
    on.exit(stats$sec_fn <- stats$sec_fn + proc.time()[[3]] - t0, add = TRUE)
    stats$n_fn <- stats$n_fn + 1L
    st <- inner(p)
    if (!st$ok) return(NaN)
    v <- st$val
    if (!is.null(gl) || isTRUE(ir_spec$bayes)) {
      pf <- phi_full(p, grad = FALSE)
      if (!is.null(gl)) v <- v + as.numeric(with_no_grad(glob_val(pf$phi)))
      if (isTRUE(ir_spec$bayes) && !is.null(pf$jac_t)) v <- v - as.numeric(with_no_grad(pf$jac_t))
    }
    v
  }
  # 外層梯度與每單位分數共用的 S = Σ L_u − vᵀ ∂_z f，v = H⁻¹ ∂_z Σ L_u（切斷）。phi：[n_phi] 或 [U, n_phi]
  implicit_s <- function(phi, z_hat) {
    z_t <- z_hat$detach()$clone()$requires_grad_(TRUE)
    pbs <- make_pbs(phi)
    ev <- acc_fgh(pbs, z_t, h_fixed(pbs), vary, graph = TRUE)
    ul <- unit_l(pbs, z_t, ev)
    l_tot <- torch_sum(ul$l_u)
    a <- autograd_grad(l_tot, list(z_t), retain_graph = TRUE, allow_unused = TRUE)[[1]]
    a <- undef0(a, z_t)
    if (any_pad) a <- a * (1 - pad_t)
    v <- torch::torch_cholesky_solve(a$unsqueeze(3L), ul$lt$detach())$squeeze(3L)$detach()
    l_tot - torch_sum(v * ev$g)
  }
  # Laplace（Q = 1）的外層梯度，閉式（eng_Z7 §1.3）。S = Σ f + ½ log det H − vᵀ g，在 ẑ 對每一列的 s、G 與分配族參數求導：
  #   q_r = G_rᵀ H⁻¹ G_r，a = ∂(½ log det H)/∂z = Σ_r (−½ ll‴ q_r) G_r，v = H⁻¹ a
  #   ∂S/∂s_r = −ll′ − ½ ll‴ q_r + ll″ (v·G_r)；∂S/∂G_r = −ll″ H⁻¹G_r + ll′ v + (∂S/∂s_r) z
  #   分配族參數 θ：Ψ_r = −ll − ½ ll″ q_r + ll′ (v·G_r)（q、v·G 視為常數）對 θ 的導數（常態閉式，序位 autograd）
  # 再依 X、A、sds、cuts 與索引撒回 φ。不建計算圖（全域行除外）
  grad_closed <- function(st, p) {
    z <- st$z
    lt <- st$lt
    eye <- torch_eye(d, dtype = dt64())$unsqueeze(1L)$expand(c(n_unit, -1L, -1L))
    hinv <- torch::torch_cholesky_solve(eye, lt)
    a <- zeros_u()$unsqueeze(2L)$expand(c(-1L, d))$clone()
    per <- vector("list", length(tbs))
    for (b in seq_along(tbs)) {
      tb <- tbs[[b]]
      pb <- st$pbs[[b]]
      rw <- st$ev$rows[[b]]
      hg <- torch_matmul(hinv$index_select(1L, tb$unit), pb$gt$unsqueeze(3L))$squeeze(3L)
      qr <- torch_sum(pb$gt * hg, dim = 2L)
      ord_aux <- NULL
      d3 <- if (tb$fam == 1L) NULL else if (tb$fam %in% c(2L, 3L)) {
        pp <- torch_sigmoid(rw$s)
        nv <- if (tb$fam == 3L) tb$trials else 1
        -nv * pp * (1 - pp) * (1 - pp * 2)
      } else {
        a_v <- pb$c_hi - rw$s
        b_v <- pb$c_lo - rw$s
        pa_raw <- torch_sigmoid(a_v)
        pb_raw <- torch_sigmoid(b_v)
        pa <- pa_raw * tb$m_hi + (1 - tb$m_hi)
        pb_s <- pb_raw * tb$m_lo
        qa <- pa_raw * (1 - pa_raw) * tb$m_hi
        qb <- pb_raw * (1 - pb_raw) * tb$m_lo
        ord_aux <- list(pa = pa, pb = pb_s, qa = qa, qb = qb)
        qa * (1 - pa * 2) + qb * (1 - pb_s * 2)
      }
      if (!is.null(d3)) a <- a$index_add(1L, tb$unit, (d3 * qr * (-0.5))$unsqueeze(2L) * pb$gt)
      per[[b]] <- list(hg = hg, qr = qr, d3 = d3, ord = ord_aux)
    }
    if (any_pad) a <- a * (1 - pad_t)
    v <- torch_matmul(hinv, a$unsqueeze(3L))$squeeze(3L)
    g_phi <- torch_zeros(bd$n_phi, dtype = dt64())
    for (b in seq_along(tbs)) {
      tb <- tbs[[b]]
      pb <- st$pbs[[b]]
      rw <- st$ev$rows[[b]]
      pr <- per[[b]]
      vr <- v$index_select(1L, tb$unit)
      vg <- torch_sum(vr * pb$gt, dim = 2L)
      ds <- -rw$d1 + rw$d2 * vg
      if (!is.null(pr$d3)) ds <- ds - 0.5 * pr$d3 * pr$qr
      if (!is.null(tb$xs_val)) {
        g_phi <- g_phi$index_add(1L, tb$xs_idx, tb$xs_val * ds)
      } else if (!is.null(tb$xs)) {
        g_phi <- g_phi$index_add(1L, tb$xidx, torch_matmul(tb$xs$t(), ds))
      }
      if (tb$has_g) {
        zr <- z$index_select(1L, tb$unit)
        dg <- -rw$d2$unsqueeze(2L) * pr$hg + rw$d1$unsqueeze(2L) * vr + ds$unsqueeze(2L) * zr
        g_phi <- g_phi$index_add(1L, tb$gidx$reshape(-1L), (tb$as * dg)$reshape(-1L))
      }
      if (tb$fam == 1L) {
        # 常態：ll = −½ s² τ − log σ，τ = σ⁻²；∂ll/∂σ = s²/σ³ − 1/σ，∂ll′/∂σ = 2s/σ³，∂ll″/∂σ = 2/σ³
        sig <- pb$prec$rsqrt()
        i3 <- pb$prec / sig
        dsig <- -(rw$s^2 * i3 - 1 / sig) - pr$qr * i3 + 2 * rw$s * i3 * vg
        g_phi <- g_phi$index_add(1L, tb$sdidx, tb$sds * dsig)
      } else if (tb$fam == 4L) {
        oa <- pr$ord
        r_mid <- (-torch::torch_exp(pb$neg_gap) / torch_expm1(pb$neg_gap)) * tb$m_mid
        d_hi <- (-(1 - oa$pa + r_mid) + oa$qa * (1 - oa$pa * 2) * pr$qr * 0.5 + oa$qa * vg) * tb$m_hi
        d_lo <- ((oa$pb + r_mid) + oa$qb * (1 - oa$pb * 2) * pr$qr * 0.5 + oa$qb * vg) * tb$m_lo
        g_phi <- g_phi$index_add(1L, tb$cutidx_hi, tb$cuts_hi * d_hi)
        g_phi <- g_phi$index_add(1L, tb$cutidx_lo, tb$cuts_lo * d_lo)
      }
    }
    as.numeric(g_phi[seq_len(n_par)])
  }
  gr <- function(p = par) {
    torch_local_threads(n_threads)
    t0 <- proc.time()[[3]]
    on.exit(stats$sec_gr <- stats$sec_gr + proc.time()[[3]] - t0, add = TRUE)
    stats$n_gr <- stats$n_gr + 1L
    st <- inner(p)
    if (!st$ok) return(matrix(NaN, 1, length(p)))
    if (quad_points == 1 && !has_mvn && !isTRUE(getOption("jaba.torch_elgm_autograd"))) {
      g_out <- with_no_grad(grad_closed(st, p))
      g_out <- g_out * torch_ir_dz_dp(ir_spec, p)
      if (!is.null(gl)) {
        pf <- phi_full(p, grad = TRUE)
        gv_g <- glob_val(pf$phi)
        if (!is.null(gv_g) && isTRUE(gv_g$requires_grad)) {
          gg <- autograd_grad(gv_g, list(pf$p_t), allow_unused = TRUE)[[1]]
          g_out <- g_out + as.numeric(undef0(gg, pf$p_t))
        }
      }
      if (isTRUE(ir_spec$bayes)) g_out <- g_out - torch_ir_jac_grad(ir_spec, p)
      return(matrix(g_out, 1))
    }
    pf <- phi_full(p, grad = TRUE)
    s_tot <- implicit_s(pf$phi, st$z)
    gv <- glob_val(pf$phi)
    if (!is.null(gv)) s_tot <- s_tot + gv
    if (isTRUE(ir_spec$bayes) && !is.null(pf$jac_t)) s_tot <- s_tot - pf$jac_t
    if (!isTRUE(s_tot$requires_grad)) return(matrix(0, 1, n_par))
    gg <- autograd_grad(s_tot, list(pf$p_t), allow_unused = TRUE)[[1]]
    matrix(as.numeric(undef0(gg, pf$p_t)), 1)
  }
  # 每單位分數 ∂L_u/∂φ（L_u = −log 邊際；不含全域行），[U, n_par]。參數複製（TE46）：φ 複製成 [U, n_phi]
  scores <- function(p = par) {
    st <- inner(p)
    if (!st$ok) stop("jaba.torch elgm: the inner problem failed")
    phi_m <- phi_full(p)$phi$unsqueeze(1L)$expand(c(n_unit, -1L))$clone()$requires_grad_(TRUE)
    s_tot <- implicit_s(phi_m, st$z)
    sc <- if (isTRUE(s_tot$requires_grad)) {
      as.matrix(undef0(autograd_grad(s_tot, list(phi_m), allow_unused = TRUE)[[1]], phi_m))
    } else {
      matrix(0, n_unit, ncol(phi_m))
    }
    out <- sc[, seq_len(n_par), drop = FALSE]
    out <- sweep(out, 2L, torch_ir_dz_dp(ir_spec, p), `*`)
    colnames(out) <- bd$par_names
    out
  }
  # 每單位的 L_u = −log 邊際（不含全域行），R 向量；給測試與數值微分用
  unit_values <- function(p = par) {
    st <- inner(p)
    if (!st$ok) stop("jaba.torch elgm: the inner problem failed")
    as.numeric(with_no_grad(unit_l(st$pbs, st$z, st$ev)$l_u))
  }
  with_tol <- function(tol, expr) {
    old <- options(jaba.torch_inner_tol = tol)
    on.exit(options(old), add = TRUE)
    expr
  }
  env <- new.env()
  env$map <- bd$map
  env$random <- integer(0)
  env$parList <- function(x = par, par = NULL) {
    pl <- eng_par_list(bd$tmb, x)
    st <- inner(x)
    if (isTRUE(st$ok)) {
      zm <- as.matrix(st$z)
      b <- numeric(k)
      b[bd$e_mat[bd$e_mat > 0]] <- zm[bd$e_mat > 0]
      off <- 0L
      for (v in bd$rnd) {
        n_v <- length(model$idx[[v]])
        pl[[v]][model$idx[[v]]] <- b[off + seq_len(n_v)]
        off <- off + n_v
      }
    }
    pl
  }
  env$tmc_shift <- function(p = par) {
    torch_local_threads(n_threads)
    st <- inner(p)
    if (!isTRUE(st$ok)) return(NULL)
    with_no_grad({
      lt <- st$lt
      eye <- torch_eye(d, dtype = dt64())$unsqueeze(1L)$expand(c(n_unit, -1L, -1L))
      hinv <- torch::torch_cholesky_solve(eye, lt)
      a <- zeros_u()$unsqueeze(2L)$expand(c(-1L, d))$clone()
      for (b in seq_along(tbs)) {
        tb <- tbs[[b]]
        pb <- st$pbs[[b]]
        rw <- st$ev$rows[[b]]
        hg <- torch_matmul(hinv$index_select(1L, tb$unit), pb$gt$unsqueeze(3L))$squeeze(3L)
        qr <- torch_sum(pb$gt * hg, dim = 2L)
        d3 <- if (tb$fam == 1L) NULL else if (tb$fam %in% c(2L, 3L)) {
          pp <- torch_sigmoid(rw$s)
          nv <- if (tb$fam == 3L) tb$trials else 1
          -nv * pp * (1 - pp) * (1 - pp * 2)
        } else {
          a_v <- pb$c_hi - rw$s
          b_v <- pb$c_lo - rw$s
          pa_raw <- torch_sigmoid(a_v)
          pb_raw <- torch_sigmoid(b_v)
          pa <- pa_raw * tb$m_hi + (1 - tb$m_hi)
          pb_s <- pb_raw * tb$m_lo
          qa <- pa_raw * (1 - pa_raw) * tb$m_hi
          qb <- pb_raw * (1 - pb_raw) * tb$m_lo
          qa * (1 - pa * 2) + qb * (1 - pb_s * 2)
        }
        if (!is.null(d3)) a <- a$index_add(1L, tb$unit, (d3 * qr * (-0.5))$unsqueeze(2L) * pb$gt)
      }
      if (any_pad) a <- a * (1 - pad_t)
      v <- torch_matmul(hinv, a$unsqueeze(3L))$squeeze(3L)
      hinv_diag <- torch_diagonal(hinv, dim1 = 2L, dim2 = 3L)
      pos <- bd$e_mat > 0L
      shift <- numeric(k)
      sd_z <- numeric(k)
      shift[bd$e_mat[pos]] <- -as.matrix(v)[pos]
      sd_z[bd$e_mat[pos]] <- sqrt(pmax(as.matrix(hinv_diag)[pos], 1e-12))
      list(shift = shift, sd = sd_z)
    })
  }
  # 內層 Laplace 的逐單位重要性抽樣檢查（P0-2，2026-12-13）。在外層值 p、每個單位：
  #   z_s = ẑ_u + L_u⁻ᵀ ε_s，ε_s 來自提案（"defensive_t6"：N(0, I) 與 t_6 各半；"gaussian"：N(0, I)），
  #   log w_{s,u} = log p(y_u, z_s | θ) − log q_u(z_s)，各單位共用同一組 ε（共同亂數）。
  # 每單位的 Δ_u = log mean_s w_{s,u} − (−L_u) 是 IS 對 Laplace 邊際的修正；Σ Δ_u 是對 log p(y | θ) 的修正。
  # 權重矩陣 S × U 交給 jaba_psis()，每個單位一個 k̂。補空的維度不抽（ε 在那些維度設 0）。
  is_check <- function(p = par, S = 200L, proposal = c("defensive_t6", "gaussian"), seed = 20261213L) {
    proposal <- match.arg(proposal)
    torch_local_threads(n_threads)
    st <- inner(p)
    if (!st$ok) stop("jaba.torch elgm: the inner problem failed")
    S <- as.integer(S)
    local_seed(seed)
    # 每個單位各自獨立抽（不共用 ε）：共同亂數會讓各單位的誤差正相關，Σ Δ_u 的 SE 被低估（驗證時看到 8 個 SE 的落差）
    eps <- array(stats::rnorm(n_unit * d * S), c(n_unit, d, S))
    nu <- 6
    if (proposal == "defensive_t6") {
      is_t <- seq_len(S) > S %/% 2L
      sc <- matrix(1, n_unit, S)
      sc[, is_t] <- 1 / sqrt(stats::rchisq(n_unit * sum(is_t), nu) / nu)
      for (j in seq_len(d)) eps[, j, ] <- eps[, j, ] * sc
    }
    act <- 1 - pad # [U, d]：1 為真的潛在維度
    eps <- eps * array(act, c(n_unit, d, S))
    with_no_grad({
      lt <- st$lt
      off <- torch::linalg_solve_triangular(lt$transpose(2L, 3L), tt(eps), upper = TRUE) # [U, d, S]
      zn <- st$z$unsqueeze(2L) + off$transpose(2L, 3L) # [U, S, d]
      f_un <- torch_zeros(c(n_unit, S), dtype = dt64())
      for (b in seq_along(tbs)) {
        tb <- tbs[[b]]
        f_un <- f_un$index_add(1L, tb$unit, -elgm_block_ll(tb, st$pbs[[b]], elgm_block_s(tb, st$pbs[[b]], zn), 0L)$ll)
      }
      f_un <- mvn_f_nodes(st$pbs, zn, f_un)
      half_ld <- as.numeric(torch_sum(torch_log(torch_diagonal(lt, dim1 = 2L, dim2 = 3L)), dim = 2L))
      l_u <- as.numeric(unit_l(st$pbs, st$z, st$ev)$l_u)
      f_m <- t(as.matrix(f_un)) # [S, U]
    })
    # log q_u(z_s)：z = ẑ + L⁻ᵀ ε，Jacobian 為 det(L)（= exp(half_ld)）；只算真的維度
    q2 <- t(apply(eps^2, c(1L, 3L), sum)) # [S, U]
    if (n_unit == 1L) q2 <- matrix(q2, S, 1L)
    dims_u <- rowSums(act)
    lg <- -0.5 * q2 - outer(rep(1, S), dims_u) * (0.5 * log(2 * pi))
    if (proposal == "defensive_t6") {
      lt6 <- outer(rep(1, S), lgamma(0.5 * (nu + dims_u)) - lgamma(0.5 * nu) - 0.5 * dims_u * log(nu * pi)) -
        0.5 * outer(rep(1, S), nu + dims_u) * log1p(q2 / nu)
      top <- pmax(lg, lt6)
      lq_std <- top + log(0.5 * exp(lg - top) + 0.5 * exp(lt6 - top))
    } else {
      lq_std <- lg
    }
    log_q <- sweep(lq_std, 2L, half_ld, `+`)
    lr <- -f_m - log_q
    ps <- jaba_psis(lr)
    lme <- apply(lr, 2L, \(l) {
      top <- max(l)
      top + log(mean(exp(l - top)))
    })
    delta_u <- lme - (-l_u)
    w <- exp(sweep(lr, 2L, apply(lr, 2L, max), `-`))
    mw <- colMeans(w)
    var_c <- apply(w, 2L, stats::var) / S / mw^2 # delta 法：var(log mean w) ≈ var(w) / (S mean²)
    list(delta = sum(delta_u), delta_se = sqrt(sum(var_c)), delta_unit = delta_u, pareto_k = ps$pareto_k,
      n_eff = ps$n_eff, k_threshold = ps$k_threshold, S = S, proposal = proposal, engine = ps$engine)
  }
  stats$sec_build <- proc.time()[[3]] - t_build
  torch_state$used <- TRUE
  obj <- list(par = par, fn = fn, gr = gr, scores = scores, unit_values = unit_values, env = env, jaba_laplace = TRUE, with_tol = with_tol,
    is_check = if (quad_points == 1) is_check,
    torch_stats = stats, caps = list(laplace_is = FALSE, is_check = quad_points == 1, shared = FALSE, casewise = FALSE), elgm = bd,
    jaba_torch_laplace = list(k = k, n_unit = n_unit, max_dim = d, n_chunk = 1L, backend = "torch_elgm",
      quad_points = quad_points, n_blocks = length(tbs)))
  class(obj) <- c("jaba_torch_elgm", "jaba_torch_laplace")
  # 驗證（eng_Z7 §1.2）：小規模（n_unit <= 1000）對 D1 的 fn 比；大 N 改直接對既有的 TMB 物件比，避免額外建置未分批 D1 造成記憶體尖峰
  if (check && quad_points == 1) {
    if (n_unit <= 1000L || is.null(model$obj$fn)) {
      o1 <- torch_laplace_obj(model, par, n_chunk = if (n_unit > 1000L) 8L else NULL, n_threads = n_threads)
      v1 <- o1$with_tol(1e-12, o1$fn(par))
      tol_chk <- 1e-10
    } else {
      v1 <- as.numeric(model$obj$fn(par))
      tol_chk <- 1e-8
    }
    v2 <- with_tol(1e-12, fn(par))
    memo$key <- NULL
    if (!is.finite(v2) || abs(v1 - v2) > tol_chk * max(1, abs(v1))) {
      stop(sprintf("jaba.torch elgm: the template value %.12g differs from the reference path %.12g", v2, v1),
        call. = FALSE)
    }
  }
  obj
}
