# jaba.torch 任務 Z8（lab/jaba_torch/eng_Z8.md）：二部圖／箭頭結構精確 Laplace（Schur 補數消去）。
# 支援交叉隨機效果（G = 1，例如 VerbAgg 的 g338、g330）與兩層巢套（G > 1，例如 g223 與大每校人數），
# 透過每列基底探測支援非線性參數負荷 G_r(φ)（如 g330 的 sqrt(1 - r^2)），
# 內層以雙側共用阻尼 Schur 補數精確求解，外層以結構化解析反向（路線 B，零 Cholesky 圖）計梯度。

schur_fams <- c("dnorm", "dbern_logit", "dbin_logit", "dordlogit_cols")

# ---- 補丁 1：二部圖／箭頭結構偵測與自動選邊契約 ----
schur_partition <- function(model, max_p_dim = 8L, max_i_dim = 500L) {
  why <- torch_laplace_why(model)
  if (!is.null(why)) return(list(ok = FALSE, why = why))
  rnd <- model$layers$random
  ir <- model$ir
  idx <- model$idx
  ul_all <- unit_labels(ir, rnd, character(), idx)
  if (anyNA(ul_all$elem_unit) || any(ul_all$elem_unit > ul_all$n_unit)) {
    return(list(ok = FALSE, why = "some Laplace elements belong to no unit"))
  }

  # 對 rnd 中每個變數各自呼叫 unit_labels，取得各變數內部獨立區塊
  blk_elems <- list()
  blk_var <- character(0)
  var_ul <- vector("list", length(rnd))
  names(var_ul) <- rnd
  var_blk_off <- integer(length(rnd))
  names(var_blk_off) <- rnd
  elem_off <- 0L
  for (v in rnd) {
    n_v <- length(idx[[v]])
    ul_v <- unit_labels(ir, v, character(), idx)
    if (anyNA(ul_v$elem_unit) || any(ul_v$elem_unit > ul_v$n_unit)) {
      return(list(ok = FALSE, why = sprintf("Laplace variable `%s` has unowned elements", v)))
    }
    var_ul[[v]] <- ul_v
    var_blk_off[[v]] <- length(blk_elems)
    sp <- split(elem_off + seq_len(n_v), factor(ul_v$elem_unit, levels = seq_len(ul_v$n_unit)))
    for (u in seq_len(ul_v$n_unit)) {
      blk_elems[[length(blk_elems) + 1L]] <- sp[[u]]
      blk_var <- c(blk_var, v)
    }
    elem_off <- elem_off + n_v
  }
  k <- elem_off
  n_blk <- length(blk_elems)
  blk_dim <- lengths(blk_elems)

  # 建構區塊層級共現無向圖：檢查每條隨機列觸及的區塊集合
  stoch_rows <- which(ir$row_stoch)
  n_s <- length(stoch_rows)
  hit_mat <- matrix(0L, n_s, length(rnd))
  for (vi in seq_along(rnd)) {
    ug <- var_ul[[vi]]$unit_gid[stoch_rows]
    ok_g <- !is.na(ug)
    if (any(ok_g)) hit_mat[ok_g, vi] <- var_blk_off[[vi]] + ug[ok_g]
  }
  n_hits <- rowSums(hit_mat > 0L)
  if (any(n_hits > 2L)) {
    return(list(ok = FALSE, why = "a stochastic row touches more than 2 latent blocks"))
  }
  pair_rows <- which(n_hits == 2L)
  if (length(pair_rows) == 0L) {
    return(list(ok = FALSE, why = "no bipartite coupling between latent blocks"))
  }
  e_from <- integer(length(pair_rows))
  e_to <- integer(length(pair_rows))
  for (ri in seq_along(pair_rows)) {
    vals <- hit_mat[pair_rows[ri], ]
    vals <- vals[vals > 0L]
    e_from[ri] <- vals[1]
    e_to[ri] <- vals[2]
  }
  # 去重並建立鄰接表
  e_a <- pmin(e_from, e_to)
  e_b <- pmax(e_from, e_to)
  keep_e <- !duplicated(paste(e_a, e_b, sep = ":"))
  e_a <- e_a[keep_e]
  e_b <- e_b[keep_e]
  adj <- vector("list", n_blk)
  if (length(e_a) > 0L) {
    all_u <- c(e_a, e_b)
    all_v <- c(e_b, e_a)
    sp_adj <- split(all_v, factor(all_u, levels = seq_len(n_blk)))
    adj <- lapply(sp_adj, unique)
  }

  # 連通元件分解 + BFS 2-coloring
  comp <- integer(n_blk)
  color <- integer(n_blk)
  n_comp <- 0L
  for (b0 in seq_len(n_blk)) {
    if (comp[b0] != 0L) next
    n_comp <- n_comp + 1L
    comp[b0] <- n_comp
    color[b0] <- 1L
    q <- b0
    head_q <- 1L
    while (head_q <= length(q)) {
      u <- q[head_q]
      head_q <- head_q + 1L
      nbs <- adj[[u]]
      if (length(nbs) == 0L) next
      for (w in nbs) {
        if (comp[w] == 0L) {
          comp[w] <- n_comp
          color[w] <- 3L - color[u]
          q <- c(q, w)
        } else if (color[w] == color[u]) {
          return(list(ok = FALSE, why = "block co-occurrence graph is not bipartite (odd cycle)"))
        }
      }
    }
  }

  # 各元件自動選邊：優先將較大側設為消去側 p（單塊 <= max_p_dim）、較小側為保留側 i（總維度 <= max_i_dim）
  p_blks_all <- integer(0)
  p_comp_all <- integer(0)
  i_blks_all <- integer(0)
  i_comp_all <- integer(0)
  m_comp <- integer(n_comp)
  for (g in seq_len(n_comp)) {
    cb <- which(comp == g)
    side_a <- cb[color[cb] == 1L]
    side_b <- cb[color[cb] == 2L]
    m_a <- sum(blk_dim[side_a])
    m_b <- sum(blk_dim[side_b])
    d_a <- if (length(side_a) > 0L) max(blk_dim[side_a]) else 0L
    d_b <- if (length(side_b) > 0L) max(blk_dim[side_b]) else 0L
    if (length(side_b) == 0L) {
      if (d_a <= max_p_dim) {
        p_g <- side_a
        i_g <- integer(0)
      } else if (m_a <= max_i_dim) {
        p_g <- integer(0)
        i_g <- side_a
      } else {
        return(list(ok = FALSE, why = sprintf("isolated block dim %d exceeds limits", d_a)))
      }
    } else {
      can_p_a <- (d_a <= max_p_dim) && (m_b <= max_i_dim)
      can_p_b <- (d_b <= max_p_dim) && (m_a <= max_i_dim)
      if (!can_p_a && !can_p_b) {
        return(list(ok = FALSE, why = sprintf(
          "component %d exceeds Schur limits (side A: total %d / max block %d; side B: total %d / max block %d)",
          g, m_a, d_a, m_b, d_b)))
      }
      if (can_p_a && !can_p_b) {
        p_g <- side_a
        i_g <- side_b
      } else if (!can_p_a && can_p_b) {
        p_g <- side_b
        i_g <- side_a
      } else {
        # 兩方向皆可行：保留側總維度較小者優先（消去較大側）；相等時取 d_p 較小者
        if (m_b < m_a || (m_b == m_a && d_a <= d_b)) {
          p_g <- side_a
          i_g <- side_b
        } else {
          p_g <- side_b
          i_g <- side_a
        }
      }
    }
    p_blks_all <- c(p_blks_all, p_g)
    p_comp_all <- c(p_comp_all, rep(g, length(p_g)))
    i_blks_all <- c(i_blks_all, i_g)
    i_comp_all <- c(i_comp_all, rep(g, length(i_g)))
    m_comp[g] <- sum(blk_dim[i_g])
  }

  n_p <- length(p_blks_all)
  n_i <- length(i_blks_all)
  if (n_p == 0L || n_i == 0L) {
    return(list(ok = FALSE, why = "partition degenerated to a single side"))
  }
  d_p <- max(blk_dim[p_blks_all])
  d_i <- max(blk_dim[i_blks_all])
  m_max <- max(m_comp)

  # 建立全域元素到分塊的對應表
  p_elem_mat <- matrix(0L, n_p, d_p)
  p_dim <- integer(n_p)
  elem_side <- integer(k)
  elem_local_blk <- integer(k)
  elem_local_dim <- integer(k)
  for (a in seq_len(n_p)) {
    el <- blk_elems[[p_blks_all[a]]]
    p_dim[a] <- length(el)
    p_elem_mat[a, seq_along(el)] <- el
    elem_side[el] <- 1L
    elem_local_blk[el] <- a
    elem_local_dim[el] <- seq_along(el)
  }

  i_elem_mat <- matrix(0L, n_comp, m_max)
  i_blk_pos <- matrix(0L, n_i, d_i)
  i_blk_dim <- integer(n_i)
  comp_cursor <- integer(n_comp)
  for (b in seq_len(n_i)) {
    el <- blk_elems[[i_blks_all[b]]]
    g <- i_comp_all[b]
    i_blk_dim[b] <- length(el)
    pos_g <- comp_cursor[g] + seq_along(el)
    comp_cursor[g] <- comp_cursor[g] + length(el)
    i_elem_mat[g, pos_g] <- el
    i_blk_pos[b, seq_along(el)] <- pos_g
    elem_side[el] <- 2L
    elem_local_blk[el] <- b
    elem_local_dim[el] <- seq_along(el)
  }

  list(
    ok = TRUE,
    ul_all = ul_all,
    k = k,
    n_comp = n_comp,
    n_p = n_p,
    n_i = n_i,
    d_p = d_p,
    d_i = d_i,
    m_comp = m_comp,
    m_max = m_max,
    p_comp = p_comp_all,
    p_dim = p_dim,
    p_elem_mat = p_elem_mat,
    i_comp = i_comp_all,
    i_blk_dim = i_blk_dim,
    i_blk_pos = i_blk_pos,
    i_elem_mat = i_elem_mat,
    elem_side = elem_side,
    elem_local_blk = elem_local_blk,
    elem_local_dim = elem_local_dim,
    p_vars = unique(blk_var[p_blks_all]),
    i_vars = unique(blk_var[i_blks_all])
  )
}

# ---- 補丁 2：保留對 φ 計算圖的列層級張量引數求值器（不改 R/torch_core.R）----
schur_arg_evaluator <- function(prep, lay, shared, line_id, rows) {
  model <- prep$model
  st <- new.env()
  st$shared <- shared
  st$gcache <- list()
  st$ucache <- list()
  st$xcache <- list()
  st$fcache <- list()
  env <- new.env(parent = prep$ue)
  tdist <- make_t_dist(st)
  for (nm in names(tdist)) assign(paste0(".d_", nm), tdist[[nm]], envir = env)
  for (nm in names(t_fun)) assign(nm, t_fun[[nm]], envir = env)
  for (v in lay$rnd) assign(v, structure(c(lay$info[[v]], list(st = st)), class = "jpsi"), envir = env)
  for (nm in prep$num_consts) {
    val <- get(nm, envir = prep$ue)
    assign(nm, if (length(dim(val)) == 2) structure(list(val = val, st = st), class = "jconst") else tt(val),
      envir = env)
  }
  l <- prep$lines[[line_id]]
  n_r <- length(rows)
  for (s in l$idx_syms) assign(s, get(s, envir = prep$ue)[rows], envir = env)

  eval_tensor <- function(psi_t, ph, expr) {
    st$psi <- psi_t
    st$n_t <- 1L
    st$n_g <- 0L
    st$n_u <- 0L
    st$n_x <- 0L
    st$n_f <- 0L
    st$reg <- list()
    st$reg_k <- integer(0)
    st$phi_flat <- list()
    for (nm in names(ph)) {
      dm <- dim(model$ir$values[[nm]])
      if (length(dm) >= 2) {
        st$phi_flat[[nm]] <- ph[[nm]]
        assign(nm, structure(list(name = nm, dim = dm, st = st), class = "jphi"), envir = env)
      } else {
        assign(nm, ph[[nm]], envir = env)
      }
    }
    st$line <- 1L
    st$n_rows <- n_r
    st$mode <- "glob"
    v <- eval(expr, env)
    if (!is_t(v)) {
      v <- tt(as.numeric(v))
    } else if (v$dtype != dt64()) {
      v <- v$to(dtype = dt64())
    }
    if (v$dim() == 0L || v$numel() == 1L) {
      v <- v$reshape(1L)$expand(n_r)
    } else if (v$dim() > 1L) {
      v <- v$reshape(-1L)
    }
    if (v$numel() != n_r) {
      stop(sprintf("jaba.torch schur: an argument is not row-aligned (`%s` gives %d values for %d rows)",
        paste(deparse(expr), collapse = " "), as.integer(v$numel()), n_r), call. = FALSE)
    }
    v
  }
  list(eval_tensor = eval_tensor, st = st, n_r = n_r)
}

# ---- 分配族列層級密度與閉式 1~3 階導數（對線性預測子 / 殘差 s）----
schur_fam_derivs <- function(blk, s, aux, need_d3 = FALSE) {
  fam <- blk$fam_name
  if (fam == "dnorm") {
    sd_t <- aux$sd
    inv_var <- sd_t$pow(-2L)
    ll <- (s / sd_t)$pow(2L) * (-0.5) - torch_log(sd_t) - (0.5 * log2pi)
    d1 <- -(s * inv_var)
    d2 <- -inv_var
    d3 <- if (need_d3) torch_zeros_like(s) else NULL
    return(list(ll = ll, d1 = d1, d2 = d2, d3 = d3))
  }
  if (fam == "dbern_logit") {
    p <- torch_sigmoid(s)
    w <- p * (1 - p)
    ll <- blk$y_t * s - nnf_softplus(s)
    d1 <- blk$y_t - p
    d2 <- -w
    d3 <- if (need_d3) -w * (1 - p * 2) else NULL
    return(list(ll = ll, d1 = d1, d2 = d2, d3 = d3))
  }
  if (fam == "dbin_logit") {
    p <- torch_sigmoid(s)
    w <- p * (1 - p)
    ll <- blk$lc_t + blk$y_t * s - blk$size_t * nnf_softplus(s)
    d1 <- blk$y_t - blk$size_t * p
    d2 <- -(blk$size_t * w)
    d3 <- if (need_d3) -(blk$size_t * w * (1 - p * 2)) else NULL
    return(list(ll = ll, d1 = d1, d2 = d2, d3 = d3))
  }
  if (fam == "dordlogit_cols") {
    c_mat <- torch_stack(aux$cuts, dim = 2L)
    c_hi <- torch_gather(c_mat, 2L, blk$idx_hi_t)$squeeze(2L)
    c_lo <- torch_gather(c_mat, 2L, blk$idx_lo_t)$squeeze(2L)
    a <- c_hi - s
    b <- c_lo - s
    pa <- torch_sigmoid(a)
    pb <- torch_sigmoid(b)
    qa <- pa * (1 - pa)
    qb <- pb * (1 - pb)
    pa_eff <- pa * blk$not_last_t + (1 - blk$not_last_t)
    pb_eff <- pb * blk$not_first_t
    qa_eff <- qa * blk$not_last_t
    qb_eff <- qb * blk$not_first_t
    ll_first <- -nnf_softplus(-a)
    ll_last <- -nnf_softplus(b)
    diff_ba <- torch::torch_where(blk$is_mid_t, b - a, blk$neg_one_t)
    ll_mid <- a + torch_log(-torch_expm1(diff_ba)) - nnf_softplus(a) - nnf_softplus(b)
    ll <- torch::torch_where(blk$is_first_t, ll_first,
      torch::torch_where(blk$is_last_t, ll_last, ll_mid))
    d1 <- pa_eff + pb_eff - 1
    d2 <- -(qa_eff + qb_eff)
    d3 <- if (need_d3) qa_eff * (1 - pa_eff * 2) + qb_eff * (1 - pb_eff * 2) else NULL
    return(list(ll = ll, d1 = d1, d2 = d2, d3 = d3))
  }
  stop("jaba.torch schur: unsupported distribution family ", fam, call. = FALSE)
}

# ---- 支援決定性中間賦值（如 g330 的 u_slope[.i11_i] <- ...）的內聯前處理 ----
schur_subst_sym <- function(expr, sym_name, repl) {
  if (is.name(expr)) {
    return(if (identical(as.character(expr), sym_name)) repl else expr)
  }
  if (!is.call(expr)) return(expr)
  for (j in seq_along(expr)) {
    el <- expr[[j]]
    if (!identical(el, quote(expr = ))) expr[[j]] <- schur_subst_sym(el, sym_name, repl)
  }
  expr
}

schur_inline_det <- function(expr, defs) {
  if (!is.call(expr)) return(expr)
  fn <- expr[[1]]
  if (identical(fn, as.name("[")) && length(expr) == 3L && is.name(expr[[2]])) {
    v <- as.character(expr[[2]])
    if (v %in% names(defs)) {
      arg_idx <- schur_inline_det(expr[[3]], defs)
      def <- defs[[v]]
      return(call("(", schur_subst_sym(def$rhs, def$idx_sym, arg_idx)))
    }
  }
  for (j in seq_along(expr)) {
    el <- expr[[j]]
    if (!identical(el, quote(expr = ))) expr[[j]] <- schur_inline_det(el, defs)
  }
  expr
}

schur_prepare <- function(model, ul) {
  lay <- model$layers
  if (length(lay$sr) > 0L) stop("jaba.torch schur: quadrature variables need the adaptive engine", call. = FALSE)
  if (length(lay$marginalize) > 0L) stop("jaba.torch schur: marginalized variables are not supported yet", call. = FALSE)
  n_unit <- ul$n_unit
  fu <- model$make_unit_f(ul$unit_gid, n_unit)
  ue <- environment(fu)
  stmts <- as.list(body(fu))[-1]
  skip_pat <- paste0("^(\\.ll|\\.jac|\\.llu) <- (0|numeric)|RTMB::AD\\(\\.init|^\\.tr <- \\.tr_(identity|log)|",
    "<- \\.tr\\$x$|\\.jac \\+ \\.tr\\$jac|\\.put_random|^\\.llu$")
  defs <- list()
  lines <- list()
  for (s in stmts) {
    is_llu <- is.call(s) && identical(s[[1]], as.name("<-")) &&
      identical(s[[2]], as.name(".llu")) && is.call(s[[3]]) && length(s[[3]]) == 3L
    if (is_llu) {
      agg <- s[[3]][[3]]
      mm <- agg[[2]]
      if (!identical(agg[[1]], as.name("as.vector")) || !identical(mm[[1]], as.name("%*%"))) {
        stop("jaba.torch schur: unexpected line ", paste(deparse(s), collapse = " "), call. = FALSE)
      }
      u_mat <- get(as.character(mm[[2]]), envir = ue)
      unit <- u_mat@i + 1L
      glob <- all(unit == n_unit + 1L)
      dens <- if (length(defs) > 0L) schur_inline_det(mm[[3]], defs) else mm[[3]]
      idx_syms <- unique(grep("^\\.i[0-9]+_[a-z]$", all.vars(dens), value = TRUE))
      lines[[length(lines) + 1L]] <- list(dens = dens, unit = unit, glob = glob, n = length(unit),
        u_name = as.character(mm[[2]]), idx_syms = idx_syms)
      next
    }
    txt <- paste(deparse(s, width.cutoff = 500), collapse = " ")
    if (grepl(skip_pat, txt)) next
    # 決定性向量列賦值：var[.iN_i] <- rhs（要求 .iN_i 為 1..L 完整索引）
    if (is.call(s) && identical(s[[1]], as.name("<-")) && is.call(s[[2]]) &&
        identical(s[[2]][[1]], as.name("[")) && length(s[[2]]) == 3L &&
        is.name(s[[2]][[2]]) && is.name(s[[2]][[3]])) {
      v <- as.character(s[[2]][[2]])
      idx_sym <- as.character(s[[2]][[3]])
      if (grepl("^\\.i[0-9]+_[a-z]$", idx_sym) && exists(idx_sym, envir = ue, inherits = FALSE)) {
        iv <- get(idx_sym, envir = ue, inherits = FALSE)
        if (identical(as.integer(iv), seq_along(iv))) {
          rhs <- if (length(defs) > 0L) schur_inline_det(s[[3]], defs) else s[[3]]
          defs[[v]] <- list(idx_sym = idx_sym, rhs = rhs)
          next
        }
      }
    }
    stop("jaba.torch schur: statements not handled:\n", txt, call. = FALSE)
  }
  tr_err <- torch_ir_check_transforms(model)
  if (!is.null(tr_err)) stop("jaba.torch schur: ", tr_err, call. = FALSE)
  dens_used <- unique(unlist(lapply(lines, \(l) grep("^\\.d_", all.names(l$dens), value = TRUE))))
  no_torch <- setdiff(sub("^\\.d_", "", dens_used), names(make_t_dist(NULL)))
  if (length(no_torch) > 0L) {
    stop("jaba.torch schur: the distribution ", paste(no_torch, collapse = ", "), " has no torch version yet",
      call. = FALSE)
  }
  list(model = model, ue = ue, lines = lines, ul = ul, n_unit = n_unit,
    num_consts = torch_num_consts(lines, ue, names(model$idx)))
}

# ---- 主建構函數：回傳同契約 jaba_torch_laplace 物件（backend = "torch_schur"）----
torch_schur_obj <- function(model, par = model$obj$par, n_threads = NULL,
                            max_p_dim = 8L, max_i_dim = getOption("jaba.torch.schur_max_i_dim", 500L),
                            row_chunk = 8192L) {
  t_build <- proc.time()[[3]]
  torch_local_threads(n_threads)
  fail <- function(why) stop("jaba.torch schur: ", why, call. = FALSE)

  part <- schur_partition(model, max_p_dim = max_p_dim, max_i_dim = max_i_dim)
  if (!isTRUE(part$ok)) fail(part$why)

  tmb <- model$obj
  rnd <- model$layers$random
  ul_all <- part$ul_all
  n_unit_all <- ul_all$n_unit
  prep <- tryCatch(schur_prepare(model, ul_all),
    error = function(e) fail(sub("^jaba\\.torch( schur)?: ", "", conditionMessage(e))))
  lay <- torch_layout(prep)
  k <- lay$k

  # 外層參數 φ 排列（Layer 1 IR 統一規格，含 identity / log 與 .jac）
  par_names <- names(par)
  n_par <- length(par)
  base <- eng_par_list(tmb, par)
  map <- eng_map(tmb)
  phi_vars <- setdiff(names(base), rnd)
  ir_spec <- torch_ir_phi_spec(phi_vars, tmb, model$ir, par = par, fail = fail)

  # Laplace 常數尾巴
  tail_val <- numeric(0)
  for (v in rnd) {
    pos <- lay$info[[v]]$pos
    miss <- which(is.na(pos))
    if (length(miss) == 0L) next
    pos[miss] <- k + length(tail_val) + seq_along(miss)
    tail_val <- c(tail_val, as.numeric(base[[v]])[miss])
    lay$info[[v]]$pos <- pos
  }
  tail_t <- if (length(tail_val) > 0L) tt(tail_val) else NULL
  psi_build <- unlist(lapply(rnd, \(v) as.numeric(base[[v]])[model$idx[[v]]]), use.names = FALSE)
  psi_full <- function(b_t) if (is.null(tail_t)) b_t else torch_cat(list(b_t, tail_t))

  phi_t <- function(p, grad = FALSE) {
    p_t <- tt(unname(as.numeric(p)))$requires_grad_(grad)
    torch_ir_unpack_phi(p_t, ir_spec)
  }

  # 建構稀疏基底向量：ψ_0、ψ_{p, 1..d_p}、ψ_{i, 1..d_i}
  n_comp <- part$n_comp
  n_p <- part$n_p
  n_i <- part$n_i
  d_p <- part$d_p
  d_i <- part$d_i
  m_max <- part$m_max

  psi_zero_t <- psi_full(tt(numeric(k)))
  psi_p_basis <- lapply(seq_len(d_p), \(kk) {
    v <- numeric(k)
    e <- part$p_elem_mat[, kk]
    v[e[e > 0L]] <- 1
    psi_full(tt(v))
  })
  psi_i_basis <- lapply(seq_len(d_i), \(ll) {
    v <- numeric(k)
    for (b in seq_len(n_i)) {
      if (part$i_blk_dim[b] >= ll) {
        g <- part$i_comp[b]
        pos_g <- part$i_blk_pos[b, ll]
        el <- part$i_elem_mat[g, pos_g]
        if (el > 0L) v[el] <- 1
      }
    }
    psi_full(tt(v))
  })

  # 掃描 prep$lines，建立列分塊 blocks（每塊 <= row_chunk 列）與全域求值器 gl
  shared <- new.env()
  tdist <- make_t_dist(NULL)
  ph0 <- phi_t(par, grad = FALSE)$ph
  blocks <- list()
  glob_ids <- integer(0)
  mixed_glob <- logical(0)
  for (q in seq_along(prep$lines)) {
    l <- prep$lines[[q]]
    if (l$glob) {
      glob_ids <- c(glob_ids, q)
      mixed_glob <- c(mixed_glob, FALSE)
      next
    }
    rows_all <- which(l$unit <= n_unit_all)
    if (length(rows_all) < l$n) {
      glob_ids <- c(glob_ids, q)
      mixed_glob <- c(mixed_glob, TRUE)
    }
    if (length(rows_all) == 0L) next
    fam_name <- sub("^\\.d_", "", as.character(l$dens[[1]]))
    if (!fam_name %in% schur_fams) {
      fail(sprintf("unsupported distribution family `%s`", fam_name))
    }
    mc <- match.call(tdist[[fam_name]], l$dens)
    args <- as.list(mc)[-1]
    x_expr <- args[["x"]]
    is_prior <- any(all.vars(x_expr) %in% rnd)
    if (is_prior && fam_name != "dnorm") {
      fail(sprintf("latent variable prior uses unsupported family `%s`", fam_name))
    }
    eta_expr <- if (fam_name == "dnorm") args[["mean"]] else args[["eta"]]
    if (is.null(eta_expr)) fail("missing linear predictor expression")
    sd_expr <- if (fam_name == "dnorm") args[["sd"]] else NULL
    size_expr <- if (fam_name == "dbin_logit") args[["size"]] else NULL
    # 切點欄是沒有名字的引數（.d_dordlogit_cols(x =, eta =, cut[...,1], cut[...,2], ...)）。
    # 2026-12-13 更正：舊版用 args[setdiff(names(args), c("x", "eta"))]，空名字只留下 args[""] = NULL，
    # 使 k_cat 永遠是 2、求值失敗，GRM 交叉模型一律退回慢速一般 Laplace。改用位置選取。
    cuts_exprs <- if (fam_name == "dordlogit_cols") args[!(names(args) %in% c("x", "eta"))] else NULL

    # 按 row_chunk 切分大行
    n_tot <- length(rows_all)
    n_sub <- as.integer(ceiling(n_tot / row_chunk))
    for (sb in seq_len(n_sub)) {
      lo <- (sb - 1L) * row_chunk + 1L
      hi <- min(sb * row_chunk, n_tot)
      rows <- rows_all[lo:hi]
      n_r <- length(rows)

      # 構造此小塊的張量求值器
      if (fam_name == "dnorm") {
        if (is_prior) {
          s_expr <- call("-", x_expr, eta_expr)
          y_t <- NULL
          neg_eta <- FALSE
        } else {
          if (length(intersect(all.vars(x_expr), phi_vars)) > 0L) {
            s_expr <- call("-", x_expr, eta_expr)
            y_t <- NULL
            neg_eta <- FALSE
          } else {
            ev_x <- schur_arg_evaluator(prep, lay, shared, q, rows)
            y_t <- with_no_grad(ev_x$eval_tensor(psi_zero_t, ph0, x_expr)$detach())
            s_expr <- eta_expr
            neg_eta <- TRUE
          }
        }
        ev_sd <- schur_arg_evaluator(prep, lay, shared, q, rows)
      } else {
        ev_x <- schur_arg_evaluator(prep, lay, shared, q, rows)
        y_raw <- with_no_grad(as.numeric(ev_x$eval_tensor(psi_zero_t, ph0, x_expr)$detach()))
        y_t <- tt(y_raw)
        s_expr <- eta_expr
        neg_eta <- FALSE
        ev_sd <- NULL
      }
      ev_s <- schur_arg_evaluator(prep, lay, shared, q, rows)

      # 探測此小塊實際觸及的 p 區塊與 i 區塊（利用 gcache）
      with_no_grad(ev_s$eval_tensor(psi_zero_t, ph0, s_expr))
      p_blk <- integer(n_r)
      i_blk <- integer(n_r)
      for (gc_item in ev_s$st$gcache) {
        pos <- gc_item$pos
        valid <- pos <= k
        if (!any(valid)) next
        sd_v <- part$elem_side[pos[valid]]
        lb_v <- part$elem_local_blk[pos[valid]]
        idx_p <- which(valid)[sd_v == 1L]
        if (length(idx_p) > 0L) {
          lbl_p <- lb_v[sd_v == 1L]
          conflict_p <- p_blk[idx_p] != 0L & p_blk[idx_p] != lbl_p
          if (any(conflict_p)) fail("a row couples two distinct p-side blocks")
          p_blk[idx_p] <- lbl_p
        }
        idx_i <- which(valid)[sd_v == 2L]
        if (length(idx_i) > 0L) {
          lbl_i <- lb_v[sd_v == 2L]
          conflict_i <- i_blk[idx_i] != 0L & i_blk[idx_i] != lbl_i
          if (any(conflict_i)) fail("a row couples two distinct i-side blocks")
          i_blk[idx_i] <- lbl_i
        }
      }
      both <- p_blk > 0L & i_blk > 0L
      if (any(both) && any(part$p_comp[p_blk[both]] != part$i_comp[i_blk[both]])) {
        fail("a row couples blocks from different connected components")
      }
      has_p <- any(p_blk > 0L)
      has_i <- any(i_blk > 0L)
      if (!has_p && !has_i) fail("a non-global block touches no Laplace elements")

      # 預先計算此小塊的散射與索引張量
      p_row_idx <- which(p_blk > 0L)
      i_row_idx <- which(i_blk > 0L)
      both_idx <- which(both)
      p_all_rows <- length(p_row_idx) == n_r
      i_all_rows <- length(i_row_idx) == n_r
      both_all_rows <- length(both_idx) == n_r

      p_blk_t <- if (has_p) tl(p_blk[p_row_idx]) else NULL
      p_row_t <- if (has_p && !p_all_rows) tl(p_row_idx) else NULL
      i_blk_t <- if (has_i) tl(i_blk[i_row_idx]) else NULL
      i_row_t <- if (has_i && !i_all_rows) tl(i_row_idx) else NULL
      both_row_t <- if (length(both_idx) > 0L && !both_all_rows) tl(both_idx) else NULL

      # i 側對應到扁平 (g, m) 的 1-based 索引（長度 = length(i_row_idx)，維度 [n_i_rows, d_i]）
      i_comp_sub <- if (has_i) part$i_comp[i_blk[i_row_idx]] else integer(0)
      i_pos_sub <- if (has_i) part$i_blk_pos[i_blk[i_row_idx], , drop = FALSE] else matrix(0L, 0L, d_i)
      i_flat_idx_list <- vector("list", d_i)
      i_valid_row_list <- vector("list", d_i)
      if (has_i) {
        for (ll in seq_len(d_i)) {
          ok_l <- i_pos_sub[, ll] > 0L
          if (!all(ok_l)) i_valid_row_list[[ll]] <- tl(which(ok_l))
          if (any(ok_l)) {
            i_flat_idx_list[[ll]] <- tl((i_comp_sub[ok_l] - 1L) * m_max + i_pos_sub[ok_l, ll])
          }
        }
      }

      # Di 散射扁平索引：[G, m_max, m_max]
      di_scatter <- list()
      if (has_i) {
        for (l1 in seq_len(d_i)) {
          for (l2 in seq_len(d_i)) {
            ok_12 <- i_pos_sub[, l1] > 0L & i_pos_sub[, l2] > 0L
            if (!any(ok_12)) next
            flat_di <- ((i_comp_sub[ok_12] - 1L) * m_max + (i_pos_sub[ok_12, l1] - 1L)) * m_max + i_pos_sub[ok_12, l2]
            di_scatter[[length(di_scatter) + 1L]] <- list(
              l1 = l1, l2 = l2,
              sel = if (all(ok_12)) NULL else tl(which(ok_12)),
              flat_t = tl(flat_di)
            )
          }
        }
      }

      # B 散射扁平索引：[N_p, d_p, m_max]
      b_scatter <- list()
      if (length(both_idx) > 0L) {
        pb_both <- p_blk[both_idx]
        ib_both <- i_blk[both_idx]
        p_dim_both <- part$p_dim[pb_both]
        i_pos_both <- part$i_blk_pos[ib_both, , drop = FALSE]
        for (kk in seq_len(d_p)) {
          for (ll in seq_len(d_i)) {
            ok_kl <- p_dim_both >= kk & i_pos_both[, ll] > 0L
            if (!any(ok_kl)) next
            flat_b <- ((pb_both[ok_kl] - 1L) * d_p + (kk - 1L)) * m_max + i_pos_both[ok_kl, ll]
            b_scatter[[length(b_scatter) + 1L]] <- list(
              kk = kk, ll = ll,
              sel = if (all(ok_kl)) NULL else tl(which(ok_kl)),
              flat_t = tl(flat_b)
            )
          }
        }
      }

      # Dp 散射扁平索引：[N_p, d_p, d_p]
      dp_scatter <- list()
      if (has_p) {
        pb_sub <- p_blk[p_row_idx]
        p_dim_sub <- part$p_dim[pb_sub]
        for (k1 in seq_len(d_p)) {
          for (k2 in seq_len(d_p)) {
            ok_12 <- p_dim_sub >= k1 & p_dim_sub >= k2
            if (!any(ok_12)) next
            flat_dp <- ((pb_sub[ok_12] - 1L) * d_p + (k1 - 1L)) * d_p + k2
            dp_scatter[[length(dp_scatter) + 1L]] <- list(
              k1 = k1, k2 = k2,
              sel = if (all(ok_12)) NULL else tl(which(ok_12)),
              flat_t = tl(flat_dp)
            )
          }
        }
      }

      # 額外分配參數
      size_t <- NULL
      lc_t <- NULL
      ev_cuts <- NULL
      idx_hi_t <- NULL
      idx_lo_t <- NULL
      is_first_t <- NULL
      is_last_t <- NULL
      is_mid_t <- NULL
      not_first_t <- NULL
      not_last_t <- NULL
      neg_one_t <- NULL
      if (fam_name == "dbin_logit") {
        ev_sz <- schur_arg_evaluator(prep, lay, shared, q, rows)
        sz_raw <- with_no_grad(as.numeric(ev_sz$eval_tensor(psi_zero_t, ph0, size_expr)$detach()))
        size_t <- tt(sz_raw)
        lc_t <- tt(lchoose(sz_raw, y_raw))
      } else if (fam_name == "dordlogit_cols") {
        k_cat <- length(cuts_exprs) + 1L
        y_int <- as.integer(round(y_raw))
        ev_cuts <- lapply(cuts_exprs, \(ce) list(ev = schur_arg_evaluator(prep, lay, shared, q, rows), expr = ce))
        idx_hi_t <- tl(pmin(y_int, k_cat - 1L))$unsqueeze(2L)
        idx_lo_t <- tl(pmax(y_int - 1L, 1L))$unsqueeze(2L)
        is_first_t <- torch_tensor(y_int == 1L, dtype = torch::torch_bool())$clone()
        is_last_t <- torch_tensor(y_int == k_cat, dtype = torch::torch_bool())$clone()
        is_mid_t <- torch_tensor(y_int > 1L & y_int < k_cat, dtype = torch::torch_bool())$clone()
        not_first_t <- tt(as.numeric(y_int > 1L))
        not_last_t <- tt(as.numeric(y_int < k_cat))
        neg_one_t <- tt(rep(-1.0, n_r))
      }

      blk <- list(
        fam_name = fam_name,
        n_r = n_r,
        ev_s = ev_s,
        s_expr = s_expr,
        neg_eta = neg_eta,
        y_t = y_t,
        size_t = size_t,
        lc_t = lc_t,
        ev_sd = ev_sd,
        sd_expr = sd_expr,
        ev_cuts = ev_cuts,
        idx_hi_t = idx_hi_t,
        idx_lo_t = idx_lo_t,
        is_first_t = is_first_t,
        is_last_t = is_last_t,
        is_mid_t = is_mid_t,
        not_first_t = not_first_t,
        not_last_t = not_last_t,
        neg_one_t = neg_one_t,
        has_p = has_p,
        has_i = has_i,
        has_both = length(both_idx) > 0L,
        p_blk = p_blk,
        i_blk = i_blk,
        p_all_rows = p_all_rows,
        i_all_rows = i_all_rows,
        both_all_rows = both_all_rows,
        p_blk_t = p_blk_t,
        p_row_t = p_row_t,
        i_blk_t = i_blk_t,
        i_row_t = i_row_t,
        both_row_t = both_row_t,
        i_comp_t = if (has_i) tl(i_comp_sub) else NULL,
        i_pos_sub = i_pos_sub,
        i_flat_idx_list = i_flat_idx_list,
        i_valid_row_list = i_valid_row_list,
        dp_scatter = dp_scatter,
        di_scatter = di_scatter,
        b_scatter = b_scatter
      )
      blocks[[length(blocks) + 1L]] <- blk
    }
  }

  # 全域行求值器（同 torch_chunks）
  gl <- NULL
  if (length(glob_ids) > 0L) {
    if (!any(mixed_glob)) {
      gl <- torch_evaluator(prep, lay, shared, glob_ids)
    } else {
      prep_g <- prep
      for (idx_m in which(mixed_glob)) prep_g$lines[[glob_ids[idx_m]]]$glob <- TRUE
      rows_g <- lapply(glob_ids, \(li) which(prep$lines[[li]]$unit == n_unit_all + 1L))
      gl <- torch_evaluator(prep_g, lay, shared, glob_ids, rows_g)
    }
  }

  # ---- 從小塊提取 (c_r, G_p, G_i, aux) 的輔助函數（支援 autograd 與 no_grad）----
  eval_block_cg <- function(blk, ph) {
    c0 <- blk$ev_s$eval_tensor(psi_zero_t, ph, blk$s_expr)
    gp_list <- NULL
    if (blk$has_p) {
      gp_list <- vector("list", d_p)
      for (kk in seq_len(d_p)) {
        ek <- blk$ev_s$eval_tensor(psi_p_basis[[kk]], ph, blk$s_expr) - c0
        gp_list[[kk]] <- if (blk$neg_eta) -ek else ek
      }
      g_p <- torch_stack(gp_list, dim = 2L)
    } else {
      g_p <- NULL
    }
    gi_list <- NULL
    if (blk$has_i) {
      gi_list <- vector("list", d_i)
      for (ll in seq_len(d_i)) {
        el <- blk$ev_s$eval_tensor(psi_i_basis[[ll]], ph, blk$s_expr) - c0
        gi_list[[ll]] <- if (blk$neg_eta) -el else el
      }
      g_i <- torch_stack(gi_list, dim = 2L)
    } else {
      g_i <- NULL
    }
    c_vec <- if (blk$neg_eta) blk$y_t - c0 else c0
    aux <- list()
    if (blk$fam_name == "dnorm") {
      aux$sd <- blk$ev_sd$eval_tensor(psi_zero_t, ph, blk$sd_expr)
    } else if (blk$fam_name == "dordlogit_cols") {
      aux$cuts <- lapply(blk$ev_cuts, \(ec) ec$ev$eval_tensor(psi_zero_t, ph, ec$expr))
    }
    list(c = c_vec, g_p = g_p, g_i = g_i, aux = aux)
  }

  # ---- 建置期線性驗證閘門：2 組隨機 (b, φ) 相對誤差 <= 1e-12 ----
  verify_linear <- function() {
    old_seed <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
    on.exit({
      if (!is.null(old_seed)) assign(".Random.seed", old_seed, envir = globalenv())
    }, add = TRUE)
    set.seed(20261208L)
    with_no_grad({
      for (trial in seq_len(2L)) {
        b_rand <- stats::runif(k, -0.5, 0.5)
        p_rand <- if (n_par > 0L) as.numeric(par) + stats::runif(n_par, -0.05, 0.05) else numeric(0)
        psi_r <- psi_full(tt(b_rand))
        ph_r <- phi_t(p_rand, grad = FALSE)$ph
        bp_mat <- matrix(0, n_p, d_p)
        for (kk in seq_len(d_p)) {
          e <- part$p_elem_mat[, kk]
          bp_mat[e > 0L, kk] <- b_rand[e[e > 0L]]
        }
        bp_t <- tt(bp_mat)
        bi_mat <- matrix(0, n_comp, m_max)
        for (mm in seq_len(m_max)) {
          e <- part$i_elem_mat[, mm]
          bi_mat[e > 0L, mm] <- b_rand[e[e > 0L]]
        }
        bi_flat_t <- tt(as.vector(t(bi_mat)))
        for (blk in blocks) {
          cg <- eval_block_cg(blk, ph_r)
          s_dir <- blk$ev_s$eval_tensor(psi_r, ph_r, blk$s_expr)
          if (blk$neg_eta) s_dir <- blk$y_t - s_dir
          s_lin <- cg$c
          if (blk$has_p) {
            bp_r <- bp_t$index_select(1L, blk$p_blk_t)
            gp_r <- if (blk$p_all_rows) cg$g_p else cg$g_p$index_select(1L, blk$p_row_t)
            contrib_p <- torch_sum(gp_r * bp_r, dim = 2L)
            s_lin <- if (blk$p_all_rows) s_lin + contrib_p else s_lin$index_add(1L, blk$p_row_t, contrib_p)
          }
          if (blk$has_i) {
            gi_r <- if (blk$i_all_rows) cg$g_i else cg$g_i$index_select(1L, blk$i_row_t)
            contrib_i <- torch_zeros(nrow(blk$i_pos_sub), dtype = dt64())
            for (ll in seq_len(d_i)) {
              f_idx <- blk$i_flat_idx_list[[ll]]
              if (is.null(f_idx)) next
              v_row <- blk$i_valid_row_list[[ll]]
              bi_l <- bi_flat_t$index_select(1L, f_idx)
              gl_l <- if (is.null(v_row)) gi_r[, ll] else gi_r[, ll]$index_select(1L, v_row)
              term <- gl_l * bi_l
              contrib_i <- if (is.null(v_row)) contrib_i + term else contrib_i$index_add(1L, v_row, term)
            }
            s_lin <- if (blk$i_all_rows) s_lin + contrib_i else s_lin$index_add(1L, blk$i_row_t, contrib_i)
          }
          v_dir <- as.numeric(s_dir)
          v_lin <- as.numeric(s_lin)
          rel_err <- max(abs(v_dir - v_lin)) / max(1, max(abs(v_dir)))
          if (!is.finite(rel_err) || rel_err > 1e-12) {
            fail(sprintf("nonlinear dependence on latent variables (rel err %.3e)", rel_err))
          }
          if (blk$fam_name == "dnorm") {
            sd_r <- as.numeric(blk$ev_sd$eval_tensor(psi_r, ph_r, blk$sd_expr))
            sd_0 <- as.numeric(cg$aux$sd)
            if (max(abs(sd_r - sd_0)) / max(1, max(abs(sd_0))) > 1e-12) {
              fail("normal sd depends on latent variables")
            }
          } else if (blk$fam_name == "dordlogit_cols") {
            for (ci in seq_along(blk$ev_cuts)) {
              c_r <- as.numeric(blk$ev_cuts[[ci]]$ev$eval_tensor(psi_r, ph_r, blk$ev_cuts[[ci]]$expr))
              c_0 <- as.numeric(cg$aux$cuts[[ci]])
              if (max(abs(c_r - c_0)) / max(1, max(abs(c_0))) > 1e-12) {
                fail("ordinal cutpoint depends on latent variables")
              }
            }
          }
        }
      }
    })
  }
  verify_linear()

  # ---- 常數輔助張量（padding 遮罩、單位矩陣、元件映射）----
  p_comp_t <- tl(part$p_comp)
  p_idx_by_comp <- lapply(seq_len(n_comp), \(g) tl(which(part$p_comp == g)))
  eye_dp <- torch_eye(d_p, dtype = dt64())
  eye_m <- torch_eye(m_max, dtype = dt64())
  p_pad_mask <- matrix(0, n_p, d_p)
  for (a in seq_len(n_p)) if (part$p_dim[a] < d_p) p_pad_mask[a, (part$p_dim[a] + 1L):d_p] <- 1
  p_pad_t <- tt(p_pad_mask)
  p_act_t <- tt(1 - p_pad_mask)

  i_pad_mask <- matrix(0, n_comp, m_max)
  for (g in seq_len(n_comp)) if (part$m_comp[g] < m_max) i_pad_mask[g, (part$m_comp[g] + 1L):m_max] <- 1
  i_pad_t <- tt(i_pad_mask)
  i_act_t <- tt(1 - i_pad_mask)

  # b（R 向量，長度 k）<-> (bp_t [N_p, d_p], bi_t [G, m_max]) 轉換
  p_elem_pos <- which(part$p_elem_mat > 0L)
  p_elem_k <- part$p_elem_mat[p_elem_pos]
  i_elem_pos <- which(part$i_elem_mat > 0L)
  i_elem_k <- part$i_elem_mat[i_elem_pos]

  unpack_b <- function(b_vec) {
    bp_m <- matrix(0, n_p, d_p)
    bp_m[p_elem_pos] <- b_vec[p_elem_k]
    bi_m <- matrix(0, n_comp, m_max)
    bi_m[i_elem_pos] <- b_vec[i_elem_k]
    list(bp = tt(bp_m), bi = tt(bi_m))
  }
  pack_b <- function(bp_t, bi_t) {
    b_out <- numeric(k)
    bp_m <- matrix(as.array(bp_t), n_p, d_p)
    bi_m <- matrix(as.array(bi_t), n_comp, m_max)
    b_out[p_elem_k] <- bp_m[p_elem_pos]
    b_out[i_elem_k] <- bi_m[i_elem_pos]
    b_out
  }

  # 給定已快取的 cg_list 與 (bp_t, bi_t)，算單小塊的 s_r
  block_s <- function(blk, cg, bp_t, bi_flat_t) {
    s <- cg$c
    if (blk$has_p) {
      bp_r <- bp_t$index_select(1L, blk$p_blk_t)
      gp_r <- if (blk$p_all_rows) cg$g_p else cg$g_p$index_select(1L, blk$p_row_t)
      cp <- torch_sum(gp_r * bp_r, dim = 2L)
      s <- if (blk$p_all_rows) s + cp else s$index_add(1L, blk$p_row_t, cp)
    }
    if (blk$has_i) {
      gi_r <- if (blk$i_all_rows) cg$g_i else cg$g_i$index_select(1L, blk$i_row_t)
      ci <- torch_zeros(nrow(blk$i_pos_sub), dtype = dt64())
      for (ll in seq_len(d_i)) {
        f_idx <- blk$i_flat_idx_list[[ll]]
        if (is.null(f_idx)) next
        v_row <- blk$i_valid_row_list[[ll]]
        bi_l <- bi_flat_t$index_select(1L, f_idx)
        gl_l <- if (is.null(v_row)) gi_r[, ll] else gi_r[, ll]$index_select(1L, v_row)
        term <- gl_l * bi_l
        ci <- if (is.null(v_row)) ci + term else ci$index_add(1L, v_row, term)
      }
      s <- if (blk$i_all_rows) s + ci else s$index_add(1L, blk$i_row_t, ci)
    }
    s
  }

  # 計算純量 f(b)（線搜尋用，在 with_no_grad 內呼叫）
  eval_f_cached <- function(cg_list, bp_t, bi_t) {
    bi_flat_t <- bi_t$reshape(-1L)
    tot_ll <- 0
    for (bi_idx in seq_along(blocks)) {
      blk <- blocks[[bi_idx]]
      cg <- cg_list[[bi_idx]]
      s <- block_s(blk, cg, bp_t, bi_flat_t)
      dr <- schur_fam_derivs(blk, s, cg$aux, need_d3 = FALSE)
      tot_ll <- tot_ll + as.numeric(torch_sum(dr$ll))
    }
    -tot_ll
  }

  # 組裝 (f, g_p, g_i, D_p, D_i, B)（在 with_no_grad 內呼叫）
  eval_fgh_cached <- function(cg_list, bp_t, bi_t) {
    bi_flat_t <- bi_t$reshape(-1L)
    tot_ll <- 0
    gp_acc <- torch_zeros(c(n_p, d_p), dtype = dt64())
    gi_flat <- torch_zeros(n_comp * m_max, dtype = dt64())
    dp_flat <- torch_zeros(n_p * d_p * d_p, dtype = dt64())
    di_flat <- torch_zeros(n_comp * m_max * m_max, dtype = dt64())
    b_flat <- torch_zeros(n_p * d_p * m_max, dtype = dt64())

    for (bi_idx in seq_along(blocks)) {
      blk <- blocks[[bi_idx]]
      cg <- cg_list[[bi_idx]]
      s <- block_s(blk, cg, bp_t, bi_flat_t)
      dr <- schur_fam_derivs(blk, s, cg$aux, need_d3 = FALSE)
      tot_ll <- tot_ll + as.numeric(torch_sum(dr$ll))
      w_neg <- -dr$d2
      g1_neg <- -dr$d1

      if (blk$has_p) {
        g1_p <- if (blk$p_all_rows) g1_neg else g1_neg$index_select(1L, blk$p_row_t)
        w_p <- if (blk$p_all_rows) w_neg else w_neg$index_select(1L, blk$p_row_t)
        gp_r <- if (blk$p_all_rows) cg$g_p else cg$g_p$index_select(1L, blk$p_row_t)
        gp_acc$index_add_(1L, blk$p_blk_t, gp_r * g1_p$unsqueeze(2L))
        for (sc in blk$dp_scatter) {
          val <- if (is.null(sc$sel)) {
            w_p * gp_r[, sc$k1] * gp_r[, sc$k2]
          } else {
            w_p$index_select(1L, sc$sel) * gp_r[, sc$k1]$index_select(1L, sc$sel) *
              gp_r[, sc$k2]$index_select(1L, sc$sel)
          }
          dp_flat$index_add_(1L, sc$flat_t, val)
        }
      }
      if (blk$has_i) {
        g1_i <- if (blk$i_all_rows) g1_neg else g1_neg$index_select(1L, blk$i_row_t)
        w_i <- if (blk$i_all_rows) w_neg else w_neg$index_select(1L, blk$i_row_t)
        gi_r <- if (blk$i_all_rows) cg$g_i else cg$g_i$index_select(1L, blk$i_row_t)
        for (ll in seq_len(d_i)) {
          f_idx <- blk$i_flat_idx_list[[ll]]
          if (is.null(f_idx)) next
          v_row <- blk$i_valid_row_list[[ll]]
          val <- if (is.null(v_row)) {
            g1_i * gi_r[, ll]
          } else {
            g1_i$index_select(1L, v_row) * gi_r[, ll]$index_select(1L, v_row)
          }
          gi_flat$index_add_(1L, f_idx, val)
        }
        for (sc in blk$di_scatter) {
          val <- if (is.null(sc$sel)) {
            w_i * gi_r[, sc$l1] * gi_r[, sc$l2]
          } else {
            w_i$index_select(1L, sc$sel) * gi_r[, sc$l1]$index_select(1L, sc$sel) *
              gi_r[, sc$l2]$index_select(1L, sc$sel)
          }
          di_flat$index_add_(1L, sc$flat_t, val)
        }
      }
      if (blk$has_both) {
        w_b <- if (blk$both_all_rows) w_neg else w_neg$index_select(1L, blk$both_row_t)
        gp_b <- if (blk$both_all_rows) cg$g_p else cg$g_p$index_select(1L, blk$both_row_t)
        gi_b <- if (blk$both_all_rows) cg$g_i else cg$g_i$index_select(1L, blk$both_row_t)
        for (sc in blk$b_scatter) {
          val <- if (is.null(sc$sel)) {
            w_b * gp_b[, sc$kk] * gi_b[, sc$ll]
          } else {
            w_b$index_select(1L, sc$sel) * gp_b[, sc$kk]$index_select(1L, sc$sel) *
              gi_b[, sc$ll]$index_select(1L, sc$sel)
          }
          b_flat$index_add_(1L, sc$flat_t, val)
        }
      }
    }

    # padding 位置：梯度為 0，對角線補 1（確保正定且 log(1) = 0）
    gp_acc <- gp_acc * p_act_t
    gi_acc <- gi_flat$reshape(c(n_comp, m_max)) * i_act_t
    dp_t <- dp_flat$reshape(c(n_p, d_p, d_p)) + torch_diag_embed_(p_pad_t, eye_dp)
    di_t <- di_flat$reshape(c(n_comp, m_max, m_max)) + torch_diag_embed_(i_pad_t, eye_m)
    b_t <- b_flat$reshape(c(n_p, d_p, m_max))
    list(f = -tot_ll, gp = gp_acc, gi = gi_acc, dp = dp_t, di = di_t, b = b_t)
  }

  # ---- Schur 補數分解與求解（支援 G = 1 與 G > 1）----
  schur_factor <- function(dp_t, di_t, b_t) {
    ch_p <- linalg_cholesky_ex(dp_t)
    if (any(as.integer(ch_p[[2]]) != 0L)) return(list(ok = FALSE, why = "Dp not PD"))
    lp <- ch_p[[1]]
    # W = L_p^{-1} B，形狀 [N_p, d_p, m_max]
    w <- torch::linalg_solve_triangular(lp, b_t, upper = FALSE)
    wtw <- torch_matmul(w$transpose(2L, 3L), w)
    if (n_comp == 1L) {
      s_mat <- di_t - torch_sum(wtw, dim = 1L, keepdim = TRUE)
    } else {
      s_acc <- torch_zeros(c(n_comp, m_max, m_max), dtype = dt64())
      s_acc$index_add_(1L, p_comp_t, wtw)
      s_mat <- di_t - s_acc
    }
    # 強制對稱化：S <- 0.5 * (S + S^T)
    s_mat <- (s_mat + s_mat$transpose(2L, 3L)) * 0.5
    ch_s <- linalg_cholesky_ex(s_mat)
    if (any(as.integer(ch_s[[2]]) != 0L)) return(list(ok = FALSE, why = "S not PD"))
    ls <- ch_s[[1]]
    list(ok = TRUE, lp = lp, ls = ls)
  }

  schur_solve <- function(fac, b_t, rhs_p, rhs_i) {
    # y_p = D_p^{-1} rhs_p
    yp <- torch::torch_cholesky_solve(rhs_p$unsqueeze(3L), fac$lp)$squeeze(3L)
    # r_i = rhs_i - sum_{a in g} B_a^T y_{p, a}
    bty <- torch_matmul(b_t$transpose(2L, 3L), yp$unsqueeze(3L))$squeeze(3L)
    if (n_comp == 1L) {
      ri <- rhs_i - torch_sum(bty, dim = 1L, keepdim = TRUE)
    } else {
      bty_acc <- torch_zeros(c(n_comp, m_max), dtype = dt64())
      bty_acc$index_add_(1L, p_comp_t, bty)
      ri <- rhs_i - bty_acc
    }
    di_sol <- torch::torch_cholesky_solve(ri$unsqueeze(3L), fac$ls)$squeeze(3L)
    # dp_sol = y_p - D_p^{-1} (B di_sol)
    di_for_p <- if (n_comp == 1L) {
      di_sol$expand(c(n_p, m_max))
    } else {
      di_sol$index_select(1L, p_comp_t)
    }
    bdi <- torch_matmul(b_t, di_for_p$unsqueeze(3L))
    dp_sol <- yp - torch::torch_cholesky_solve(bdi, fac$lp)$squeeze(3L)
    list(dp = dp_sol * p_act_t, di = di_sol * i_act_t)
  }

  # 分塊殘差 r = g - H * step（迭代精修用）
  schur_residual <- function(dp_t, di_t, b_t, gp, gi, sp, si) {
    si_for_p <- if (n_comp == 1L) si$expand(c(n_p, m_max)) else si$index_select(1L, p_comp_t)
    hsp <- torch_matmul(dp_t, sp$unsqueeze(3L))$squeeze(3L) +
      torch_matmul(b_t, si_for_p$unsqueeze(3L))$squeeze(3L)
    btsp <- torch_matmul(b_t$transpose(2L, 3L), sp$unsqueeze(3L))$squeeze(3L)
    if (n_comp == 1L) {
      btsp_g <- torch_sum(btsp, dim = 1L, keepdim = TRUE)
    } else {
      btsp_g <- torch_zeros(c(n_comp, m_max), dtype = dt64())
      btsp_g$index_add_(1L, p_comp_t, btsp)
    }
    hsi <- btsp_g + torch_matmul(di_t, si$unsqueeze(3L))$squeeze(3L)
    list(rp = (gp - hsp) * p_act_t, ri = (gi - hsi) * i_act_t)
  }

  # ---- 補丁 3：雙側共用純量阻尼 Newton 方向 ----
  schur_newton_dir <- function(ev, tau0) {
    dp_diag <- torch_diagonal(ev$dp, dim1 = 2L, dim2 = 3L)$abs()
    di_diag <- torch_diagonal(ev$di, dim1 = 2L, dim2 = 3L)$abs()
    max_diag <- max(as.numeric(dp_diag$max()), as.numeric(di_diag$max()), 1)
    for (scale_kind in c("diag", "max")) {
      if (scale_kind == "diag") {
        sc_p <- torch::torch_clamp(dp_diag, min = 1) * p_act_t
        sc_i <- torch::torch_clamp(di_diag, min = 1) * i_act_t
      } else {
        sc_p <- p_act_t * max_diag
        sc_i <- i_act_t * max_diag
      }
      tau <- tau0
      for (attempt in seq_len(12L)) {
        if (tau > 0) {
          dp_try <- ev$dp + torch_diag_embed_(sc_p * tau, eye_dp)
          di_try <- ev$di + torch_diag_embed_(sc_i * tau, eye_m)
        } else {
          dp_try <- ev$dp
          di_try <- ev$di
        }
        fac <- schur_factor(dp_try, di_try, ev$b)
        if (fac$ok) {
          sol <- schur_solve(fac, ev$b, ev$gp, ev$gi)
          dec <- as.numeric(torch_sum(ev$gp * sol$dp) + torch_sum(ev$gi * sol$di))
          fin_ok <- is.finite(dec) && dec > 0 &&
            as.logical(torch::torch_isfinite(sol$dp)$all()) &&
            as.logical(torch::torch_isfinite(sol$di)$all())
          if (fin_ok) {
            return(list(ok = TRUE, sp = sol$dp, si = sol$di, dec = dec, tau = tau, fac = fac))
          }
        }
        tau <- if (tau == 0) 1e-8 else tau * 10
      }
    }
    list(ok = FALSE)
  }

  glob_f <- function(ph) {
    if (is.null(gl)) return(0)
    with_no_grad(-as.numeric(gl$eval(psi_full(tt(psi_build)), ph)$glob))
  }

  stats <- new.env()
  for (nm in c("n_fn", "n_gr", "n_inner", "n_newton", "n_hess", "n_stall_stop", "n_fail", "n_refine")) {
    stats[[nm]] <- 0L
  }
  stats$sec_fn <- 0
  stats$sec_gr <- 0
  stats$itrace <- list()

  inner_tol <- 1e-8
  tol_now <- function() getOption("jaba.torch_inner_tol", inner_tol)

  # 內層單一起點求解
  inner_from <- function(cg_list, b0, tol) {
    with_no_grad({
      ub <- unpack_b(b0)
      bp_t <- ub$bp
      bi_t <- ub$bi
      tau <- 0
      g_prev <- Inf
      n_stall <- 0L
      floor_flag <- FALSE
      steps <- 0L

      for (it in seq_len(200L)) {
        ev <- eval_fgh_cached(cg_list, bp_t, bi_t)
        stats$n_hess <- stats$n_hess + 1L
        if (!is.finite(ev$f) ||
            !as.logical(torch::torch_isfinite(ev$gp)$all()) ||
            !as.logical(torch::torch_isfinite(ev$gi)$all())) {
          return(list(ok = FALSE, why = "not finite"))
        }
        gmax <- max(as.numeric(ev$gp$abs()$max()), as.numeric(ev$gi$abs()$max()))

        # 收斂或浮點底判停 -> 眾數閘門：必以 tau = 0 重算真 H 驗證正定
        if (gmax <= tol || floor_flag) {
          fac0 <- schur_factor(ev$dp, ev$di, ev$b)
          if (!fac0$ok) {
            return(list(ok = FALSE, why = "the inner Hessian is not positive definite"))
          }
          dg_p <- torch_diagonal(fac0$lp, dim1 = 2L, dim2 = 3L)
          dg_s <- torch_diagonal(fac0$ls, dim1 = 2L, dim2 = 3L)
          half_ld <- as.numeric(torch_sum(torch_log(dg_p)) + torch_sum(torch_log(dg_s)))
          if (!is.finite(half_ld)) {
            return(list(ok = FALSE, why = "the inner Hessian is not positive definite"))
          }
          return(list(
            ok = TRUE,
            b = pack_b(bp_t, bi_t),
            bp = bp_t$detach(),
            bi = bi_t$detach(),
            f = ev$f,
            half_ld = half_ld,
            steps = steps,
            floor = floor_flag,
            gmax = gmax,
            ev = ev,
            fac = fac0
          ))
        }

        nd <- schur_newton_dir(ev, tau)
        if (!nd$ok) return(list(ok = FALSE, why = "no descent step"))
        sp <- nd$sp
        si <- nd$si
        dec <- nd$dec
        tau_used <- nd$tau

        # 迭代精修：僅在 tau == 0 且 gmax < 1e-4 時檢查分塊殘差
        if (tau_used == 0 && gmax < 1e-4) {
          res1 <- schur_residual(ev$dp, ev$di, ev$b, ev$gp, ev$gi, sp, si)
          rmax1 <- max(as.numeric(res1$rp$abs()$max()), as.numeric(res1$ri$abs()$max()))
          if (is.finite(rmax1) && rmax1 > 1e-8 * gmax) {
            corr <- schur_solve(nd$fac, ev$b, res1$rp, res1$ri)
            sp2 <- sp + corr$dp
            si2 <- si + corr$di
            res2 <- schur_residual(ev$dp, ev$di, ev$b, ev$gp, ev$gi, sp2, si2)
            rmax2 <- max(as.numeric(res2$rp$abs()$max()), as.numeric(res2$ri$abs()$max()))
            dec2 <- as.numeric(torch_sum(ev$gp * sp2) + torch_sum(ev$gi * si2))
            if (is.finite(rmax2) && rmax2 < rmax1 && is.finite(dec2) && dec2 > 0) {
              sp <- sp2
              si <- si2
              dec <- dec2
              stats$n_refine <- stats$n_refine + 1L
            }
          }
        }

        # 浮點底停止（Z1b-fix）
        stalled <- (tau_used == 0) &&
          (dec * 0.5 < 64 * .Machine$double.eps * max(1, abs(ev$f))) &&
          (gmax > 0.5 * g_prev)
        n_stall <- if (stalled) n_stall + 1L else 0L
        if (n_stall >= 2L) {
          if (gmax > sqrt(tol)) {
            return(list(ok = FALSE, why = "stalled at floating-point floor with large gradient"))
          }
          floor_flag <- TRUE
          stats$n_stall_stop <- stats$n_stall_stop + 1L
          next
        }

        # 全域線搜尋：a = 1 起最多減半 30 次
        a_step <- 1
        accepted <- FALSE
        for (ls_it in seq_len(30L)) {
          bp_try <- bp_t - sp * a_step
          bi_try <- bi_t - si * a_step
          f_try <- eval_f_cached(cg_list, bp_try, bi_try)
          if (is.finite(f_try) && f_try <= ev$f + 1e-10 * abs(ev$f)) {
            bp_t <- bp_try
            bi_t <- bi_try
            accepted <- TRUE
            break
          }
          a_step <- a_step * 0.5
        }
        stats$n_newton <- stats$n_newton + 1L
        steps <- steps + 1L
        if (accepted) {
          g_prev <- gmax
          tau <- if (tau_used > 0) tau_used / 100 else 0
          if (tau < 1e-8) tau <- 0
        } else {
          tau <- if (tau_used == 0) 1e-4 else tau_used * 100
          if (tau > 1e8) return(list(ok = FALSE, why = "the line search failed"))
        }
      }
      list(ok = FALSE, why = "no convergence in 200 steps")
    })
  }

  memo <- new.env(parent = emptyenv())
  memo$b <- psi_build
  memo$key <- NULL

  inner <- function(p) {
    key <- c(as.numeric(p), tol_now())
    if (!is.null(memo$key) && identical(memo$key, key)) return(memo$st)
    stats$n_inner <- stats$n_inner + 1L
    ph <- phi_t(p, grad = FALSE)$ph
    tol <- tol_now()
    cg_list <- with_no_grad(lapply(blocks, \(blk) eval_block_cg(blk, ph)))
    st <- NULL
    for (b0 in list(memo$b, psi_build, numeric(k))) {
      r <- inner_from(cg_list, b0, tol)
      if (isTRUE(r$ok)) {
        r$f_total <- r$f + glob_f(ph)
        r$cg_list <- cg_list
        st <- r
        break
      }
    }
    if (is.null(st)) {
      stats$n_fail <- stats$n_fail + 1L
      st <- list(ok = FALSE)
    }
    stats$itrace[[length(stats$itrace) + 1L]] <- c(
      steps = st$steps %||% NA,
      n_floor = if (isTRUE(st$floor)) 1L else 0L,
      gmax = st$gmax %||% NA,
      ok = st$ok,
      tol = tol
    )
    if (isTRUE(st$ok) && st$gmax > 1e3 * tol) {
      warning(sprintf("jaba.torch: inner Newton stopped at floating-point floor with max |g| = %.3e (tol = %.1e)",
        st$gmax, tol), call. = FALSE)
    }
    if (isTRUE(st$ok) && !isTRUE(st$floor)) memo$b <- st$b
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
    if (!isTRUE(st$ok)) return(NaN)
    v <- st$f_total + st$half_ld - k / 2 * log(2 * pi)
    if (isTRUE(ir_spec$bayes)) {
      pt <- phi_t(p, grad = FALSE)
      if (!is.null(pt$jac_t)) v <- v - as.numeric(pt$jac_t)
    }
    v
  }

  # ---- 補丁 4：外層隱函數梯度（修正後路線 B，零 Cholesky 圖）----
  # 在 detached (Lp_inv, Vp, Vi) 與 attached (c_r, G_p, G_i) 下計算 q_r(φ)
  block_q <- function(blk, g_p, g_i, lp_inv, vp, vi) {
    # 第一項：|| L_{p, p_r}^{-1} G_{r, p} ||_2^2
    q_tot <- torch_zeros(blk$n_r, dtype = dt64())
    # 第二項向量 u = V_p[p_r] G_{r, p} - V_i[g, :, i_off] G_{r, i}，形狀 [n_r, m_max]
    u_vec <- NULL
    if (blk$has_p) {
      gp_r <- if (blk$p_all_rows) g_p else g_p$index_select(1L, blk$p_row_t)
      lpi_r <- lp_inv$index_select(1L, blk$p_blk_t)
      t1_vec <- torch_matmul(lpi_r, gp_r$unsqueeze(3L))$squeeze(3L)
      q1 <- torch_sum(t1_vec$pow(2L), dim = 2L)
      q_tot <- if (blk$p_all_rows) q_tot + q1 else q_tot$index_add(1L, blk$p_row_t, q1)
      vp_r <- vp$index_select(1L, blk$p_blk_t)
      up_r <- torch_matmul(vp_r, gp_r$unsqueeze(3L))$squeeze(3L)
      if (blk$p_all_rows) {
        u_vec <- up_r
      } else {
        u_vec <- torch_zeros(c(blk$n_r, m_max), dtype = dt64())$index_add(1L, blk$p_row_t, up_r)
      }
    }
    if (blk$has_i) {
      gi_r <- if (blk$i_all_rows) g_i else g_i$index_select(1L, blk$i_row_t)
      # 計算 V_i[g_r, :, i_off(i_r)] G_{r, i}，形狀 [n_i_rows, m_max]
      vi_cols_flat <- vi$transpose(2L, 3L)$reshape(c(n_comp * m_max, m_max))
      ui_r <- torch_zeros(c(nrow(blk$i_pos_sub), m_max), dtype = dt64())
      for (ll in seq_len(d_i)) {
        f_idx <- blk$i_flat_idx_list[[ll]]
        if (is.null(f_idx)) next
        v_row <- blk$i_valid_row_list[[ll]]
        vi_col <- vi_cols_flat$index_select(1L, f_idx)
        gl_l <- if (is.null(v_row)) gi_r[, ll] else gi_r[, ll]$index_select(1L, v_row)
        term <- vi_col * gl_l$unsqueeze(2L)
        ui_r <- if (is.null(v_row)) ui_r + term else ui_r$index_add(1L, v_row, term)
      }
      if (is.null(u_vec)) {
        u_vec <- if (blk$i_all_rows) -ui_r else torch_zeros(c(blk$n_r, m_max), dtype = dt64())$index_add(1L, blk$i_row_t, -ui_r)
      } else {
        u_vec <- if (blk$i_all_rows) u_vec - ui_r else u_vec$index_add(1L, blk$i_row_t, -ui_r)
      }
    }
    if (!is.null(u_vec)) {
      q_tot <- q_tot + torch_sum(u_vec$pow(2L), dim = 2L)
    }
    q_tot
  }

  schur_adjoint_stage1 <- function(st) {
    with_no_grad({
      lp <- st$fac$lp
      ls <- st$fac$ls
      eye_dp_b <- eye_dp$unsqueeze(1L)$expand(c(n_p, d_p, d_p))
      lp_inv <- torch::linalg_solve_triangular(lp, eye_dp_b, upper = FALSE)
      p_mat <- torch::torch_cholesky_solve(st$ev$b, lp)
      eye_m_b <- eye_m$unsqueeze(1L)$expand(c(n_comp, m_max, m_max))
      vi <- torch::linalg_solve_triangular(ls, eye_m_b, upper = FALSE)
      vp <- if (n_comp == 1L) {
        torch_matmul(vi, p_mat$transpose(2L, 3L))
      } else {
        vp_out <- torch_zeros(c(n_p, m_max, d_p), dtype = dt64())
        for (gg in seq_len(n_comp)) {
          idx_gg <- p_idx_by_comp[[gg]]
          if (idx_gg$numel() > 0L) {
            vp_gg <- torch_matmul(vi[gg]$unsqueeze(1L), p_mat$index_select(1L, idx_gg)$transpose(2L, 3L))
            vp_out$index_copy_(1L, idx_gg, vp_gg)
          }
        }
        vp_out
      }

      bp_t <- st$bp
      bi_flat_t <- st$bi$reshape(-1L)
      ap_acc <- torch_zeros(c(n_p, d_p), dtype = dt64())
      ai_flat <- torch_zeros(n_comp * m_max, dtype = dt64())
      for (bi_idx in seq_along(blocks)) {
        blk <- blocks[[bi_idx]]
        cg <- st$cg_list[[bi_idx]]
        if (blk$fam_name == "dnorm") next
        s <- block_s(blk, cg, bp_t, bi_flat_t)
        dr <- schur_fam_derivs(blk, s, cg$aux, need_d3 = TRUE)
        q_r <- block_q(blk, cg$g_p, cg$g_i, lp_inv, vp, vi)
        coef <- dr$d3 * q_r * (-0.5)
        if (blk$has_p) {
          c_p <- if (blk$p_all_rows) coef else coef$index_select(1L, blk$p_row_t)
          gp_r <- if (blk$p_all_rows) cg$g_p else cg$g_p$index_select(1L, blk$p_row_t)
          ap_acc$index_add_(1L, blk$p_blk_t, gp_r * c_p$unsqueeze(2L))
        }
        if (blk$has_i) {
          c_i <- if (blk$i_all_rows) coef else coef$index_select(1L, blk$i_row_t)
          gi_r <- if (blk$i_all_rows) cg$g_i else cg$g_i$index_select(1L, blk$i_row_t)
          for (ll in seq_len(d_i)) {
            f_idx <- blk$i_flat_idx_list[[ll]]
            if (is.null(f_idx)) next
            v_row <- blk$i_valid_row_list[[ll]]
            val <- if (is.null(v_row)) {
              c_i * gi_r[, ll]
            } else {
              c_i$index_select(1L, v_row) * gi_r[, ll]$index_select(1L, v_row)
            }
            ai_flat$index_add_(1L, f_idx, val)
          }
        }
      }
      ap_acc <- ap_acc * p_act_t
      ai_acc <- ai_flat$reshape(c(n_comp, m_max)) * i_act_t
      v_sol <- schur_solve(st$fac, st$ev$b, ap_acc, ai_acc)
      list(
        lp_inv = lp_inv$detach(),
        vp = vp$detach(),
        vi = vi$detach(),
        v_p = v_sol$dp$detach(),
        v_i = v_sol$di$detach(),
        v_i_flat = v_sol$di$reshape(-1L)$detach()
      )
    })
  }

  # Route B 階段 2：單一區塊之可微代理純量 s_sur（對任意上游 attached (c, g_p, g_i, aux) 皆可反傳）
  schur_surrogate_block <- function(blk, cg, bp_const, bi_flat_const, adj_info) {
    s <- block_s(blk, cg, bp_const, bi_flat_const)
    dr <- schur_fam_derivs(blk, s, cg$aux, need_d3 = FALSE)
    q_r <- block_q(blk, cg$g_p, cg$g_i, adj_info$lp_inv, adj_info$vp, adj_info$vi)

    # v_const . G_r(φ)
    vg <- torch_zeros(blk$n_r, dtype = dt64())
    if (blk$has_p) {
      gp_r <- if (blk$p_all_rows) cg$g_p else cg$g_p$index_select(1L, blk$p_row_t)
      vp_r <- adj_info$v_p$index_select(1L, blk$p_blk_t)
      vp_dot <- torch_sum(vp_r * gp_r, dim = 2L)
      vg <- if (blk$p_all_rows) vg + vp_dot else vg$index_add(1L, blk$p_row_t, vp_dot)
    }
    if (blk$has_i) {
      gi_r <- if (blk$i_all_rows) cg$g_i else cg$g_i$index_select(1L, blk$i_row_t)
      vi_dot <- torch_zeros(nrow(blk$i_pos_sub), dtype = dt64())
      for (ll in seq_len(d_i)) {
        f_idx <- blk$i_flat_idx_list[[ll]]
        if (is.null(f_idx)) next
        v_row <- blk$i_valid_row_list[[ll]]
        vi_l <- adj_info$v_i_flat$index_select(1L, f_idx)
        gl_l <- if (is.null(v_row)) gi_r[, ll] else gi_r[, ll]$index_select(1L, v_row)
        term <- vi_l * gl_l
        vi_dot <- if (is.null(v_row)) vi_dot + term else vi_dot$index_add(1L, v_row, term)
      }
      vg <- if (blk$i_all_rows) vg + vi_dot else vg$index_add(1L, blk$i_row_t, vi_dot)
    }

    torch_sum(-dr$ll - dr$d2 * q_r * 0.5 + dr$d1 * vg)
  }

  detach_cg_item <- function(cg) {
    aux_d <- list()
    if (!is.null(cg$aux$sd)) aux_d$sd <- cg$aux$sd$detach()
    if (!is.null(cg$aux$cuts)) aux_d$cuts <- lapply(cg$aux$cuts, \(x) x$detach())
    list(
      c = cg$c$detach(),
      g_p = if (is.null(cg$g_p)) NULL else cg$g_p$detach(),
      g_i = if (is.null(cg$g_i)) NULL else cg$g_i$detach(),
      aux = aux_d
    )
  }

  # 純張量可微出口（Neural-GLMM / Differentiable Mixed-Effects 切縫）：
  # 接收任意 attached cg_list，內層 no_grad 求解並以 Straight-Through 輸出可 backward() 的負對數邊際概似
  surrogate_from_cg <- function(cg_list, b0 = NULL, tol = tol_now()) {
    torch_local_threads(n_threads)
    force(cg_list)
    cg_det <- with_no_grad(lapply(cg_list, detach_cg_item))
    starts <- if (is.null(b0)) list(memo$b, psi_build, numeric(k)) else list(b0, numeric(k))
    st <- NULL
    for (b_init in starts) {
      r <- inner_from(cg_det, b_init, tol)
      if (isTRUE(r$ok)) {
        r$cg_list <- cg_det
        st <- r
        break
      }
    }
    if (is.null(st)) return(list(ok = FALSE))
    if (!isTRUE(st$floor)) memo$b <- st$b

    adj_info <- schur_adjoint_stage1(st)
    bp_const <- st$bp
    bi_flat_const <- st$bi$reshape(-1L)
    s_sur <- NULL
    for (bi_idx in seq_along(blocks)) {
      s_b <- schur_surrogate_block(blocks[[bi_idx]], cg_list[[bi_idx]], bp_const, bi_flat_const, adj_info)
      s_sur <- if (is.null(s_sur)) s_b else s_sur + s_b
    }
    nll_val <- st$f + st$half_ld - k / 2 * log(2 * pi)
    loss <- if (!is.null(s_sur) && isTRUE(s_sur$requires_grad)) {
      tt(nll_val) + (s_sur - s_sur$detach())
    } else {
      tt(nll_val)
    }
    list(
      ok = TRUE,
      loss = loss,
      surrogate = s_sur,
      nll = nll_val,
      st = st,
      adj_info = adj_info,
      tmc_shift = -pack_b(adj_info$v_p, adj_info$v_i)
    )
  }

  gr <- function(p = par) {
    torch_local_threads(n_threads)
    t0 <- proc.time()[[3]]
    on.exit(stats$sec_gr <- stats$sec_gr + proc.time()[[3]] - t0, add = TRUE)
    stats$n_gr <- stats$n_gr + 1L
    st <- inner(p)
    if (!isTRUE(st$ok)) return(matrix(NaN, 1, length(p)))
    if (n_par == 0L) return(matrix(numeric(0), 1, 0))

    # 階段 1（with_no_grad）：算 Lp_inv、P、Vi、Vp（全 detach），組裝 a，解 H v = a 得 (v_p, v_i)
    adj_info <- schur_adjoint_stage1(st)

    # 階段 2：按小塊開啟 autograd（對 φ），反傳累加至 g_p 後釋放計算圖
    bp_const <- st$bp
    bi_flat_const <- st$bi$reshape(-1L)
    g_p_out <- numeric(n_par)
    for (bi_idx in seq_along(blocks)) {
      blk <- blocks[[bi_idx]]
      pt <- phi_t(p, grad = TRUE)
      cg <- eval_block_cg(blk, pt$ph)
      s_sur <- schur_surrogate_block(blk, cg, bp_const, bi_flat_const, adj_info)
      if (isTRUE(s_sur$requires_grad)) {
        gg <- autograd_grad(s_sur, list(pt$p_t), allow_unused = TRUE)[[1]]
        g_p_out <- g_p_out + as.numeric(undef0(gg, pt$p_t))
      }
    }

    if (!is.null(gl)) {
      pt <- phi_t(p, grad = TRUE)
      jg <- -gl$eval(psi_full(tt(st$b)), pt$ph)$glob
      if (isTRUE(jg$requires_grad)) {
        gg <- autograd_grad(jg, list(pt$p_t), allow_unused = TRUE)[[1]]
        g_p_out <- g_p_out + as.numeric(undef0(gg, pt$p_t))
      }
    }
    if (isTRUE(ir_spec$bayes) && length(ir_spec$log_jac_idx) > 0L) {
      g_p_out[ir_spec$log_jac_idx] <- g_p_out[ir_spec$log_jac_idx] - ir_spec$log_jac_mult
    }
    matrix(g_p_out, 1L)
  }

  with_tol <- function(tol, expr) {
    old <- options(jaba.torch_inner_tol = tol)
    on.exit(options(old), add = TRUE)
    expr
  }

  env <- new.env()
  env$map <- map
  env$random <- integer(0)
  env$parList <- function(x = par, par = NULL) {
    pl <- eng_par_list(tmb, x)
    st <- inner(x)
    if (isTRUE(st$ok)) {
      off <- 0L
      for (v in rnd) {
        n_v <- length(model$idx[[v]])
        pl[[v]][model$idx[[v]]] <- st$b[off + seq_len(n_v)]
        off <- off + n_v
      }
    }
    pl
  }
  env$tmc_shift <- function(p = par) {
    torch_local_threads(n_threads)
    st <- inner(p)
    if (!isTRUE(st$ok)) return(NULL)
    adj_info <- schur_adjoint_stage1(st)
    var_p <- torch_sum(adj_info$lp_inv$pow(2L), dim = 2L) + torch_sum(adj_info$vp$pow(2L), dim = 2L)
    var_i <- torch_sum(adj_info$vi$pow(2L), dim = 2L)
    sd_p <- torch::torch_sqrt(torch::torch_clamp(var_p, min = 1e-12)) * p_act_t
    sd_i <- torch::torch_sqrt(torch::torch_clamp(var_i, min = 1e-12)) * i_act_t
    list(shift = -pack_b(adj_info$v_p, adj_info$v_i), sd = pack_b(sd_p, sd_i))
  }
  # jaba_log_lik() 用：在 p 解聯合眾數，i 側（共用效果）可選擇抽 b_i ~ N(b̂_i, S⁻¹)，S 是 Schur 補數
  # （= 聯合 Laplace 高斯 N(b̂, H⁻¹) 的 i 側邊際）。p 側留在眾數（逐單位對數概似會在每個單位重新找眾數）。
  # 回傳每個 laplace() 變數的完整值（同 parList 的形狀）、i 側的 log|S| 的一半與 i 側元素數
  env$draw_random <- function(p = par, draw = TRUE) {
    torch_local_threads(n_threads)
    st <- inner(p)
    if (!isTRUE(st$ok)) stop("jaba.torch schur: the inner problem failed at a parameter draw", call. = FALSE)
    bi <- st$bi
    vi <- with_no_grad(torch::linalg_solve_triangular(st$fac$ls, eye_m$unsqueeze(1L)$expand(c(n_comp, m_max, m_max)), upper = FALSE))
    if (isTRUE(draw)) {
      with_no_grad({
        z <- tt(stats::rnorm(n_comp * m_max))$reshape(c(n_comp, m_max)) * i_act_t
        bi <- bi + torch_matmul(vi$transpose(2L, 3L), z$unsqueeze(3L))$squeeze(3L) * i_act_t
      })
    }
    # i 側的邊際 SD：S⁻¹ = L⁻ᵀ L⁻¹，對角線是 L⁻¹ 每一欄的平方和
    sd_bi <- with_no_grad(torch::torch_sqrt(torch::torch_sum(vi^2, dim = 2L)) * i_act_t)
    to_list <- function(b) {
      pl <- list()
      off <- 0L
      for (v in rnd) {
        n_v <- length(model$idx[[v]])
        val <- as.numeric(base[[v]])
        val[model$idx[[v]]] <- b[off + seq_len(n_v)]
        pl[[v]] <- val
        off <- off + n_v
      }
      pl
    }
    pl <- to_list(pack_b(st$bp, bi))
    sd_l <- to_list(pack_b(st$bp * 0, sd_bi))
    half_ld_s <- as.numeric(torch_sum(torch_log(torch_diagonal(st$fac$ls, dim1 = 2L, dim2 = 3L))))
    list(values = pl, sd = sd_l, half_ld_s = half_ld_s, n_i = sum(as.numeric(i_act_t$sum()$item())))
  }
  env$eval_cg <- function(p = par, grad = FALSE) {
    torch_local_threads(n_threads)
    ph <- phi_t(p, grad = grad)$ph
    if (grad) lapply(blocks, \(blk) eval_block_cg(blk, ph)) else with_no_grad(lapply(blocks, \(blk) eval_block_cg(blk, ph)))
  }
  env$surrogate_from_cg <- surrogate_from_cg

  stats$sec_build <- proc.time()[[3]] - t_build
  torch_state$used <- TRUE
  obj <- list(
    par = par,
    fn = fn,
    gr = gr,
    env = env,
    jaba_laplace = TRUE,
    with_tol = with_tol,
    torch_stats = stats,
    caps = list(laplace_is = FALSE, shared = FALSE, casewise = FALSE),
    jaba_torch_laplace = list(
      k = k,
      n_unit = n_comp,
      max_dim = max(d_p, m_max),
      n_chunk = length(blocks),
      n_comp = n_comp,
      n_p = n_p,
      n_i = n_i,
      d_p = d_p,
      d_i = d_i,
      m_max = m_max,
      p_vars = part$p_vars,
      i_vars = part$i_vars,
      backend = "torch_schur"
    )
  )
  class(obj) <- "jaba_torch_laplace"
  obj
}
