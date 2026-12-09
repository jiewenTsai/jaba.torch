# jaba.torch D1（lab/jaba_torch/eng_D1.md）：純 Laplace 的模式（有 Laplace 層、沒有求積）在 torch 上算 Laplace 近似。
# 每個 Laplace 元素屬於一個單位（unit_labels()，依 Laplace 變數），單位之間沒有交叉項，所以 Hessian 是區塊對角：
# 每個單位一塊 d × d（d ≤ 8），存成 [n_unit, d, d]，用批次的 linalg_cholesky_ex 解。這也是 T1b（求積單位裡的
# 區塊對角 Laplace）與 T2a-2 共用的核心。
#
# 目標函數（和 TMB 的 Laplace 近似同一個式子）：
#   J(φ) = Σ_u [f_u(b̂_u, φ) + ½ log det H_u] − (k / 2) log 2π + f_glob(φ)，f_u = −ℓ_u，H_u = ∂²f_u / ∂b_u²
# 內層 Newton：所有單位一起算，每個單位各自判停（max|g_u| ≤ inner_tol）、各自回溯、各自阻尼。
#   Hessian 的區塊：對「每個單位第 j 個元素的梯度總和」反傳，得到每個單位區塊的第 j 欄；次數 = 最大的 d，和單位數無關。
# 外層梯度（隱函數微分，一次反傳）：w = H⁻¹ ∂(½ log det H)/∂b（切斷計算圖），
#   dJ/dφ = ∂/∂φ [f + ½ log det H − ∇_b f · w]，在 b̂ 固定時對 φ 微分。
# 單位分成 chunks 批，每批各自建計算圖、反傳完就丟（記憶體）。

#' @importFrom torch linalg_cholesky_ex linalg_cholesky torch_cat torch_diagonal torch_eye
NULL

# 建物件之前的結構檢查；做不到時回傳原因（字串），做得到時回傳 NULL
torch_laplace_why <- function(model) {
  lay <- model$layers
  if (length(lay$random) == 0) return("the model has no Laplace layer")
  if (length(lay$sr) > 0) return("it has quadrature variables (use quadrature() with adaptive points)")
  if (length(lay$marginalize) > 0) return("marginalized (discrete) variables are not supported yet")
  if (is.null(model$make_unit_f) || is.null(model$ir)) return("it was not built from jaba_model() or BUGS code")
  tr_err <- torch_ir_check_transforms(model)
  if (!is.null(tr_err)) return(tr_err)
  NULL
}

# model：jaba() 建好的純 Laplace 模式（model$obj 是 TMB 物件，只讀它的 map 與起始值，不求值）。
# par：外層起點；n_chunk、n_threads：control$torch
torch_laplace_obj <- function(model, par = model$obj$par, n_chunk = NULL, n_threads = NULL, max_dim = 8L) {
  t_build <- proc.time()[[3]]
  torch_local_threads(n_threads)
  fail <- function(why) stop("jaba.torch: ", why, call. = FALSE)
  why <- torch_laplace_why(model)
  if (!is.null(why)) fail(why)
  tmb <- model$obj
  rnd <- model$layers$random
  ul <- unit_labels(model$ir, rnd, character(), model$idx)
  n_unit <- ul$n_unit
  eu <- ul$elem_unit
  if (anyNA(eu) || any(eu > n_unit)) {
    fail("some Laplace elements belong to no unit (they have no distribution of their own)")
  }
  dims <- tabulate(eu, n_unit)
  if (max(dims) > max_dim) {
    obj_s <- tryCatch(torch_schur_obj(model, par = par, n_threads = n_threads, max_p_dim = max_dim),
      error = function(e) e)
    if (!inherits(obj_s, "error")) return(obj_s)
    fail(sprintf("a unit has %d Laplace elements (at most %d per unit; a large dense block is faster in TMB; Schur: %s)",
      max(dims), max_dim, sub("^jaba\\.torch schur: ", "", conditionMessage(obj_s))))
  }
  prep <- tryCatch(torch_prepare(model, ul), error = function(e) fail(sub("^jaba\\.torch: ", "", conditionMessage(e))))
  lay <- torch_layout(prep)
  k <- lay$k
  # 外層值：TMB 的參數清單（map 掉的元素補起始值）。每個非 Laplace 變數是 z = c(p, 常數) 的一段 index_select
  par_names <- names(par)
  n_par <- length(par)
  base <- eng_par_list(tmb, par)
  map <- eng_map(tmb)
  phi_vars <- setdiff(names(base), rnd)
  ir_spec <- torch_ir_phi_spec(phi_vars, tmb, model$ir, par = par, fail = fail)
  # Laplace 變數裡沒有估計的元素（不在 idx 裡）：放在 ψ 後面的常數尾巴
  tail_val <- numeric(0)
  for (v in rnd) {
    pos <- lay$info[[v]]$pos
    miss <- which(is.na(pos))
    if (length(miss) == 0) next
    pos[miss] <- k + length(tail_val) + seq_along(miss)
    tail_val <- c(tail_val, as.numeric(base[[v]])[miss])
    lay$info[[v]]$pos <- pos
  }
  tail_t <- if (length(tail_val) > 0) tt(tail_val)
  psi_build <- unlist(lapply(rnd, \(v) as.numeric(base[[v]])[model$idx[[v]]]), use.names = FALSE)
  psi_full <- function(b) if (is.null(tail_t)) b else torch_cat(list(b, tail_t))

  shared <- new.env()
  ch_all <- torch_chunks(prep, lay, shared, n_chunk, d = max(dims))
  chunks <- ch_all$chunks
  gl <- ch_all$glob
  # 每一批的單位依維度分組：e_d 是 [n_d, d] 的元素位置（ψ 裡的 1-based 位置），u_d 是批內的單位位置
  elem_of_unit <- split(seq_len(k), eu)
  add_groups <- function(ch) {
    u <- ch$units
    ch$groups <- lapply(sort(unique(dims[u])), \(d) {
      ud <- which(dims[u] == d)
      e <- matrix(unlist(elem_of_unit[as.character(u[ud])], use.names = FALSE), ncol = d, byrow = TRUE)
      list(d = d, u_loc = ud, e = e, e_t = tl(as.vector(t(e))), cols = lapply(seq_len(d), \(j) tl(e[, j])))
    })
    ch$elems <- sort(unlist(elem_of_unit[as.character(u)], use.names = FALSE))
    ch$d_max <- max(dims[u])
    # 每個元素在這一批裡的單位位置（回溯用）
    ch$unit_of_elem <- integer(k)
    for (grp in ch$groups) ch$unit_of_elem[as.vector(grp$e)] <- rep(grp$u_loc, grp$d)
    ch
  }
  for (cc in seq_along(chunks)) chunks[[cc]] <- add_groups(chunks[[cc]])
  # 任務 Z1b（eng_Z1b §1.1，研究組 audit_Z1 §3.2）：內層只算還沒收斂的單位。子批 = 這些單位另建的求值器
  sub_chunk <- function(ch, loc) add_groups(torch_chunk_build(prep, lay, shared, ch$units[loc]))

  stats <- new.env()
  for (nm in c("n_fn", "n_gr", "n_inner", "n_newton", "n_hess", "n_stall_stop", "n_fail", "n_sub")) stats[[nm]] <- 0L
  stats$sec_fn <- 0
  stats$sec_gr <- 0
  stats$itrace <- list()

  phi_t <- function(p, grad = FALSE) {
    p_t <- tt(unname(as.numeric(p)))$requires_grad_(grad)
    torch_ir_unpack_phi(p_t, ir_spec)
  }
  # 一批在 b 的 f_u（= −ℓ_u）、∇f（長度 k）、各維度組的 Hessian 區塊（f 的，[n_d, d, d]）。
  # graph = TRUE 時保留計算圖（外層梯度用），回傳張量；否則回傳切斷的張量
  chunk_fgh <- function(ch, b, ph, graph = FALSE) {
    b_t <- tt(b)$requires_grad_(TRUE)
    out <- ch$ev$eval(psi_full(b_t), ph)
    llu <- out$ll_pt$reshape(-1L)
    tot <- torch_sum(llu)
    g <- autograd_grad(tot, list(b_t), create_graph = TRUE)[[1]]
    hcols <- vector("list", ch$d_max)
    for (j in seq_len(ch$d_max)) {
      sj <- NULL
      for (gr_d in ch$groups) {
        if (gr_d$d < j) next
        s <- torch_sum(g$index_select(1L, gr_d$cols[[j]]))
        sj <- if (is.null(sj)) s else sj + s
      }
      hj <- autograd_grad(sj, list(b_t), retain_graph = TRUE, create_graph = graph, allow_unused = TRUE)[[1]]
      hcols[[j]] <- undef0(hj, b_t)
    }
    stats$n_hess <- stats$n_hess + 1L
    hs <- lapply(ch$groups, \(gr_d) {
      # H[u, i, j] = −∂²ℓ / ∂b_{e[u, i]} ∂b_{e[u, j]}
      cols <- lapply(seq_len(gr_d$d), \(j) hcols[[j]]$index_select(1L, gr_d$e_t)$reshape(c(-1L, gr_d$d)))
      -torch_stack(cols, dim = 3L)
    })
    if (graph) return(list(b_t = b_t, llu = llu, tot = tot, g = g, hs = hs))
    list(f_u = -as.numeric(llu$detach()), g = -as.numeric(g$detach()), hs = lapply(hs, \(h) h$detach()))
  }
  chunk_f <- function(ch, b, ph) {
    with_no_grad(-as.numeric(ch$ev$eval(psi_full(tt(b)), ph)$ll_pt$reshape(-1L)))
  }
  glob_f <- function(ph) {
    if (is.null(gl)) return(0)
    with_no_grad(-as.numeric(gl$eval(psi_full(tt(psi_build)), ph)$glob))
  }

  inner_tol <- 1e-8
  tol_now <- function() getOption("jaba.torch_inner_tol", inner_tol)
  # 批次的阻尼 Newton 方向：每個單位 H_u + τ_u diag(s_u)，s 是逐元素 max(|H_ii|, 1)，Cholesky 失敗或不是下降方向
  # 的單位 τ 放大（從 1e-8 起，最多 12 次），全部失敗時退回共同尺度 max(|H_ii|, 1) 再試一輪（同 torch_louis 的
  # newton_dir()，但逐單位判斷）。回傳 list(step [n_d, d] 的 R 矩陣, tau, ok)
  newton_dir_batch <- function(h, g_mat, tau0) {
    n_d <- nrow(g_mat)
    d <- ncol(g_mat)
    absdiag <- matrix(as.array(torch_diagonal(h, dim1 = 2L, dim2 = 3L)$abs()), n_d, d)
    step <- matrix(NA_real_, n_d, d)
    tau_out <- rep(NA_real_, n_d)
    eye <- torch_eye(d, dtype = dt64())
    for (scale_kind in c("diag", "max")) {
      sc <- if (scale_kind == "diag") pmax(absdiag, 1) else matrix(pmax(row_max(absdiag), 1), n_d, d)
      todo <- which(is.na(step[, 1]))
      tau <- tau0[todo]
      for (attempt in seq_len(12)) {
        if (length(todo) == 0) break
        h_t <- if (length(todo) == n_d) h else h$index_select(1L, tl(todo))
        damp <- tt(tau * sc[todo, , drop = FALSE])
        h_try <- h_t + torch_diag_embed_(damp, eye)
        ch <- linalg_cholesky_ex(h_try)
        info <- as.integer(ch[[2]])
        l <- ch[[1]]
        gg <- tt(g_mat[todo, , drop = FALSE])$unsqueeze(3L)
        st <- as.array(torch::torch_cholesky_solve(gg, l))
        st <- matrix(st, length(todo), d)
        good <- info == 0 & rowSums(!is.finite(st)) == 0 & rowSums(st * g_mat[todo, , drop = FALSE]) > 0
        if (any(good)) {
          step[todo[good], ] <- st[good, , drop = FALSE]
          tau_out[todo[good]] <- tau[good]
        }
        todo <- todo[!good]
        tau <- tau[!good]
        tau <- ifelse(tau == 0, 1e-8, tau * 10)
      }
    }
    list(step = step, tau = tau_out, ok = !is.na(step[, 1]))
  }
  # 一批的內層 Newton。b：長度 k 的 R 向量（只動這一批的元素）。回傳 list(ok, b, f_u, logdet（每個單位）, steps, n_floor)
  # 任務 Z1b：工作批 cur 從整批開始；活動單位 ≤ 工作批的一半（且工作批 > 32 個單位）時改在只含活動單位的子批上算。
  # 已收斂的單位 b 不再動，f_u 與 logdet 是它判成收斂那一輪的值（每個單位的式子只含自己的列，和整批算的相同）
  inner_chunk <- function(ch, b, ph, tol) {
    n_loc <- ch$n_p
    tau_u <- numeric(n_loc)
    g_prev <- rep(Inf, n_loc)
    n_stall <- integer(n_loc)
    floor_u <- logical(n_loc)
    f_all <- rep(NA_real_, n_loc)
    ld_all <- rep(NA_real_, n_loc)
    gmax_all <- numeric(n_loc)
    steps <- 0L
    cur <- ch
    map <- seq_len(n_loc)
    for (it in seq_len(200)) {
      ev <- chunk_fgh(cur, b, ph)
      if (!all(is.finite(ev$f_u)) || !all(is.finite(ev$g))) return(list(ok = FALSE, why = "not finite"))
      n_cur <- cur$n_p
      gmax <- numeric(n_cur)
      for (grp in cur$groups) gmax[grp$u_loc] <- row_max(abs(matrix(ev$g[grp$e], ncol = grp$d)))
      f_all[map] <- ev$f_u
      gmax_all[map] <- gmax
      active <- gmax > tol & !floor_u[map]
      # 這一輪不再移動的單位：logdet 用這一輪的 Hessian（之後若又被判成活動，會再覆寫）
      for (gi in seq_along(cur$groups)) {
        grp <- cur$groups[[gi]]
        done <- which(!active[grp$u_loc])
        if (length(done) == 0) next
        h_d <- if (length(done) == length(grp$u_loc)) ev$hs[[gi]] else ev$hs[[gi]]$index_select(1L, tl(done))
        lc <- linalg_cholesky_ex(h_d)
        dg <- matrix(as.array(torch_diagonal(lc[[1]], dim1 = 2L, dim2 = 3L)), ncol = grp$d)
        ld <- 2 * rowSums(log(dg))
        ld[as.integer(lc[[2]]) != 0] <- NaN
        ld_all[map[grp$u_loc[done]]] <- ld
      }
      if (!any(active)) {
        if (anyNA(ld_all) || any(is.nan(ld_all))) {
          return(list(ok = FALSE, why = "the inner Hessian is not positive definite"))
        }
        return(list(ok = TRUE, b = b, f_u = f_all, logdet = ld_all, steps = steps, n_floor = sum(floor_u),
          gmax = max(gmax_all)))
      }
      # 每個活動單位的 Newton 方向
      step_full <- numeric(k)
      dec_u <- numeric(n_cur)
      tau_used <- numeric(n_cur)
      for (gi in seq_along(cur$groups)) {
        grp <- cur$groups[[gi]]
        act <- which(active[grp$u_loc])
        if (length(act) == 0) next
        g_mat <- matrix(ev$g[grp$e[act, , drop = FALSE]], ncol = grp$d)
        h_a <- if (length(act) == length(grp$u_loc)) ev$hs[[gi]] else ev$hs[[gi]]$index_select(1L, tl(act))
        nd <- newton_dir_batch(h_a, g_mat, tau_u[map[grp$u_loc[act]]])
        if (!all(nd$ok)) return(list(ok = FALSE, why = "no descent step"))
        step_full[as.vector(grp$e[act, , drop = FALSE])] <- as.vector(nd$step)
        dec_u[grp$u_loc[act]] <- rowSums(nd$step * g_mat)
        tau_used[grp$u_loc[act]] <- nd$tau
      }
      # 浮點極限停止（同 torch_louis，逐單位）：減量的一半小於 f_u 的浮點解析度、|g| 沒降到一半，連續兩次
      stalled <- active & tau_used == 0 & dec_u / 2 < 64 * .Machine$double.eps * pmax(1, abs(ev$f_u)) &
        gmax > 0.5 * g_prev[map]
      n_stall[map] <- ifelse(stalled, n_stall[map] + 1L, 0L)
      newly <- active & n_stall[map] >= 2L
      if (any(newly)) {
        # 任務 Z1b-fix（audit_Z1b §1）：浮點底停止不能繞過大梯度；gmax > sqrt(tol) 直接拒收，不靜默回傳未收斂眾數
        if (any(gmax[newly] > sqrt(tol))) {
          return(list(ok = FALSE, why = "stalled at floating-point floor with large gradient"))
        }
        floor_u[map[newly]] <- TRUE
        stats$n_stall_stop <- stats$n_stall_stop + sum(newly)
        active <- active & !newly
        for (grp in cur$groups) {
          off <- grp$u_loc %in% which(newly)
          step_full[as.vector(grp$e[off, , drop = FALSE])] <- 0
        }
        if (!any(active)) next
      }
      # 逐單位回溯：試 b − a·step，f_u 沒變大的單位接受，其餘 a 減半（最多 30 次）
      a_u <- rep(1, n_cur)
      acc <- !active
      uoe <- cur$unit_of_elem
      b_new <- b
      for (h in seq_len(30)) {
        pend <- which(!acc)
        if (length(pend) == 0) break
        el <- cur$elems[uoe[cur$elems] %in% pend]
        b_try <- b_new
        b_try[el] <- b[el] - a_u[uoe[el]] * step_full[el]
        f_try <- chunk_f(cur, b_try, ph)
        ok_u <- is.finite(f_try) & f_try <= ev$f_u + 1e-10 * abs(ev$f_u)
        newly_ok <- pend[ok_u[pend]]
        if (length(newly_ok) > 0) {
          el_ok <- cur$elems[uoe[cur$elems] %in% newly_ok]
          b_new[el_ok] <- b_try[el_ok]
          acc[newly_ok] <- TRUE
        }
        a_u[!acc] <- a_u[!acc] / 2
      }
      stats$n_newton <- stats$n_newton + 1L
      steps <- steps + 1L
      # 回溯失敗的單位：阻尼放大（下一輪重算 Hessian）
      bad <- which(!acc)
      tau_new <- ifelse(tau_used > 0, tau_used / 100, 0)
      tau_new[tau_new < 1e-8] <- 0
      if (length(bad) > 0) {
        tau_new[bad] <- ifelse(tau_used[bad] == 0, 1e-4, tau_used[bad] * 100)
        if (any(tau_new[bad] > 1e8)) return(list(ok = FALSE, why = "the line search failed"))
      }
      tau_u[map] <- tau_new
      g_prev[map] <- ifelse(acc & active, gmax, g_prev[map])
      b <- b_new
      # 下一輪還要算的單位：這一輪移動過的，加上剛判成浮點底的（它們的 logdet 還沒存，下一輪判成不活動時才存）
      keep <- active | newly
      if (sum(keep) <= n_cur / 2 && n_cur > 32) {
        cur <- sub_chunk(cur, which(keep))
        map <- map[keep]
        stats$n_sub <- stats$n_sub + 1L
      }
    }
    list(ok = FALSE, why = "no convergence in 200 steps")
  }

  memo <- new.env(parent = emptyenv())
  memo$b <- psi_build
  memo$key <- NULL
  inner <- function(p) {
    key <- c(as.numeric(p), tol_now())
    if (!is.null(memo$key) && identical(memo$key, key)) return(memo$st)
    stats$n_inner <- stats$n_inner + 1L
    ph <- phi_t(p)$ph
    tol <- tol_now()
    st <- NULL
    for (b0 in list(memo$b, psi_build, numeric(k))) {
      b <- b0
      f_u <- numeric(0)
      ld <- numeric(0)
      steps <- 0L
      n_floor <- 0L
      gmax <- 0
      ok <- TRUE
      for (ch in chunks) {
        r <- inner_chunk(ch, b, ph, tol)
        if (!r$ok) {
          ok <- FALSE
          break
        }
        b <- r$b
        f_u <- c(f_u, r$f_u)
        ld <- c(ld, r$logdet)
        steps <- max(steps, r$steps)
        n_floor <- n_floor + r$n_floor
        gmax <- max(gmax, r$gmax)
      }
      if (ok) {
        st <- list(ok = TRUE, b = b, f = sum(f_u) + glob_f(ph), half_ld = 0.5 * sum(ld), steps = steps,
          n_floor = n_floor, gmax = gmax)
        break
      }
    }
    if (is.null(st)) {
      stats$n_fail <- stats$n_fail + 1L
      st <- list(ok = FALSE)
    }
    stats$itrace[[length(stats$itrace) + 1L]] <- c(steps = st$steps %||% NA, n_floor = st$n_floor %||% NA,
      gmax = st$gmax %||% NA, ok = st$ok, tol = tol)
    if (st$ok && st$gmax > 1e3 * tol) {
      warning(sprintf("jaba.torch: inner Newton stopped at floating-point floor with max |g| = %.3e (tol = %.1e)",
        st$gmax, tol), call. = FALSE)
    }
    if (st$ok && st$n_floor == 0) memo$b <- st$b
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
    v <- st$f + st$half_ld - k / 2 * log(2 * pi)
    if (isTRUE(ir_spec$bayes)) {
      pt <- phi_t(p, grad = FALSE)
      if (!is.null(pt$jac_t)) v <- v - as.numeric(pt$jac_t)
    }
    v
  }
  gr <- function(p = par) {
    torch_local_threads(n_threads)
    t0 <- proc.time()[[3]]
    on.exit(stats$sec_gr <- stats$sec_gr + proc.time()[[3]] - t0, add = TRUE)
    stats$n_gr <- stats$n_gr + 1L
    st <- inner(p)
    if (!st$ok) return(matrix(NaN, 1, length(p)))
    g_p <- numeric(n_par)
    for (ch in chunks) {
      pt <- phi_t(p, grad = TRUE)
      ev <- chunk_fgh(ch, st$b, pt$ph, graph = TRUE)
      half_ld <- NULL
      for (gi in seq_along(ch$groups)) {
        l <- linalg_cholesky(ev$hs[[gi]])
        s <- torch_sum(torch_log(torch_diagonal(l, dim1 = 2L, dim2 = 3L)))
        half_ld <- if (is.null(half_ld)) s else half_ld + s
      }
      a <- if (isTRUE(half_ld$requires_grad)) {
        undef0(autograd_grad(half_ld, list(ev$b_t), retain_graph = TRUE, allow_unused = TRUE)[[1]], ev$b_t)
      } else {
        torch_zeros_like(ev$b_t)
      }
      w <- torch_zeros(k, dtype = dt64())
      for (gi in seq_along(ch$groups)) {
        grp <- ch$groups[[gi]]
        a_g <- a$index_select(1L, grp$e_t)$reshape(c(-1L, grp$d, 1L))
        w_g <- torch::linalg_solve(ev$hs[[gi]]$detach(), a_g)$reshape(-1L)
        w <- w$index_add(1L, grp$e_t, w_g)
      }
      # S = f + ½ log det H − ∇f · w，∇f = −g
      s_c <- -ev$tot + half_ld + torch_sum(ev$g * w$detach())
      if (isTRUE(s_c$requires_grad)) {
        gg <- autograd_grad(s_c, list(pt$p_t), allow_unused = TRUE)[[1]]
        g_p <- g_p + as.numeric(undef0(gg, pt$p_t))
      }
    }
    if (!is.null(gl)) {
      pt <- phi_t(p, grad = TRUE)
      jg <- -gl$eval(psi_full(tt(st$b)), pt$ph)$glob
      if (isTRUE(jg$requires_grad)) {
        g_p <- g_p + as.numeric(undef0(autograd_grad(jg, list(pt$p_t), allow_unused = TRUE)[[1]], pt$p_t))
      }
    }
    if (isTRUE(ir_spec$bayes) && length(ir_spec$log_jac_idx) > 0L) {
      g_p[ir_spec$log_jac_idx] <- g_p[ir_spec$log_jac_idx] - ir_spec$log_jac_mult
    }
    matrix(g_p, 1)
  }
  # SE 與 cut 的交叉 Hessian 用（eng_D1 §3.1，研究組 TE18 D 點）：expr 求值時內層停止條件改成 tol，結束後還原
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
    w <- torch_zeros(k, dtype = dt64())
    hinv_diag <- torch_zeros(k, dtype = dt64())
    pt <- phi_t(p, grad = FALSE)
    for (ch in chunks) {
      ev <- chunk_fgh(ch, st$b, pt$ph, graph = TRUE)
      half_ld <- NULL
      for (gi in seq_along(ch$groups)) {
        l <- linalg_cholesky(ev$hs[[gi]])
        s <- torch_sum(torch_log(torch_diagonal(l, dim1 = 2L, dim2 = 3L)))
        half_ld <- if (is.null(half_ld)) s else half_ld + s
      }
      a <- if (isTRUE(half_ld$requires_grad)) {
        undef0(autograd_grad(half_ld, list(ev$b_t), allow_unused = TRUE)[[1]], ev$b_t)
      } else {
        torch_zeros_like(ev$b_t)
      }
      with_no_grad({
        for (gi in seq_along(ch$groups)) {
          grp <- ch$groups[[gi]]
          h_g <- ev$hs[[gi]]$detach()
          a_g <- a$index_select(1L, grp$e_t)$reshape(c(-1L, grp$d, 1L))
          w_g <- torch::linalg_solve(h_g, a_g)$reshape(-1L)
          w <- w$index_add(1L, grp$e_t, w_g)
          eye_g <- torch_eye(grp$d, dtype = dt64())$unsqueeze(1L)$expand(c(h_g$shape[1L], -1L, -1L))
          hd_g <- torch_diagonal(torch::linalg_solve(h_g, eye_g), dim1 = 2L, dim2 = 3L)$reshape(-1L)
          hinv_diag <- hinv_diag$index_add(1L, grp$e_t, hd_g)
        }
      })
    }
    list(shift = -as.numeric(w), sd = sqrt(pmax(as.numeric(hinv_diag), 1e-12)))
  }
  stats$sec_build <- proc.time()[[3]] - t_build
  torch_state$used <- TRUE
  obj <- list(par = par, fn = fn, gr = gr, env = env, jaba_laplace = TRUE, with_tol = with_tol,
    torch_stats = stats, caps = list(laplace_is = FALSE, shared = FALSE, casewise = FALSE),
    jaba_torch_laplace = list(k = k, n_unit = n_unit, max_dim = max(dims), n_chunk = length(chunks),
      backend = "torch_laplace"))
  class(obj) <- "jaba_torch_laplace"
  obj
}

# 每列的最大值（d 很小，逐欄 pmax 比 apply 快）
row_max <- function(m) {
  out <- m[, 1]
  if (ncol(m) > 1) for (j in 2:ncol(m)) out <- pmax(out, m[, j])
  out
}

# diag_embed：[n, d] 的阻尼 → [n, d, d] 的對角矩陣
torch_diag_embed_ <- function(damp, eye) damp$unsqueeze(3L) * eye$unsqueeze(1L)

is_torch_laplace <- function(obj) inherits(obj, "jaba_torch_laplace")

# ---- 估計入口的掛鉤（D1，eng_D1 §1.1、§3.1）----

# 從 torch 配適的 fit$model 重估：換回建模時的 TMB 物件（model$tmb_obj）。torch 配適的過程不對 TMB 物件求值，
# 所以它停在建模時的狀態（R9）。model$laplace_engine 留著，沒給 control 時沿用
torch_laplace_restore <- function(model) {
  if (is.null(model$tmb_obj)) return(model)
  model$obj <- model$tmb_obj
  model$tmb_obj <- NULL
  model
}

# ml_one() 在 weights、blavaan、adaptive 的分支之後呼叫：純 Laplace 的模式指定 torch 時換上 torch 物件。
# adaptive_ml() 每一輪的估計（skip_grid_check）不算：那裡的 Laplace 層已經是適應性路徑的物件
torch_laplace_engage <- function(model, control, start = NULL) {
  engine <- control$laplace_engine %||% model$laplace_engine
  if (!identical(engine, "torch") || length(model$layers$random) == 0 || isTRUE(model$skip_grid_check)) {
    return(model)
  }
  tc <- if (!is.null(control$torch) || is.null(model$torch_control)) louis_control(control)$torch else model$torch_control
  if (!torch::torch_is_installed()) {
    stop("jaba_ml: laplace_engine = \"torch\" needs libtorch (see torch::install_torch())", call. = FALSE)
  }
  par0 <- if (is.null(start)) model$obj$par else start
  # 任務 Z7：control$torch$elgm = TRUE 時先試單一 ELGM 樣板；建不起來（範圍外或驗證不過）時發訊息、退回 D1
  if (isTRUE(tc$elgm)) {
    obj_e <- tryCatch(torch_elgm_obj(model, par0, n_threads = tc$threads), error = function(e) e)
    if (!inherits(obj_e, "error")) {
      model$tmb_obj <- model$obj
      model$obj <- obj_e
      model$laplace_engine <- "torch"
      model$torch_control <- tc
      return(model)
    }
    message("jaba_ml: the torch ELGM template cannot be used here (", conditionMessage(obj_e),
      "); using the general torch path")
  }
  obj <- tryCatch(torch_laplace_obj(model, par0, n_chunk = tc$chunks, n_threads = tc$threads),
    error = function(e) {
      stop("jaba_ml: laplace_engine = \"torch\" cannot be used here: ", sub("^jaba\\.torch: ", "", conditionMessage(e)),
        "; use laplace_engine = \"tmb\"", call. = FALSE)
    })
  # 任務 Y（研究組 audit_X §2.2）：建好物件後先在 φ₀ 求一次值。torch 讀錯模式時在這裡照實報出原因，
  # 不讓 check_start_objective() 包成「起點是 NaN」。值不是有限數（沒有出錯）時照舊交給 check_start_objective()
  v0 <- tryCatch(as.numeric(obj$fn(par0)), error = function(e) e)
  if (inherits(v0, "error")) {
    stop("jaba_ml: laplace_engine = \"torch\" cannot evaluate this model at the starting values (",
      strsplit(conditionMessage(v0), "\n")[[1]][1], "). This is a limitation of the torch engine, not of the starting ",
      "values; use laplace_engine = \"tmb\"", call. = FALSE)
  }
  if (isTRUE(getOption("jaba.torch_trace"))) torch_state$stats <- c(torch_state$stats, list(obj$torch_stats))
  model$tmb_obj <- model$obj
  model$obj <- obj
  model$laplace_engine <- "torch"
  model$torch_control <- tc
  model
}

# 下游的函數碰到 torch 純 Laplace 的配適：還沒有 torch 版的就明確報錯（研究組 P-D1-6），不默默改用 TMB
torch_laplace_guard <- function(model, caller, what = "this") {
  if (!is.null(model$tmb_obj) || is_torch_laplace(model$obj)) {
    stop(caller, ": ", what, " is not available for a fit with laplace_engine = \"torch\" yet; refit with ",
      "control = list(laplace_engine = \"tmb\")", call. = FALSE)
  }
  invisible(TRUE)
}
