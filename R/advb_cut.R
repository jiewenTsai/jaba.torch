# exp-advb：切斷（cut）的兩步擬合（2026-12-19）
#
# 拆模組沿用 jaba.torch 的 cut_modules()（和產生器沿用 prog$unpack() 一樣，不重寫）：
#   模組 1：被切斷的參數 ψc 與它的量測部分。模組 2：其餘的參數，ψc 當成資料代入
# 兩個模組各自走 產生器 → lumos_setup() → lumos_fit()，所以引擎、節點、ψ 層都是同一套
#
# 標準誤（se = "corrected"，Murphy-Topel 不含兩步的交叉項）：
#   V = V2 + V2 C V1 Cᵀ V2，C = d(第二步的梯度)/d(ψc)，V1 是 ψc 的共變數，V2 是第二步外層參數的共變數
#   C 用前向差分：每個 ψc 的元素移一小步，在第二步的估計值上算梯度。第二步的模式另外編譯一次、把 ψc 當成
#   參數（ψc ~ flat()，不進最佳化），移動 ψc 只是換一個輸入值，不必每次重建模式
#   只修正第二步的外層參數。第二步 ψ 層的變數照原樣
# 被切斷的變數要是第一步的外層參數或 ψ 層變數。其他情形（每個單位的潛在變項）拒絕
cut_fit <- function(model, data, inits = list(), se = c("corrected", "naive"), h = 1e-4, ...) {
  se_given <- !missing(se)
  se <- match.arg(se)
  mods <- cut_modules(model, data)
  psi_c <- mods$psi
  # 模式裡 cut(se = ) 是 naive 或 corrected、而且沒有給 se 引數時照模式
  if (!se_given && !is.null(mods$se) && as.character(mods$se) %in% c("corrected", "naive")) se <- as.character(mods$se)
  # 模式裡 cut() 的設定：這條路（兩步的 ML / MAP）只認 se；draws、feedback 是抽樣用的。不靜默忽略
  if (!is.null(mods$se) && !as.character(mods$se) %in% c("auto", se)) {
    warning(sprintf("cut_fit: the model asks for cut(se = \"%s\"); the two-step fit uses se = \"%s\" (the `se` argument)",
      as.character(mods$se), se), call. = FALSE)
  }
  unused <- c(if (isTRUE(mods$feedback)) "feedback", if (!is.null(mods$draws) && !identical(as.numeric(mods$draws), 50)) "draws")
  if (length(unused)) warning("cut_fit: cut(", paste(unused, collapse = ", "), ") only applies to sampling; ignored here", call. = FALSE)
  start_of <- function(m) inits[intersect(names(inits), all.vars(m$expr))]
  # ... 分流（2026-12-20 審查）：產生器的引數（points、coords、latent、share）給 gen_model()，
  # 節點與 Hessian 的設定（K、nodes、node_scale、hessian、seed……）給 lumos_setup()，其餘（threads、maxit、chunk……）給 lumos_fit()
  dots <- list(...)
  gen_keys <- c("points", "coords", "latent", "share")
  setup_keys <- setdiff(names(formals(lumos_setup)), c("module", "points"))
  fit_keys <- setdiff(names(formals(lumos_fit)), c("spec", "data", "se"))
  bad <- setdiff(names(dots), c(gen_keys, setup_keys, fit_keys))
  if (length(bad)) stop("cut_fit: unknown argument(s): ", paste(bad, collapse = ", "), call. = FALSE)
  gen_args <- dots[intersect(names(dots), gen_keys)]
  setup_args <- dots[intersect(names(dots), setup_keys)]
  fit_args <- dots[intersect(names(dots), fit_keys)]
  if (!is.null(dots$points)) setup_args$points <- dots$points
  build <- function(m, dat, st) {
    g <- do.call(gen_model, c(list(m, dat, inits = st), gen_args))
    if (!gen_ok(g)) stop("cut_fit: a module could not be turned into a function: ", attr(g, "why"), call. = FALSE)
    g
  }
  setup <- function(g, extra = list()) do.call(lumos_setup, c(list(g), utils::modifyList(setup_args, extra)))
  # fixed 分給擁有那個名稱的模組（兩步的參數不同）
  fixed_all <- fit_args$fixed
  if (!is.null(fixed_all)) {
    owners <- c(all.vars(mods$m1$expr), all.vars(mods$m2$expr))
    if (length(setdiff(names(fixed_all), owners))) {
      stop("cut_fit: fixed names that are not parameters of either module: ", paste(setdiff(names(fixed_all), owners), collapse = ", "), call. = FALSE)
    }
  }
  run <- function(m, dat, st, se_fit = TRUE) {
    g <- build(m, dat, st)
    fa <- fit_args
    fa$fixed <- NULL
    if (!is.null(fixed_all)) {
      fx <- fixed_all[intersect(names(fixed_all), names(g$par))]
      if (length(fx)) fa$fixed <- fx
    }
    list(gen = g, fit = do.call(lumos_fit, c(list(setup(g), se = se_fit), fa)))
  }
  # naive：第一步只要 ψc 的值，不算它的 Hessian 與共變數
  s1 <- run(mods$m1, cut_data1(mods, data), start_of(mods$m1), se_fit = se == "corrected")
  # 第一步：ψc 在自然尺度的值與共變數。統一照 psi_c 順序索引，避免與 nat$var 順序不同造成張冠李戴
  nat <- lumos_natural(s1$fit)
  if (!all(psi_c %in% nat$var)) stop("cut_fit: cut variables must be parameters of the first module: ", paste(setdiff(psi_c, nat$var), collapse = ", "), call. = FALSE)
  pick_idx <- unlist(lapply(psi_c, \(v) which(nat$var == v)), use.names = FALSE)
  to_arr <- function(x, sh) {
    if (length(sh) <= 1L) return(x)
    # 產生器的自然尺度採行優先（column-major），一般 torch 張量採列優先（row-major）
    if (identical(nat$order, "col")) array(x, sh) else aperm(array(x, rev(sh)), rev(seq_along(sh)))
  }
  vals <- lapply(stats::setNames(psi_c, psi_c), \(v) to_arr(nat$est[nat$var == v], nat$shape[[v]]))
  v1 <- if (!is.null(nat$vcov)) nat$vcov[pick_idx, pick_idx, drop = FALSE]
  if (se == "corrected" && is.null(v1)) stop("cut_fit: the first module has no covariance (its Hessian is not positive definite); use se = \"naive\"", call. = FALSE)
  s2 <- run(mods$m2, c(data, vals), start_of(mods$m2))
  f2 <- s2$fit
  th2 <- setdiff(names(f2$par), f2$spec$psi)
  k2 <- length(lumos_pack(f2$par[th2]))
  out <- list(stage1 = s1$fit, stage2 = f2, cut = psi_c, cut_values = vals, vcov_cut = v1, par = f2$par, value = f2$value, vcov_naive = f2$vcov, vcov = f2$vcov, se_kind = "naive")
  if (se == "corrected" && !is.null(f2$vcov)) {
    x1 <- nat$est[pick_idx]
    # 固定沿用第二步實際擬合完的節點數與後端算梯度，不重跑自動加節點迴圈或最佳化器
    k_used <- if (!is.null(f2$records$nodes_auto)) f2$records$nodes_auto$K else f2$spec$K
    # 第二步的節點設定全部照搬（points、K、M、nodes、node_scale、seed），只換代入的 ψc
    sp_f2 <- f2$spec
    node_args <- list(points = if (isTRUE(sp_f2$points_given)) sp_f2$points, K = k_used, M = sp_f2$M, nodes = sp_f2$nodes, node_scale = sp_f2$node_scale,
      seed = sp_f2$seed)
    node_args <- node_args[intersect(names(Filter(Negate(is.null), node_args)), names(formals(lumos_setup)))]
    engine_of <- function(g) {
      suppressWarnings(do.call(lumos_fit, c(list(setup(g, node_args), maxit = 0L), fit_args[setdiff(names(fit_args), "maxit")])))$engine
    }
    # 只編譯一次：第二步的模式加上 ψc ~ flat(dim = )。梯度的元素照第二步外層參數的順序取出
    grad2 <- tryCatch({
      m2c <- mods$m2
      m2c$expr <- as.call(c(as.list(m2c$expr), lapply(psi_c, function(v) {
        d <- dim(vals[[v]]) %||% length(vals[[v]])
        call("~", as.name(v), if (identical(as.integer(d), 1L)) quote(flat()) else bquote(flat(dim = .(as.integer(d)))))
      })))
      gc2 <- build(m2c, data, c(start_of(mods$m2), vals))
      th_c <- setdiff(names(gc2$par), gc2$psi)
      n_c <- vapply(gc2$par[th_c], \(t) t$numel(), numeric(1))
      if (!all(th2 %in% th_c) || !all(psi_c %in% th_c) || any(n_c[psi_c] != lengths(vals[psi_c])) ||
        any(n_c[th2] != vapply(f2$par[th2], \(t) t$numel(), numeric(1)))) stop("layout")
      ends <- cumsum(n_c)
      keep <- unlist(lapply(th2, \(nm) ends[[nm]] - n_c[[nm]] + seq_len(n_c[[nm]])), use.names = FALSE)
      ec <- engine_of(gc2)
      shape_c <- lapply(gc2$par[psi_c], \(t) t$shape)
      function(v) {
        par <- c(f2$par, lapply(stats::setNames(psi_c, psi_c), \(nm) torch::torch_tensor(as.numeric(v[[nm]]), dtype = dt64())$reshape(shape_c[[nm]])))
        ec$eval(par[names(gc2$par)])$g[keep]
      }
    }, error = function(e) NULL)
    single <- !is.null(grad2)
    # 編譯不出來（ψc 不能當成沒有限制的參數）時退回逐次重建
    if (!single) grad2 <- function(v) engine_of(build(mods$m2, c(data, v), start_of(mods$m2)))$eval(f2$par)$g
    g0 <- grad2(vals)
    C <- vapply(seq_along(x1), \(i) {
      hi <- h * (1 + abs(x1[i]))
      xi <- replace(x1, i, x1[i] + hi)
      at <- 0L
      v <- lapply(stats::setNames(psi_c, psi_c), \(nm) {
        sh <- nat$shape[[nm]]
        n_el <- length(vals[[nm]])
        b <- xi[at + seq_len(n_el)]
        at <<- at + n_el
        to_arr(b, sh)
      })
      (grad2(v) - g0) / hi
    }, numeric(k2))
    C <- matrix(C, k2)
    V2 <- f2$vcov[seq_len(k2), seq_len(k2), drop = FALSE]
    dV2 <- V2 %*% C %*% v1 %*% t(C) %*% V2
    out$vcov[seq_len(k2), seq_len(k2)] <- V2 + dV2
    if (nrow(out$vcov) > k2) {
      # 第二步含 ψ 層時同步傳遞外層不確定性增量到 (θ, ψ) 與 (ψ, ψ) 區塊，維持聯合共變數正定
      V21 <- f2$vcov[(k2 + 1L):nrow(f2$vcov), seq_len(k2), drop = FALSE]
      # V2 can be singular (fixed elements have zero rows): a pseudo-inverse over the free part
      J2 <- V21 %*% cut_pinv(V2)
      out$vcov[(k2 + 1L):nrow(out$vcov), seq_len(k2)] <- V21 + J2 %*% dV2
      out$vcov[seq_len(k2), (k2 + 1L):nrow(out$vcov)] <- t(out$vcov[(k2 + 1L):nrow(out$vcov), seq_len(k2)])
      out$vcov[(k2 + 1L):nrow(out$vcov), (k2 + 1L):nrow(out$vcov)] <- out$vcov[(k2 + 1L):nrow(out$vcov), (k2 + 1L):nrow(out$vcov)] + J2 %*% dV2 %*% t(J2)
    }
    out$cross_hessian <- C
    out$cross_single_compile <- single
    out$se_kind <- "corrected"
  }
  out$se <- sqrt(diag(out$vcov))
  structure(out, class = "cut_fit")
}

# pseudo-inverse of a symmetric matrix (eigenvalues below a relative 1e-12 treated as 0)
cut_pinv <- function(V) {
  e <- eigen(0.5 * (V + t(V)), symmetric = TRUE)
  keep <- e$values > 1e-12 * max(abs(e$values), 1e-300)
  if (!any(keep)) return(matrix(0, nrow(V), ncol(V)))
  e$vectors[, keep, drop = FALSE] %*% (t(e$vectors[, keep, drop = FALSE]) / e$values[keep])
}
