# P4b（2026-12-15）：torch 引擎仍要用、原本放在 RTMB 引擎檔裡的共用函式。舊檔封存到 jaba-golden
# （archive/jaba.torch-p4b/），這裡的定義和封存前逐字相同，只換了位置。每段開頭註明原本的檔案
#' @importFrom torch linalg_cholesky_ex linalg_cholesky torch_cat torch_diagonal torch_eye
NULL

# ---- 原本在 R/bayes.R ----
# 同 aghq::normalize_logpost()（aghq 0.4.1）：GHe 格點依眾數與 Hessian 縮放，在每個節點算 log 後驗，
# 再加權 log-sum-exp 得 log p(y)。差別只在節點的求值可以用 parallel::mclapply() 分到多核心
# （fork 後各行程有自己的 TMB 物件；Windows 上 cores 只能是 1）。回傳結構和 aghq 相同
grid_normalize <- function(optres, k, basegrid = NULL, cores = 1L) {
  d <- length(optres$mode)
  thegrid <- if (is.null(basegrid)) {
    mvQuad::createNIGrid(dim = d, type = "GHe", level = k, ndConstruction = "product")
  } else {
    with(basegrid, mvQuad::createNIGrid(dim = dim, type = type, level = level, ndConstruction = ndConstruction))
  }
  # 稀疏格點的重複節點與零權重節點（E53）：mvQuad 只在節點浮點值完全相同時合併，GH 的中間節點是 ±1e-16
  # 而不是 0，所以同一點常出現好幾次（d = 16 level 4 約 8%）；另有理論上權重為 0 的點（d = 5 level 4：
  # 151 點中 40 點）。在標準化的格點上用容差合併、丟掉零權重，每個點只求值一次。仿射的 rescale 不改變分組
  base_nodes <- matrix(mvQuad::getNodes(thegrid), ncol = d)
  base_w <- as.vector(mvQuad::getWeights(thegrid))
  mvQuad::rescale(thegrid, m = optres$mode, C = Matrix::forceSymmetric(chol2inv(chol(optres$hessian))), dec.type = 2)
  nodes <- matrix(mvQuad::getNodes(thegrid), ncol = d)
  weights <- as.vector(mvQuad::getWeights(thegrid))
  key <- apply(round(base_nodes, 10) + 0, 1, paste, collapse = ",")
  grp <- match(key, unique(key))
  first <- !duplicated(grp)
  nodes <- nodes[first, , drop = FALSE]
  weights <- as.vector(tapply(weights, grp, sum))
  w_base <- as.vector(tapply(base_w, grp, sum))
  keep <- abs(w_base) > 1e-12 * sum(abs(w_base))
  nodes <- nodes[keep, , drop = FALSE]
  weights <- weights[keep]
  rows <- lapply(seq_len(nrow(nodes)), \(i) nodes[i, ])
  cores <- if (.Platform$OS.type == "windows") 1L else max(1L, as.integer(cores))
  cores <- torch_cores(cores, "jaba_elgm")
  logpost <- if (is.function(optres$ff$fn_rows)) {
    as.numeric(optres$ff$fn_rows(nodes))
  } else if (cores > 1 && length(rows) > cores) {
    unlist(parallel::mclapply(rows, optres$ff$fn, mc.cores = cores))
  } else {
    vapply(rows, optres$ff$fn, numeric(1))
  }
  nw <- as.data.frame(nodes)
  names(nw) <- paste0("theta", seq_len(d))
  nw$weights <- weights
  nw$logpost <- logpost
  ok <- is.finite(logpost)
  if (!all(ok)) {
    warning(sprintf("jaba_elgm: the log posterior is not finite at %d of %d grid points; they get weight 0",
      sum(!ok), length(ok)), call. = FALSE)
  }
  lw <- logpost[ok] + log(abs(nw$weights[ok]))
  sg <- sign(nw$weights[ok])
  top <- max(lw)
  signed_sum <- sum(sg * exp(lw - top))
  # 帶號總和 ≤ 0：負權重的項壓過正的，代表後驗離高斯太遠、這個格點近似極粗（Heiss & Winschel 2008 §3.4）。
  # 以前 log() 給 NaN、沒有說明（E54）
  if (!is.finite(signed_sum) || signed_sum <= 0) {
    stop(paste0("jaba_elgm: the sparse grid's signed sum of weights times posterior is not positive, so the grid ",
      "cannot approximate this posterior (it is far from Gaussian). Use grid = \"product\", a higher level, ",
      "or jaba_mcmc()"), call. = FALSE)
  }
  lognormconst <- top + log(signed_sum)
  nw$logpost_normalized <- logpost - lognormconst
  nw$logpost_normalized[!ok] <- -Inf
  # 相消比 κ = Σ|w p| / Σ w p：乘積格點是 1；稀疏格點大時，節點重用的動差與分位數不可靠
  cancel <- sum(exp(lw - top)) / signed_sum
  list(nodesandweights = nw, grid = thegrid, lognormconst = lognormconst, cancel = cancel)
}
# 逐元素的界限轉換：x = to_x(u)
outer_transform <- function(lower, upper) {
  lo_fin <- is.finite(lower)
  up_fin <- is.finite(upper)
  both <- lo_fin & up_fin
  lo_only <- lo_fin & !up_fin
  up_only <- up_fin & !lo_fin
  width <- upper - lower
  to_x <- function(u) {
    x <- u
    x[lo_only] <- lower[lo_only] + exp(u[lo_only])
    x[up_only] <- upper[up_only] - exp(u[up_only])
    x[both] <- lower[both] + width[both] * stats::plogis(u[both])
    x
  }
  # 眾數剛好在界限上（例如 tau 的 MAP 是下界）時 log(0) = -Inf：先往內移一點，u 才是有限的
  # （之前 jaba_elgm() 報 "infinite or missing values"，MH 的鏈完全不動）
  to_u <- function(x) {
    u <- x
    u[lo_only] <- log(pmax(x[lo_only] - lower[lo_only], 1e-8 * pmax(1, abs(lower[lo_only]))))
    u[up_only] <- log(pmax(upper[up_only] - x[up_only], 1e-8 * pmax(1, abs(upper[up_only]))))
    pr <- (x[both] - lower[both]) / width[both]
    u[both] <- stats::qlogis(pmin(pmax(pr, 1e-10), 1 - 1e-10))
    u
  }
  dx_du <- function(u) {
    d <- rep(1, length(u))
    d[lo_only] <- exp(u[lo_only])
    d[up_only] <- -exp(u[up_only])
    pr <- stats::plogis(u[both])
    d[both] <- width[both] * pr * (1 - pr)
    d
  }
  log_jac <- function(u) {
    pr <- stats::plogis(u[both])
    sum(u[lo_only | up_only]) + sum(log(width[both]) + log(pr) + log1p(-pr))
  }
  dlog_jac <- function(u) {
    d <- rep(0, length(u))
    d[lo_only | up_only] <- 1
    d[both] <- 1 - 2 * stats::plogis(u[both])
    d
  }
  d2x_du2 <- function(u) {
    d <- rep(0, length(u))
    d[lo_only] <- exp(u[lo_only])
    d[up_only] <- -exp(u[up_only])
    pr <- stats::plogis(u[both])
    d[both] <- width[both] * pr * (1 - pr) * (1 - 2 * pr)
    d
  }
  # log Jacobian 的 Hessian 是對角的
  d2log_jac <- function(u) {
    d <- rep(0, length(u))
    pr <- stats::plogis(u[both])
    d[both] <- -2 * pr * (1 - pr)
    d
  }
  list(to_x = to_x, to_u = to_u, dx_du = dx_du, log_jac = log_jac, dlog_jac = dlog_jac,
    d2x_du2 = d2x_du2, d2log_jac = d2log_jac)
}
# jaba_psis() 在沒有 loo 與 posterior 時的備援（平時不用）。
# PSIS 的 Pareto k：最大的 M = min(0.2 S, 3 sqrt(S)) 個權重，超過門檻的部分配廣義 Pareto 分配
# （Zhang & Stephens, 2009 的估計，加上 Vehtari et al., 2024 的弱資訊修正 (M k + 5) / (M + 10)）
pareto_k <- function(lw) {
  n <- length(lw)
  m <- ceiling(min(0.2 * n, 3 * sqrt(n)))
  if (n < 10 || m < 5) return(NA_real_)
  lw <- sort(lw - max(lw))
  cutoff <- lw[n - m]
  x <- exp(lw[(n - m + 1):n]) - exp(cutoff)
  if (all(x <= 0)) return(NA_real_)
  x <- sort(x)
  n_x <- length(x)
  n_grid <- 30 + floor(sqrt(n_x))
  jj <- seq_len(n_grid)
  xstar <- x[floor(n_x / 4 + 0.5)]
  theta <- 1 / x[n_x] + (1 - sqrt(n_grid / (jj - 0.5))) / 3 / xstar
  prof <- vapply(theta, \(th) {
    k <- mean(log1p(-th * x))
    log(-th / k) - k - 1
  }, numeric(1))
  l_theta <- n_x * prof
  w_theta <- exp(l_theta - max(l_theta))
  w_theta <- w_theta / sum(w_theta)
  theta_hat <- sum(theta * w_theta)
  k <- mean(log1p(-theta_hat * x))
  (n_x * k + 10 * 0.5) / (n_x + 10)
}

# ---- 原本在 R/build.R ----
# 支撐為正的分配（預設下界、sr 格點的支撐檢查）
positive_dists <- c("dgamma", "dexp", "dlnorm", "dinvgamma", "dweib", "dchisq", "dpar", "dhalfflat", "dpc_sd", "dpc_prec")
# 呼叫的引數，去掉空的（例如 T(dnorm(0, 1), 0, ) 留空的上界）；空引數不能當成值傳遞
call_args <- function(e) {
  args <- as.list(e)[-1]
  if (length(args) == 0) return(args)
  args[as.character(args) != ""]
}

# ---- 原本在 R/casewise.R ----
# Gauss–Hermite 法則（機率論版，對標準常態）：Golub–Welsch
gh_rule <- function(q) {
  # 用 lumos 的那一份（lumos 搬移第 0 步）；lumos 另外把權重正規化到和為 1，差在 1e-16 的量級
  r <- lumos::lumos_ghq_1d(q)
  list(nodes = r$nodes, weights = r$weights)
}
# 7 次完全對稱求積規則，權重函數 N(0, I_d)，d = 3–6（doc2 E61、E62；doc1 §3.6）。
# 軌道 {0}、{±r e_i}、{±s e_i ± s e_j}、{(±t, ..., ±t)}，共 2^d + 2d² + 1 點（d = 3／4／5／6：27／49／83／137），
# 這是 Stroud (1971) E_n^{r²} 7-1 的軌道結構。和乘積 q = 4 一樣對 7 次多項式精確，所以在 Bilodeau et al. 的
# 速率類 r = 2，但點數少很多（乘積 q = 4：64／256／1,024／4,096）。
# 半徑與權重由動差方程解出（R = r²、S = s²、T = t²，W1 = 2 w1，W3 = 2^d w3）：
#   x1²x2²x3²：W3 T³ = 1；x1⁴x2²：4 w2 S³ = 2；x1²x2²：4 w2 S² + W3 T² = 1，所以 S = 2T / (T − 1)；
#   x1²、x1⁴、x1⁶：W1 R^k + 4(d − 1) w2 S^k + W3 T^k = 1、3、15，消去 W1、R 後剩 T 的一條方程。
# 每個 d 有兩個根，取 T 最小的那個（最大半徑較小；d = 3 時 4.4 對 7.1）。d = 3–6 時所有權重為正；
# d = 7 中心權重為負，d ≥ 8 沒有解（W1 R³ = 16 − 2d ≤ 0），所以只用到 d = 6。
# 回傳 x（點 × d）與 w（和為 1）；單項式精確度見 tests/testthat/test-l3-quadrature-rules.R
stroud7_rule <- function(d) {
  # 用 lumos 的那一份（lumos 搬移第 0 步），回傳格式照舊：x（點 × d）與 w
  if (!d %in% 3:6) stop("stroud7_rule: d must be 3 to 6", call. = FALSE)
  r <- lumos::lumos_stroud7(d)
  list(x = unname(r$nodes), w = r$weights)
}
# 單位標記：潛在節點經由確定性節點與資料連起來的群組（union-find）。
# 從潛在節點沿邊往下傳；資料或外層參數這類隨機節點不往下傳（它們的值是常數）
unit_labels <- function(ir, latent, marginalize, idx) {
  n_g <- ir_n_rows(ir)
  # 每個潛在變數估計的元素（依參數向量的順序）所在的列；沒有隨機宣告的元素是 NA
  elem_gid <- integer(0)
  elem_name <- character(0)
  for (v in latent) {
    el <- idx[[v]]
    g <- ir$def[[v]][el] %||% rep(NA_integer_, length(el))
    g[!is.na(g) & !ir$row_stoch[g]] <- NA_integer_
    elem_gid <- c(elem_gid, g)
    elem_name <- c(elem_name, ir_elem_names(ir, v, el))
  }
  z_gid <- if (length(marginalize) > 0) ir_var_rows(ir, marginalize) else integer(0)
  seeds <- unique(c(elem_gid[!is.na(elem_gid)], z_gid))
  # 標記會傳到的列：潛在列往下，經過決定性列；資料或外層參數這類隨機列收到標記但不往下傳
  labeled <- logical(n_g)
  labeled[ir_dependents(ir, seeds)] <- TRUE
  passes <- labeled & (!ir$row_stoch | seq_len(n_g) %in% seeds)
  e <- ir$edges[passes[ir$edges$from], , drop = FALSE]
  # union-find：沿這些邊連起來的列是同一個單位
  parent <- seq_len(n_g)
  find <- function(x) {
    while (parent[x] != x) x <- parent[x]
    x
  }
  for (j in seq_len(nrow(e))) {
    ra <- find(e$from[j])
    rb <- find(e$to[j])
    if (ra != rb) parent[rb] <- ra
  }
  root <- rep(NA_real_, n_g)
  lab_rows <- which(labeled)
  root[lab_rows] <- vapply(lab_rows, \(g) as.numeric(find(g)), numeric(1))
  # 單位編號依潛在元素出現的順序（每人一個 theta 時，單位 i 就是第 i 人）
  unit_root <- unique(root[c(elem_gid, z_gid)])
  unit_gid <- match(root, unit_root)
  z_names <- if (length(marginalize) > 0) {
    unlist(lapply(z_gid, \(g) ir_row_name(ir, g)))
  } else {
    character(0)
  }
  seed_name <- c(elem_name, z_names)
  seed_gid <- c(elem_gid, z_gid)
  list(unit_gid = unit_gid, n_unit = length(unit_root), elem_unit = unit_gid[elem_gid], elem_name = elem_name,
    elem_gid = elem_gid, unit_nodes = seed_name, unit_of_node = unit_gid[seed_gid], node_gid = seed_gid)
}

# ---- 原本在 R/codegen.R ----
# 把索引變數換成向量常數，二維以上的索引改成 cbind 矩陣索引
# 常數範圍的加總展開成逐項：sum(X[p, i, 1:4]) → X[p, i, 1] + ... + X[p, i, 4]，
# .lse(X[p, i, 1:4]) → .lse_n(X[p, i, 1], ..., X[p, i, 4])，prod(pow(a[i, 1:K], Q[j, 1:K])) → 逐項相乘，
# inprod(a[1:K], b[1:K]) → 逐項乘積的和。展開後就能向量化（每項是一個 cbind 索引）。
# 引數裡的範圍都要能在常數環境 env 算出（例如 1:4、1:K），而且長度相同；含迴圈索引（1:K[i]）的不展開
expand_ranges <- function(e, env) {
  if (!is.call(e)) return(e)
  for (i in seq_along(e)[-1]) {
    if (!is.null(e[[i]]) && !identical(e[[i]], quote(expr = ))) e[[i]] <- expand_ranges(e[[i]], env)
  }
  fn <- as.character(e[[1]])[1]
  if (fn == "inprod" && length(e) == 3) {
    e <- call("sum", call("*", e[[2]], e[[3]]))
    fn <- "sum"
  }
  if (!fn %in% c("sum", "prod", ".lse") || length(e) != 2) return(e)
  arg <- e[[2]]
  ranges <- list()
  multi_range <- FALSE
  is_range <- function(x) is.call(x) && identical(x[[1]], as.name(":"))
  collect <- function(x) {
    if (!is.call(x)) return(invisible())
    if (is_range(x)) {
      ranges[[length(ranges) + 1]] <<- x
      return(invisible())
    }
    # 同一個索引裡有兩個範圍（W[1:2, 1:2]）是外積，不是逐項配對：不展開，交給逐列迴圈
    if (identical(x[[1]], as.name("[")) && sum(vapply(as.list(x)[-(1:2)], is_range, logical(1))) > 1) {
      multi_range <<- TRUE
    }
    for (a in call_args(x)) collect(a)
  }
  collect(arg)
  if (length(ranges) == 0 || multi_range) return(e)
  # 不同的範圍式子（a[1:K] * b[1:J]）也不展開
  if (length(unique(vapply(ranges, \(r) paste(deparse(r), collapse = ""), character(1)))) > 1) return(e)
  vals <- lapply(ranges, \(r) tryCatch(eval(r, env), error = function(err) NULL))
  ok <- all(vapply(vals, \(v) is.numeric(v) && length(v) > 0 && length(v) <= 200, logical(1)))
  if (!ok || !all(vapply(vals, \(v) identical(as.numeric(v), as.numeric(vals[[1]])), logical(1)))) return(e)
  replace_range <- function(x, v) {
    if (!is.call(x)) return(x)
    if (identical(x[[1]], as.name(":"))) return(as.integer(v))
    as.call(c(list(x[[1]]), lapply(as.list(x)[-1], replace_range, v = v)))
  }
  terms <- lapply(vals[[1]], \(v) replace_range(arg, v))
  if (fn == ".lse") return(as.call(c(list(as.name(".lse_n")), terms)))
  op <- if (fn == "sum") "+" else "*"
  Reduce(\(acc, t) call(op, acc, t), terms[-1], terms[[1]])
}
vectorize_expr <- function(e, sub) {
  if (is.name(e)) {
    nm <- as.character(e)
    if (nm %in% names(sub)) return(sub[[nm]])
    return(e)
  }
  if (!is.call(e)) return(e)
  if (identical(e[[1]], as.name("["))) {
    var <- e[[2]]
    idx <- lapply(as.list(e)[-(1:2)], vectorize_expr, sub = sub)
    if (length(idx) == 1) return(as.call(c(list(as.name("["), var), idx)))
    return(as.call(list(as.name("["), var, as.call(c(list(as.name("cbind")), idx)))))
  }
  as.call(c(list(e[[1]]), lapply(as.list(e)[-1], vectorize_expr, sub = sub)))
}

# ---- 原本在 R/jaba.R ----
# 路徑 1（integrate × laplace）專用的差分 Hessian：lumos_fd_hessian_central() 加上內層眾數的熱啟動（TE88）。
# 只有 obj$inner_u 存在時才用，其他情況用 lumos_fd_hessian_central()。之後可把 inner = 移進 lumos。
# 以下是原本 scaled_hessian() 的說明：
# 數值 Hessian（對梯度做中心差分），每個參數的步長跟著它自己的尺度走。
# numDeriv 對 |x| < 1.8e-5 的參數用絕對步長 1e-4，optimHess（sdreport 對有 random 的模式用它）
# 用絕對步長 1e-3；參數的 SE 遠小於這些步長時，梯度在一步之內就彎了，曲率被低估。
# 實測：GLMM 的 x 乘 1e5，beta1 = 1.45e-5，numDeriv 的 SE 少 6%，sdreport 的 SE 多 6 倍。
# 做法：從 1e-3 * max(|x|, 1) 開始，步長每次除以 10，直到相鄰兩次的曲率差不到 1%，用較小的那個步長。
# 曲率對步長不一定單調（同一例在 100、10、1 個 SE 的步長上先升後降），所以看的是「穩定了沒」。
# 一直不穩定（例如跑向無限遠、曲率幾乎是 0）就用起始步長，免得縮進梯度的數值雜訊裡。
# 起始步長已經不到條件 SE（1 / sqrt(曲率)）的 1/10 時不再縮小：中心差分的截斷誤差相對於曲率約是
# (步長 / 曲率變化的尺度)² / 6（NR 第 5.7 節）；概似接近常態時曲率在一個 SE 之內變化不大，所以誤差不到 0.2%。
# 步長遠大於 SE 時差分低估曲率、高估 SE，但高估後的 SE 通常仍比步長小很多（E44 的 GLMM：高估 6 倍），照樣會縮小。
# 這樣多數參數只要 2 次梯度，不是 4 次（有 Laplace 層時每次梯度都是一次內層最佳化：TPPCM 題目參數
# Laplace、34 個外層參數時一個 Hessian 要幾分鐘）
# inner = list(get = , set = )：內層 Laplace 眾數的讀取與設定起點（TE88）。給了的話，呼叫端要保證最後一次 gr 是在 x
# 算的（此時內層眾數就是 u(x)）。+h 那一點從 u(x) 出發，−h 那一點從線性外插 2 u(x) − u(x + h) 出發，
# 內層 Newton 通常少走幾步；不給就沿用上一次的眾數當起點
fd_hessian_inner <- function(gr, x, start = 1e-3, max_shrink = 8, rel_tol = 0.01, se_frac = 0.1, inner = NULL) {
  n <- length(x)
  u_c <- if (!is.null(inner)) tryCatch(inner$get(), error = function(e) NULL) else NULL
  # 一個步長的中心差分：整條梯度差（Hessian 的第 k 欄）與第 k 個元素的曲率。
  # 選定步長後直接用存下的那一欄，不再多算兩次梯度（有 Laplace 時每次梯度都是一次內層最佳化）
  diff_col <- function(k, step_k) {
    e <- replace(numeric(n), k, step_k)
    xp <- x + e
    xm <- x - e
    if (!is.null(u_c)) inner$set(u_c)
    g_p <- as.numeric(gr(xp))
    if (!is.null(u_c)) {
      u_p <- tryCatch(inner$get(), error = function(e) NULL)
      if (!is.null(u_p)) inner$set(u_c * 2 - u_p)
    }
    # 分母用實際走的距離（E44）
    col <- (g_p - as.numeric(gr(xm))) / (xp[k] - xm[k])
    list(col = col, curv = abs(col[k]))
  }
  h <- matrix(0, n, n)
  for (k in seq_len(n)) {
    s <- start * max(abs(x[k]), 1)
    first <- diff_col(k, s)
    if (is.finite(first$curv) && first$curv > 0 && s <= se_frac / sqrt(first$curv)) {
      h[, k] <- first$col
      next
    }
    # 第一步就跨出定義域（例如 SD 是 5e-5 而步長 1e-3）：先縮小到有限為止
    tries <- 0
    while (!is.finite(first$curv) && tries < max_shrink) {
      s <- s / 10
      first <- diff_col(k, s)
      tries <- tries + 1
    }
    prev <- first
    chosen <- first
    for (i in seq_len(max_shrink)) {
      nxt <- diff_col(k, s / 10)
      if (!is.finite(prev$curv) || !is.finite(nxt$curv)) break
      s <- s / 10
      if (abs(nxt$curv - prev$curv) <= rel_tol * max(nxt$curv, prev$curv)) {
        chosen <- nxt
        break
      }
      prev <- nxt
    }
    h[, k] <- chosen$col
  }
  if (!is.null(u_c)) inner$set(u_c)
  h <- real_matrix(h)
  (h + t(h)) / 2
}
# Hessian 變成複數矩陣時（kp08、d07 的 summary 實測：base::eigen 改用複數的 zheev 而失敗；
# 來源未查明，可能是 RTMB 的 AD 值以複數編碼外洩）。虛部全為 0 時取實部，否則當作算不出來
real_matrix <- function(h) {
  d <- dim(h)
  if (is.complex(h)) {
    # 虛部不是 0：不是數值，是錄帶中的編碼，不能當 Hessian 用
    if (any(Im(h) != 0)) return(matrix(NaN, d[1], d[2]))
    h <- Re(h)
  }
  matrix(as.numeric(h), d[1], d[2])
}

# ---- 原本在 R/mcmc.R ----
# 亂數種子：設定後在呼叫者離開時還原全域 RNG，函數不改變使用者之後的亂數
local_seed <- function(seed, envir = parent.frame()) {
  if (is.null(seed)) return(invisible())
  had_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old <- if (had_seed) get(".Random.seed", envir = globalenv()) else NULL
  restore <- function() {
    if (had_seed) assign(".Random.seed", old, envir = globalenv())
    if (!had_seed && exists(".Random.seed", envir = globalenv(), inherits = FALSE)) rm(".Random.seed", envir = globalenv())
  }
  do.call(on.exit, list(call("(", as.call(list(restore))), add = TRUE), envir = envir)
  set.seed(seed)
  invisible()
}

# ---- 原本在 R/torch_elgm.R ----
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

# ---- 原本在 R/torch_louis.R ----
undef0 <- function(g, ref_t) if (is_undefined_tensor(g)) torch_zeros_like(ref_t) else g


# ELGM 格點的平行工作行程（PSOCK）。每個行程載入 jaba.torch、單執行緒，建一份和主行程相同的目標函數，
# 在 centre 凍結 integrate() 中心。fn_rows(X) 把 X 的列（自然尺度的外層參數）分成小塊、負載平衡地分給各行程，
# 回傳 obj$fn 的值（報錯給 Inf）
elgm_worker_pool <- function(cores, model, data, inits, bayes, points, adaptive, centre) {
  cl <- parallel::makePSOCKcluster(cores)
  ok <- FALSE
  on.exit(if (!ok) parallel::stopCluster(cl), add = TRUE)
  # 主行程的 jaba.torch.* 選項（例如 jaba.torch.jit）一併帶到工作行程，兩邊才是同一個目標函數的同一種求值
  opts <- options()[grep("^jaba\\.torch\\.", names(options()))]
  parallel::clusterCall(cl, function(libs, opts, model, data, inits, bayes, points, adaptive, centre) {
    .libPaths(libs)
    options(opts)
    suppressMessages(requireNamespace("jaba.torch", quietly = TRUE))
    torch::torch_set_num_threads(1L)
    obj <- suppressWarnings(suppressMessages(jaba.torch::as_objective(model, data, inits = inits, bayes = bayes,
      points = points, adaptive = adaptive, he_mode = "none")))
    if (isTRUE(adaptive) && is.function(obj$refresh_centers) && !is.null(centre)) invisible(obj$refresh_centers(centre))
    assign(".jaba_elgm_obj", obj, envir = globalenv())
    NULL
  }, .libPaths(), opts, model, data, inits, bayes, points, adaptive, centre)
  ok <- TRUE
  fn_rows <- function(X) {
    X <- matrix(X, nrow = nrow(X))
    n_chunk <- min(nrow(X), 4L * length(cl))
    idx <- parallel::splitIndices(nrow(X), n_chunk)
    res <- parallel::clusterApplyLB(cl, lapply(idx, function(ii) X[ii, , drop = FALSE]), function(Xi) {
      o <- get(".jaba_elgm_obj", envir = globalenv())
      vapply(seq_len(nrow(Xi)), function(i) tryCatch(as.numeric(o$fn(Xi[i, ])), error = function(e) Inf), numeric(1))
    })
    out <- numeric(nrow(X))
    for (j in seq_along(idx)) out[idx[[j]]] <- res[[j]]
    out
  }
  # report_rows(X, vars)：在 X 的每一列呼叫 obj$report，只帶回 vars 的 mode、sd、tmc_mean（auto-psi 的格點混合用）
  report_rows <- function(X, vars) {
    X <- matrix(X, nrow = nrow(X))
    n_chunk <- min(nrow(X), 4L * length(cl))
    idx <- parallel::splitIndices(nrow(X), n_chunk)
    res <- parallel::clusterApplyLB(cl, lapply(idx, function(ii) X[ii, , drop = FALSE]), function(Xi, vars) {
      o <- get(".jaba_elgm_obj", envir = globalenv())
      lapply(seq_len(nrow(Xi)), function(i) {
        r <- o$report(unname(as.numeric(Xi[i, ])))
        list(mode = r$mode[vars], sd = r$sd[vars], tmc_mean = r$tmc_mean[vars])
      })
    }, vars = vars)
    out <- vector("list", nrow(X))
    for (j in seq_along(idx)) out[idx[[j]]] <- res[[j]]
    out
  }
  list(fn_rows = fn_rows, report_rows = report_rows, stop = function() try(parallel::stopCluster(cl), silent = TRUE))
}
