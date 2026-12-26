# 加總掉的類別（enumerate()）：每一類的起始值相同時，梯度對每一類都一樣，最佳化會停在「各類相同」的鞍點，兩類印出一樣的值，
# 而最佳化器回報收斂。有幾類（幾乎）相同時，那個點可以是鞍點、比較差的局部最大值，或者就是最大值（資料撐不起那麼多類）。
# 只看「相同」分不出來，所以：從那個點加上隨機位移重新出發。
#   找到更好的：起始值是預設的，就換成最好的一次並說明；類別的起始值是使用者給的，結果不動，convergence = 1，附上更好的起始值
#   沒有更好的：訊息矩陣正定就是最大值，convergence 不動，只說明；不正定（平的方向）convergence = 1

# 產生器給模組的資料：z，由 z 索引的外層參數（軸、維度、自由元素、位移的尺度），使用者給過起始值的類別參數，
# 與「各變數的自然尺度值」的函數（new_E 已經瘦身，不帶 IR）
gen_class_info <- function(ir, mz, prog, fx, new_E) {
  z <- mz$z
  axis <- list()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1L]], as.name("[")) && is.name(e[[2L]]) && (v <- as.character(e[[2L]])) %in% fx) {
      for (k in seq_along(e)[-(1:2)]) if (!identical(e[[k]], quote(expr = )) && z %in% all.vars(e[[k]])) axis[[v]] <<- k - 2L
    }
    for (a in as.list(e)[-1L]) if (!missing(a)) walk(a)
  }
  for (d in ir$decls) walk(d$rhs)
  # 決定類別機率的參數（z 的分配裡的，直接或經過決定性變數）：它們的起始值照原來的，不動
  weight <- all.vars(as.call(c(quote(list), as.list(ir$decls[[mz$z_decl]]$rhs))))
  repeat {
    up <- unlist(lapply(ir$decls, \(d) if (!identical(d$type, "stoch") && d$target %in% weight) all.vars(d$rhs)))
    if (!length(setdiff(up, weight))) break
    weight <- union(weight, up)
  }
  weight <- intersect(weight, fx)
  axis <- axis[setdiff(names(axis), weight)]
  # 類別的參數不是用 [z] 索引的（ifelse(z == 1, m1, m2)、綁在一起的元素）：其他參數全部各自位移
  vars <- if (length(axis)) names(axis) else setdiff(fx, weight)
  data <- prog$meta$data_used %||% ir$inputs
  one <- function(v) {
    e <- prog$entries[[v]]
    u <- tryCatch(jaba.ir::ir_prior_scale(ir, v, data), error = \(err) 1)
    list(kind = e$kind, dims = as.integer(ir$vars[[v]]$dims %||% e$n_tot), axis = if (!isTRUE(mz$multi)) axis[[v]],
      free = e$est_idx, blocks = e$blocks, scale = u)
  }
  list(z = z, n_class = as.integer(mz$n_class), nominal = identical(ir$decls[[mz$z_decl]]$dist, "dcat") && !isTRUE(mz$multi),
    vars = lapply(stats::setNames(vars, vars), one), weight = weight, given = intersect(vars, prog$meta$user_init_vars),
    value = gen_class_value(new_E, vars), by_index = length(axis) > 0L,
    all_dims = lapply(stats::setNames(fx, fx), \(v) as.integer(ir$vars[[v]]$dims %||% prog$entries[[v]]$n_tot)), all_value = gen_class_value(new_E, fx))
}
gen_class_value <- function(new_E, vars) {
  force(new_E)
  force(vars)
  function(par) lapply(new_E(par)$val[vars], as.numeric)
}

# 用固定的種子抽亂數，不動使用者的 .Random.seed
class_with_seed <- function(seed, expr) {
  old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv())
  on.exit(if (is.null(old)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", old, envir = globalenv()))
  set.seed(seed)
  force(expr)
}

# 每一類的完整資料對數密度 log p(z = k) + log p(u, y | z = k)，列是（抽出來的）單位與幾個 u，欄是類別
jaba_class_dens <- function(gm) {
  lj <- gm$lj
  if (is.null(gm$classes) || !is.list(lj) || length(lj) < 2L) return(NULL)
  n <- as.integer(gm$n_unit)
  at <- torch_tensor(unique(as.integer(round(seq(1, n, length.out = min(n, 400L))))), dtype = torch_long())
  dat <- lapply(gm$data, \(t) t$index_select(1L, at))
  d <- as.integer(gm$d %||% 0L)
  m <- at$numel()
  u <- if (d == 0L) torch::torch_zeros(c(m, 1L, 1L), dtype = dt64()) else {
    g <- vapply(seq_len(d), \(j) c(-1.1, -0.3, 0.4, 1.2)[(seq_len(4L) + j - 2L) %% 4L + 1L], numeric(4))
    tt(array(rep(g, each = m), c(m, 4L, d)))
  }
  function(p) torch::with_no_grad(vapply(lj, \(f) as.numeric(f(p, u, dat)), numeric(u$shape[1L] * u$shape[2L])))
}
# 兩欄的差在各列之間變動多少：0 表示資料對這兩類的後驗機率沒有影響
class_gap <- function(L, i, j) {
  x <- L[, i] - L[, j]
  if (all(is.finite(x))) diff(range(x)) else Inf
}

# 估計值上（幾乎）分不出來的類別。有順序的類別擠在一起時最佳化器停在很小的間隔上，不會完全相同，所以門檻放寬，後果由重新出發的結果決定。
# 參數隨便移動後差仍然是 0 的，是模式本來就寫成相同的類別（例如 Q 矩陣分不出的組型），不算。
# same：分不出來的類別；gap：其中最大的差；only：全部單位都落在這一類（其他類是空的）
jaba_class_state <- function(gm, par, tol = 0.1) {
  dens <- jaba_class_dens(gm)
  if (is.null(dens)) return(NULL)
  # 觀測到類別的單位，其他類的密度是 0
  full <- function(L) L[rowSums(!is.finite(L)) == 0L, , drop = FALSE]
  L <- full(dens(par))
  if (nrow(L) < 2L) return(NULL)
  n_k <- ncol(L)
  pairs <- if (n_k <= 40L) utils::combn(n_k, 2L, simplify = FALSE) else {
    # 類別很多時先投影到一條線上，只比相鄰的
    s <- drop(crossprod(class_with_seed(1L, stats::runif(nrow(L), -1, 1)), sweep(L, 2L, colMeans(L))))
    o <- order(s)
    lapply(which(diff(s[o]) < tol * nrow(L)), \(i) sort(o[c(i, i + 1L)]))
  }
  gap <- vapply(pairs, \(p) class_gap(L, p[1L], p[2L]), numeric(1))
  pairs <- pairs[gap < tol]
  gap <- gap[gap < tol]
  if (length(pairs)) {
    noise <- function(p) lapply(p, \(t) t + tt(array(stats::rnorm(t$numel(), 0, 0.5), t$shape)))
    moved <- class_with_seed(2L, lapply(list(par, gm$par[names(par)]), \(p) tryCatch(full(dens(noise(p))), error = \(e) NULL)))
    moved <- Filter(\(M) is.matrix(M) && nrow(M) > 1L, moved)
    if (length(moved)) {
      own <- vapply(pairs, \(p) any(vapply(moved, \(M) class_gap(M, p[1L], p[2L]) > 1e-6, logical(1))), logical(1))
      pairs <- pairs[own]
      gap <- gap[own]
    }
  }
  post <- exp(L - apply(L, 1L, max))
  used <- which(apply(post / rowSums(post), 2L, max) > 1e-6)
  list(same = sort(unique(unlist(pairs))), gap = if (length(gap)) max(gap) else 0, n_class = n_k, only = if (length(used) == 1L) used)
}

# 使用者給了起始值的參數裡，屬於類別的。用 [z] 索引的就是；其他寫法（ifelse(z == 1, m1, m2)）看移動它時各類的密度是不是變得不同：
# 各類共用的 SD 移動時，相同的兩類一起變
jaba_class_given <- function(gm, par, same) {
  ci <- gm$classes
  if (!length(ci$given) || isTRUE(ci$by_index) || length(same) < 2L) return(ci$given)
  dens <- jaba_class_dens(gm)
  L <- dens(par)[, same, drop = FALSE]
  Filter(function(v) {
    p <- par
    p[[v]] <- class_with_seed(3L, p[[v]] + tt(array(stats::rnorm(p[[v]]$numel(), 0, 0.5), p[[v]]$shape)))
    D <- dens(p)[, same, drop = FALSE] - L
    D <- D[rowSums(!is.finite(D)) == 0L, , drop = FALSE]
    if (nrow(D) < 2L) return(TRUE)
    apart <- max(vapply(seq_along(same)[-1L], \(j) class_gap(D, 1L, j), numeric(1)))
    apart > 0.1 * max(apply(D, 2L, \(x) diff(range(x))), 1e-8)
  }, ci$given)
}

# 估計值上的訊息矩陣是不是正定。有順序的類別擠在一起時，間隔的對數移動不了參數的值，那個座標不算；界限上的參數也不算。
# 共變量的單位很大時（records$raw_units），它的斜率和類別的平均數幾乎共線，也不算。算不出來時是 NA
jaba_class_max <- function(fit, gm) {
  ci <- gm$classes
  th <- setdiff(names(fit$par), fit$spec$psi %||% character())
  x <- lumos_pack(fit$par[th])
  k <- length(x)
  free <- !(fit$records$fixed_mask %||% rep(FALSE, k))
  i_free <- which(free)
  H <- fit$hessian
  if (!is.matrix(H) || nrow(H) != length(i_free)) {
    if (length(fit$spec$psi) || k > 200L || is.null(fit$engine)) return(NA)
    g <- function(y) fit$engine$eval(lumos_unpack(y, fit$par))$g
    H <- tryCatch(vapply(i_free, \(i) (g(replace(x, i, x[i] + 1e-4)) - g(replace(x, i, x[i] - 1e-4)))[i_free] / 2e-4, numeric(length(i_free))), error = \(e) NULL)
    if (is.null(H)) return(NA)
    H <- matrix(H, length(i_free))
  }
  if (!all(is.finite(H))) return(NA)
  skip <- rep(FALSE, k)
  if (length(gm$lower) == k) skip <- x <= gm$lower + 1e-7 * pmax(1, abs(x)) | x >= gm$upper - 1e-7 * pmax(1, abs(x))
  val <- function(p) ci$value(if (is.function(gm$bounded)) gm$bounded(p) else p)
  v0 <- val(fit$par)
  at <- 0L
  for (v in th) {
    i <- at + seq_len(fit$par[[v]]$numel())
    at <- at + length(i)
    if (is.null(ci$vars[[v]]) || !identical(ci$vars[[v]]$kind, "ordered")) next
    for (j in i) {
      y <- lumos_unpack(replace(x, j, x[j] + 1), fit$par[th])
      if (max(abs(val(utils::modifyList(fit$par, y[v]))[[v]] - v0[[v]])) < 0.05 * max(ci$vars[[v]]$scale)) skip[j] <- TRUE
    }
  }
  if (!is.null(rownames(H))) skip[i_free] <- skip[i_free] | rownames(H) %in% fit$records$raw_units
  H <- (0.5 * (H + t(H)))[!skip[i_free], !skip[i_free], drop = FALSE]
  if (!nrow(H)) return(TRUE)
  s <- diag(H)
  all(s > 0) && min(eigen(H / sqrt(outer(s, s)), symmetric = TRUE, only.values = TRUE)$values) > 1e-5
}

# 新的起點：類別的參數從估計值加上位移（有空的類別時各類都從 from 那一類的值出發），類別機率回到原來的起始值，其他參數從估計值出發。
# part：只移動這幾類（其餘的類別已經分開）
jaba_class_start <- function(gm, par, from, part = NULL) {
  ci <- gm$classes
  val <- ci$value(if (is.function(gm$bounded)) gm$bounded(par) else par)
  out <- par
  for (v in ci$weight) out[[v]] <- gm$par[[v]]
  for (v in names(ci$vars)) {
    e <- ci$vars[[v]]
    x <- array(val[[v]], e$dims)
    if (!is.null(e$axis) && !is.null(from)) {
      k <- slice.index(x, e$axis)
      if (e$dims[e$axis] == ci$n_class) for (g in setdiff(unique(as.integer(k)), from)) x[k == g] <- x[k == from]
    }
    held <- if (!is.null(part) && !is.null(e$axis) && e$dims[e$axis] == ci$n_class) setdiff(seq_len(ci$n_class), part)
    move <- function(h) {
      z <- stats::rnorm(length(x))
      if (length(held)) z[slice.index(x, e$axis) %in% held] <- 0
      y <- switch(e$kind, log = x * exp(0.5 * h * z), logit = stats::plogis(stats::qlogis(x) + 0.75 * h * z), x + 0.75 * h * e$scale * z)
      if (e$kind == "simplex") for (b in e$blocks) y[b] <- exp(log(x[b]) + 0.75 * h * z[b]) / sum(exp(log(x[b]) + 0.75 * h * z[b]))
      # 有順序的：加上位移後排序；全部是正數而位移會過 0 時改用乘的
      if (e$kind == "ordered") for (b in e$blocks) y[b] <- sort(if (all(x[b] > 0) && any(y[b] <= 0)) x[b] * exp(0.5 * h * z[b]) else y[b])
      # 共變異矩陣：每一類乘上一個正數
      if (e$kind == "pd") y <- if (is.null(e$axis)) x else x * exp(0.5 * h * (if (length(held)) replace(z[seq_len(e$dims[e$axis])], held, 0) else z)[slice.index(x, e$axis)])
      p <- gm$transform$to_unconstrained(stats::setNames(list(if (is.null(e$free)) y else y[e$free]), v))[[v]]
      if (length(p) == gm$par[[v]]$numel() && all(is.finite(p))) p
    }
    p <- NULL
    for (h in c(1, 0.5, 0.25, 0.1)) if (is.null(p)) p <- tryCatch(move(h), error = \(err) NULL)
    if (!is.null(p)) out[[v]] <- tt(p)$reshape(gm$par[[v]]$shape)
  }
  # 起點在界限內
  th <- setdiff(names(out), gm$psi)
  if (length(gm$lower) == length(lumos_pack(out[th]))) {
    at <- 0L
    for (v in th) {
      i <- at + seq_len(out[[v]]$numel())
      at <- at + length(i)
      out[[v]] <- tt(pmin(pmax(as.numeric(out[[v]]$reshape(-1L)), gm$lower[i]), gm$upper[i]))$reshape(out[[v]]$shape)
    }
  }
  out
}

# 擬合，檢查，需要時重新出發。respec(gm)：同樣的設定、另一組起始值的 lumos_setup()。回傳 list(fit, gm)
jaba_class_fit <- function(fit_args, gm, respec, seed = 1L, n_start = 10L, caller = "jaba_fit") {
  ci <- if (is.list(gm)) gm$classes
  if (is.null(ci) || isTRUE(fit_args$maxit == 0)) return(list(fit = jaba_run_fit(fit_args, gm), gm = gm))
  # 第一次擬合的警告（訊息矩陣不正定）留著，結果被換掉時不發出
  held <- list()
  on.exit(for (w in held) warning(w))
  fit <- withCallingHandlers(jaba_run_fit(fit_args, gm), warning = function(w) {
    held[[length(held) + 1L]] <<- w
    invokeRestart("muffleWarning")
  })
  keep <- list(fit = fit, gm = gm)
  state <- function(f, g) tryCatch(jaba_class_state(g, f$par), error = \(e) NULL)
  st <- state(fit, gm)
  if (is.null(st) || !length(st$same) && is.null(st$only)) return(keep)
  z <- sprintf("`%s`", ci$z)
  list_of <- function(k) paste(k, collapse = ", ")
  alike <- if (st$gap > 0.01) "almost the same" else "the same"
  empty <- !length(st$same)
  given <- if (empty) ci$given else tryCatch(jaba_class_given(gm, fit$par, st$same), error = \(e) ci$given)
  # 空的類別可以是正確的答案（混合比例的估計值是 0）：只試別的起點，不改收斂
  if (empty && !(length(ci$vars) && !length(given) && ci$nominal && ci$by_index)) return(keep)
  runs <- list()
  if (length(ci$vars)) {
    from <- if (empty) st$only
    part <- if (!empty && length(st$same) < st$n_class) st$same
    a <- utils::modifyList(fit_args, list(se = FALSE, units = FALSE))
    a$callbacks <- NULL
    runs <- class_with_seed(as.integer(seed), lapply(seq_len(n_start), \(i) tryCatch({
      g <- gm
      # 只有幾類相同時，一半的起點只移動那幾類
      g$par <- jaba_class_start(gm, fit$par, from, if (i %% 2L == 0L) part)
      a$spec <- respec(g)
      f <- suppressWarnings(suppressMessages(do.call(lumos_fit, a)))
      list(value = as.numeric(f$value), start = g$par, par = f$par, ok = f$convergence == 0L)
    }, error = \(e) NULL)))
    runs <- Filter(\(r) !is.null(r) && is.finite(r$value), runs)
  }
  tried <- vapply(runs, `[[`, numeric(1), "value")
  first <- as.numeric(fit$value)
  rec <- list(seed = as.integer(seed), objective = tried, first = first, replaced = FALSE)
  if (length(tried) && min(tried) < first - if (length(given)) 0.01 else 1e-3) {
    # 同樣好的裡面先選收斂的
    best <- which(tried < min(tried) + 1e-3)
    ok <- vapply(runs[best], \(r) isTRUE(r$ok), logical(1))
    b <- runs[[if (any(ok)) best[ok][1L] else best[1L]]]
    if (length(given)) {
      # 類別的起始值是使用者給的：結果不換，說明它不是最大值，並給出更好的起始值
      rec$inits <- Map(\(x, d) if (length(d) > 1L) array(x, d) else x, ci$all_value(if (is.function(gm$bounded)) gm$bounded(b$par) else b$par), ci$all_dims)
      keep$fit$convergence <- 1L
      keep$fit$records$class_starts <- rec
      keep$fit$records$same_classes <- st$same
      warning(sprintf(paste0("%s: classes %s of %s have %s estimates, and this is not the maximum: with these `inits` the objective is %.2f, and the best of ",
        "%d random starts (seed = %d) reached %.2f. The result from your `inits` is kept and convergence is set to 1. Use the better values, ",
        "`inits = fit$records$class_starts$inits` with `fit` the result of this call, or leave %s out of `inits`"), caller, list_of(st$same), z, alike, first, n_start,
        as.integer(seed), min(tried), paste(sprintf("`%s`", given), collapse = ", ")), call. = FALSE)
      return(keep)
    }
    # 從最好的那個起點再算一次，這次有標準誤與檢查
    gm$par <- b$start
    fit_args$spec <- respec(gm)
    held <- list()
    fit <- jaba_run_fit(fit_args, gm)
    hits <- sum(tried < min(tried) + 0.01)
    message(sprintf(paste0("%s: the default starting values led to a fit %s. The fit was started again from %d random points (seed = %d) and the best ",
      "result is kept: the objective is %.2f, before it was %.2f; %d of the %d starts reached it. %s The numbers of the classes have no order: ",
      "`|> ordered()` on a parameter of the classes, or `inits`, sets it"), caller,
      if (empty) sprintf("that uses only one class of %s", z) else sprintf("in which classes %s of %s are %s", list_of(st$same), z, alike), n_start, as.integer(seed),
      fit$value, first, hits, length(tried), if (hits < 2L) "Only one start reached it, so a better one may exist: try another `seed`, or give `inits`." else
        "A better one far from these starts is possible: compare another `seed` or `inits`."))
    rec$replaced <- TRUE
    fit$records$class_starts <- rec
    st <- state(fit, gm)
    keep <- list(fit = fit, gm = gm)
  } else {
    keep$fit$records$class_starts <- rec
  }
  # 沒有更好的起點，而類別（在印出來的位數上）相同：是最大值就只說明，有平的方向才算沒有收斂
  if (!length(st$same) || st$gap > 0.01) return(keep)
  keep$fit$records$same_classes <- st$same
  top <- tryCatch(jaba_class_max(keep$fit, gm), error = \(e) NA)
  what <- sprintf("%s: classes %s of %s have the same estimates", caller, list_of(st$same), z)
  if (isFALSE(top)) {
    keep$fit$convergence <- 1L
    warning(sprintf(paste0("%s, and the information matrix is not positive definite there: the data do not tell these classes apart, and convergence is set ",
      "to 1. %d random starts found nothing better. Use fewer classes"), what, length(tried)), call. = FALSE)
  } else if (length(tried)) {
    message(sprintf("%s. %d random starts found nothing better, so this is the best fit found: the data and the priors do not ask for %d different classes. Fewer classes describe the data as well",
      what, length(tried), st$n_class))
  }
  keep
}
