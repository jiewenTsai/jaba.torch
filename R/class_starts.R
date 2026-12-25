# 加總掉的類別（enumerate()）：每一類的起始值相同時，梯度對每一類都一樣，最佳化會停在「各類相同」的鞍點，兩類印出一樣的值，
# 而最佳化器回報收斂。這裡在擬合後檢查：類別之間分不出來時，從那個點加上各類不同的隨機位移重新出發，取目標最好的一次；
# 仍然分不出來就把 convergence 設成 1 並說明怎麼做。起始值已經讓各類不同的模式完全不受影響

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
      free = e$free_elem_idx, blocks = e$blocks, scale = u)
  }
  list(z = z, n_class = as.integer(mz$n_class), nominal = identical(ir$decls[[mz$z_decl]]$dist, "dcat") && !isTRUE(mz$multi),
    vars = lapply(stats::setNames(vars, vars), one), weight = weight, given = intersect(vars, prog$meta$user_init_vars),
    value = gen_class_value(new_E, vars))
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

# 估計值上分不出來的類別。每一類的完整資料對數密度 log p(z = k) + log p(u, y | z = k) 相減：差對每個單位、每個 u 都相同時，
# 資料對這兩類的後驗機率沒有影響。參數隨便移動後差仍然相同的，是模式本來就寫成相同的類別（例如 Q 矩陣分不出的組型），不算。
# same：分不出來的類別；only：全部單位都落在這一類（其他類是空的）
jaba_class_state <- function(gm, par, tol = 1e-4) {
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
  dens <- function(p) torch::with_no_grad(vapply(lj, \(f) as.numeric(f(p, u, dat)), numeric(u$shape[1L] * u$shape[2L])))
  flat <- function(L, i, j) {
    x <- L[, i] - L[, j]
    all(is.finite(x)) && diff(range(x)) < tol
  }
  L <- dens(par)
  # 觀測到類別的單位，其他類的密度是 0
  L <- L[rowSums(!is.finite(L)) == 0L, , drop = FALSE]
  if (nrow(L) < 2L) return(NULL)
  w <- class_with_seed(1L, stats::runif(nrow(L), -1, 1))
  s <- drop(crossprod(w - mean(w), L))
  o <- order(s)
  k <- which(diff(s[o]) < tol * nrow(L))
  pairs <- Filter(\(p) flat(L, p[1L], p[2L]), lapply(k, \(i) sort(o[c(i, i + 1L)])))
  if (length(pairs)) {
    p2 <- class_with_seed(2L, lapply(par, \(t) t + tt(array(stats::rnorm(t$numel(), 0, 0.5), t$shape))))
    L2 <- tryCatch(dens(p2), error = \(e) NULL)
    if (is.matrix(L2)) {
      L2 <- L2[rowSums(!is.finite(L2)) == 0L, , drop = FALSE]
      if (nrow(L2) > 1L) pairs <- Filter(\(p) !flat(L2, p[1L], p[2L]), pairs)
    }
  }
  post <- exp(L - apply(L, 1L, max))
  used <- which(apply(post / rowSums(post), 2L, max) > 1e-6)
  list(same = sort(unique(unlist(pairs))), only = if (length(used) == 1L) used)
}

# 新的起點：類別的參數從估計值加上位移（有空的類別時各類都從 from 那一類的值出發），類別機率回到原來的起始值，其他參數從估計值出發
jaba_class_start <- function(gm, par, from) {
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
    move <- function(h) {
      z <- stats::rnorm(length(x))
      y <- switch(e$kind, log = x * exp(0.5 * h * z), logit = stats::plogis(stats::qlogis(x) + 0.75 * h * z), x + 0.75 * h * e$scale * z)
      if (e$kind == "simplex") for (b in e$blocks) y[b] <- exp(log(x[b]) + 0.75 * h * z[b]) / sum(exp(log(x[b]) + 0.75 * h * z[b]))
      # 有順序的：加上位移後排序；全部是正數而位移會過 0 時改用乘的
      if (e$kind == "ordered") for (b in e$blocks) y[b] <- sort(if (all(x[b] > 0) && any(y[b] <= 0)) x[b] * exp(0.5 * h * z[b]) else y[b])
      # 共變異矩陣：每一類乘上一個正數
      if (e$kind == "pd") y <- if (is.null(e$axis)) x else x * exp(0.5 * h * z[slice.index(x, e$axis)])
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
  st <- tryCatch(jaba_class_state(gm, fit$par), error = \(e) NULL)
  if (is.null(st) || !length(st$same) && is.null(st$only)) return(keep)
  z <- sprintf("`%s`", ci$z)
  free <- length(ci$vars) > 0L && !length(ci$given)
  empty <- !length(st$same)
  # 空的類別可以是正確的答案（混合比例的估計值是 0）：只試別的起點，不改收斂
  if (empty && !(free && ci$nominal && any(vapply(ci$vars, \(e) !is.null(e$axis), logical(1))))) return(keep)
  tried <- numeric()
  if (free) {
    from <- if (empty) st$only
    a <- utils::modifyList(fit_args, list(se = FALSE, units = FALSE))
    a$callbacks <- NULL
    runs <- class_with_seed(as.integer(seed), lapply(seq_len(n_start), \(i) tryCatch({
      g <- gm
      g$par <- jaba_class_start(gm, fit$par, from)
      a$spec <- respec(g)
      f <- suppressWarnings(suppressMessages(do.call(lumos_fit, a)))
      list(value = as.numeric(f$value), start = g$par, ok = f$convergence == 0L)
    }, error = \(e) NULL)))
    runs <- Filter(\(r) !is.null(r) && is.finite(r$value), runs)
    tried <- vapply(runs, `[[`, numeric(1), "value")
    if (length(tried) && min(tried) < fit$value - 1e-3) {
      # 從最好的那個起點再算一次，這次有標準誤與檢查。同樣好的裡面先選收斂的
      best <- which(tried < min(tried) + 1e-3)
      ok <- vapply(runs[best], \(r) isTRUE(r$ok), logical(1))
      gm$par <- runs[[if (any(ok)) best[ok][1L] else best[1L]]]$start
      fit_args$spec <- respec(gm)
      held <- list()
      new <- jaba_run_fit(fit_args, gm)
      hits <- sum(tried < min(tried) + 0.01)
      message(sprintf(paste0("%s: the default starting values %s of %s. The fit was started again from %d random points (seed = %d) and the best ",
        "result is kept: the objective is %.2f, before it was %.2f; %d of the %d starts reached it.%s The numbers of the classes have no order: ",
        "`|> ordered()` on a parameter of the classes, or `inits`, sets it"), caller,
        if (empty) "led to a fit that uses only one class" else "are the same for every class", z, n_start, as.integer(seed), new$value, fit$value,
        hits, length(tried), if (hits < 2L) " Only one start reached it, so a better one may exist: try another `seed`, or give `inits`." else ""))
      fit <- new
      fit$records$class_starts <- list(seed = as.integer(seed), objective = tried, first = as.numeric(keep$fit$value))
      st <- tryCatch(jaba_class_state(gm, fit$par), error = \(e) NULL)
      keep <- list(fit = fit, gm = gm)
    }
  }
  if (!length(st$same)) return(keep)
  ex <- names(ci$vars)[1L]
  warning(sprintf(paste0("%s: classes %s of %s have the same estimates, so the fit does not tell them apart, and convergence is set to 1. %s"),
    caller, paste(st$same, collapse = ", "), z,
    if (length(ci$given)) {
      sprintf("The starting values in `inits` do not separate them: from equal values the optimizer moves every class in the same way. Give %s different values for every class, or leave %s out of `inits`",
        paste(sprintf("`%s`", ci$given), collapse = ", "), if (length(ci$given) > 1L) "them" else "it")
    } else {
      sprintf("%d random starts found nothing better. Use fewer classes, or give starting values that differ between the classes, for example inits = list(%s = ...)", length(tried), ex)
    }), call. = FALSE)
  keep$fit$convergence <- 1L
  keep$fit$records$same_classes <- st$same
  keep
}
