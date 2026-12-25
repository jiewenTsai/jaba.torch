# 一個式子在每一列的值，一次算完。模式的意思是一列一列算：min(x[i], 1) 是這一列的數和 1 比，不是和整欄比。
# 把迴圈索引換成整串的列號直接 eval() 時，max()、sum()、%*%、使用者的函數會把全部的列併起來，ifelse() 會只看第一列。
# 所以這裡由式子決定：只有知道逐元素的寫法才一次算完，其他的回傳 NULL，由呼叫的人一列一列算。
#   e     式子
#   grid  迴圈索引，每個是長度 n 的整數向量
#   env   變數與函數。一列一列算時用的也是它
# 回傳：長度 n 的向量（每列一個數），或 n x C 的矩陣（每列一串數）
row_values <- function(e, grid, n, env) {
  quit <- function() stop(structure(class = c("row_unknown", "error", "condition"), list(message = "row by row", call = NULL)))
  # 中間值：長度 1（每列相同）、長度 n、或 n x C 的矩陣
  as_row <- function(v) {
    if (!(is.numeric(v) || is.logical(v)) || !length(v)) quit()
    if (length(v) == 1L) return(as.vector(v))
    # 每列相同的一串數
    if (length(dim(v)) > 1L || is.object(v) || n * length(v) > 5e6) quit()
    matrix(rep(as.vector(v), each = n), n)
  }
  reads_row <- function(x) any(all.vars(x) %in% names(grid))
  is_none <- function(x) is.name(x) && !nzchar(as.character(x))
  walk <- function(x) {
    if (!reads_row(x)) return(as_row(eval(x, env)))
    if (is.name(x)) return(grid[[as.character(x)]])
    if (!is.name(x[[1L]])) quit()
    fn <- as.character(x[[1L]])
    a <- as.list(x)[-1L]
    if (fn == "(") return(walk(a[[1L]]))
    if (fn == "[") return(take(a))
    if (any(vapply(a, is_none, logical(1)))) quit()
    if (fn == "ifelse") return(choose_row(as.list(match.call(ifelse, x))[-1L]))
    if (fn %in% row_reducers) return(reduce_row(fn, a))
    if (!fn %in% row_elementwise || !row_plain_fun(fn, env)) quit()
    each(get(fn, envir = env, mode = "function"), lapply(a, walk))
  }
  # 逐元素的函數。有矩陣時長度 n 的向量每一行都用一次
  each <- function(f, a) {
    wide <- vapply(a, is.matrix, logical(1))
    len <- if (any(wide)) unique(lengths(a[wide])) else max(lengths(a))
    if (length(len) != 1L) quit()
    v <- do.call(f, lapply(a, \(v) if (length(v) == 1L) v else rep_len(as.vector(v), len)))
    if (length(v) != len) quit()
    if (any(wide)) matrix(as.vector(v), n) else as.vector(v)
  }
  # 變數的元素。索引要是範圍內的正整數；最多一個維度取一段
  take <- function(a) {
    if (!is.name(a[[1L]]) || !is.null(names(a))) quit()
    v <- get0(as.character(a[[1L]]), envir = env)
    if (!is.atomic(v) || is.object(v)) quit()
    ix <- a[-1L]
    dims <- if (length(ix) == 1L) length(v) else dim(v)
    if (length(ix) != length(dims)) quit()
    base <- 1
    off <- 0
    stride <- c(1, cumprod(dims))
    for (k in seq_along(ix)) {
      s <- if (is_none(ix[[k]])) seq_len(dims[k]) else if (reads_row(ix[[k]])) walk(ix[[k]]) else eval(ix[[k]], env)
      if (!is.numeric(s) || is.matrix(s) || !length(s) || anyNA(s) || any(s < 1) || any(s >= dims[k] + 1)) quit()
      s <- (trunc(s) - 1) * stride[k]
      if (reads_row(ix[[k]]) || length(s) == 1L) base <- base + s else if (length(off) > 1L) quit() else off <- s
    }
    if (length(off) == 1L) return(as.vector(v[base]))
    matrix(v[as.vector(outer(rep_len(base, n), off, `+`))], n)
  }
  choose_row <- function(a) {
    if (length(a) != 3L) quit()
    test <- walk(a$test)
    if (is.matrix(test) || anyNA(test)) quit()
    if (length(test) == 1L) {
      v <- walk(if (test) a$yes else a$no)
      return(if (is.matrix(v)) quit() else v)
    }
    b <- lapply(a[c("yes", "no")], walk)
    if (any(vapply(b, is.matrix, logical(1)))) quit()
    ifelse(test, rep_len(b$yes, n), rep_len(b$no, n))
  }
  # 每列把一串數併成一個
  reduce_row <- function(fn, a) {
    if (!is.null(names(a)) || !row_plain_fun(fn, env)) quit()
    v <- lapply(a, walk)
    wide <- vapply(v, is.matrix, logical(1))
    if (fn %in% c("max", "min")) {
      p <- if (fn == "max") pmax else pmin
      v[wide] <- lapply(v[wide], \(m) do.call(p, lapply(seq_len(ncol(m)), \(j) m[, j])))
      return(each(p, v))
    }
    if (fn %in% c("inprod", "%*%")) {
      if (length(v) != 2L || wide[1L] != wide[2L]) quit()
      p <- each(`*`, v)
      return(if (is.matrix(p)) rowSums(p) else p)
    }
    if (length(v) != 1L) quit()
    v <- v[[1L]]
    if (!is.matrix(v)) return(v)
    switch(fn, sum = rowSums(v), mean = rowMeans(v), prod = Reduce(`*`, lapply(seq_len(ncol(v)), \(j) v[, j])))
  }
  out <- tryCatch(suppressWarnings(walk(e)), error = \(err) NULL)
  if (is.null(out)) return(NULL)
  if (is.matrix(out)) out + 0 else rep_len(as.numeric(out), n)
}

row_reducers <- c("max", "min", "sum", "prod", "mean", "inprod", "%*%")
row_elementwise <- c("+", "-", "*", "/", "^", "%%", "%/%", "==", "!=", "<", "<=", ">", ">=", "&", "|", "!", "xor", "exp", "expm1", "log", "log1p",
  "log2", "log10", "sqrt", "abs", "sign", "floor", "ceiling", "round", "trunc", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh",
  "tanh", "asinh", "acosh", "atanh", "gamma", "lgamma", "digamma", "trigamma", "beta", "lbeta", "choose", "lchoose", "factorial", "lfactorial",
  "pmin", "pmax", "is.na", "as.numeric", "as.double", "as.integer", "ilogit", "expit", "logit", "iprobit", "phi", "probit", "icloglog", "cloglog",
  "pow", "equals", "step", "logfact", "loggam")
# 名稱是上面的，內容也要是 R 或 jaba.ir 自己的，不是使用者登記的同名函數。
# jaba.rtmb 載入時 jaba.ir::ir_fun_env() 給的是 jaba.rtmb 的版本（max()、pmin()、ilogit()……），意思和數字相同
row_plain_fun <- function(fn, env) {
  if (!is.null(getOption("jaba.ir.custom_funs", list())[[fn]])) return(FALSE)
  f <- get0(fn, envir = env, mode = "function")
  is.primitive(f) || (is.function(f) && environmentName(topenv(environment(f))) %in% c("base", "stats", "jaba.ir", "jaba.rtmb"))
}
