# 使用者自己的函數，與「有沒有跳躍」的檢查。
# 自己的函數盡量換成它的式子：ifelse()、pmin() 這些在張量上不能直接用 R 的版本，換成式子以後由編譯器處理，
# 折角與跳躍的檢查也看得到。換不了的（if、迴圈、if 以外的控制流程）照舊直接套在張量上

# 模式語言自己也會寫出來的名稱（bernoulli(logit = ) 變成 ilogit()、poisson(log = ) 變成 exp()）留給引擎；
# 其他和 lumos 的連結函數同名的（tanh、cloglog、gamma ……）用使用者的
gen_language_funs <- function() {
  written <- c("exp", "log", "sqrt", "ilogit", "expit", "logit", "phi", "iprobit", "probit", "icloglog", "log_mix", "log_mix_k")
  c("(", "[", "+", "-", "*", "/", "^", "pow", "==", "!=", "<", ">", "<=", ">=", "&", "|", "!", "equals", "ifelse", "pmin", "pmax", "max", "min",
    "sum", "prod", "mean", "inprod", "inverse", intersect(names(lumos::lumos_links()), written))
}
gen_user_fun <- function(fn) {
  if (fn %in% gen_language_funs()) return(NULL)
  f <- getOption("jaba.ir.custom_funs", list())[[fn]] %||% get0(fn, envir = globalenv(), mode = "function", inherits = FALSE)
  if (is.function(f)) f
}
# 登記了和語言本身同名的函數：引擎分不出式子裡的是哪一個
gen_check_names <- function(used) {
  reg <- getOption("jaba.ir.custom_funs", list())
  # logit()、phi() 這幾個使用者不能寫在模式裡
  no <- setdiff(gen_language_funs(), c("ilogit", "expit", "logit", "phi", "iprobit", "probit"))
  hit <- Filter(\(n) is.function(reg[[n]]) && !identical(reg[[n]], get0(n, envir = baseenv(), mode = "function")), intersect(intersect(names(reg), no), used))
  if (length(hit)) {
    gen_stop(sprintf(paste0("your function `%s()` has the name of a function of the model language, which this engine uses itself. ",
      "Register it under another name, for example options(jaba.ir.custom_funs = list(my_%s = ...))"), hit[1L], hit[1L]))
  }
}

gen_fun_refusal <- function(fn, ...) {
  gen_stop(sprintf(paste0("your function `%s()` does not work in this engine. It gets a torch tensor in place of numbers. Write it as one expression with ",
    "the functions of the model language (exp(), plogis(), pmax(), ifelse(), ...), without if () and loops, or use jaba::cond_ecm()"), fn), ...)
}

# 直接套在張量上的函數，每個元素要和在 R 裡一個數一個數算的相同。f 裡的 min(x, 0)、sum(x) 在張量上是全部的列一起算，
# 在模式的意思（和 jaba_simulate()）裡是一列一個數。const：引數是一個固定的數時的值，其他是 NULL
gen_check_tensor_fun <- function(fn, f, own_fn, const, names) {
  for (v in list(c(-2.3, -0.4, 0.3, 1.7, 4.1), c(0.1, 0.5, 0.9, 1.6, 3.2))) {
    n <- length(v)
    a <- lapply(seq_along(const), \(i) if (length(const[[i]]) == 1L) const[[i]] else v[(seq_len(n) + 2L * i) %% n + 1L])
    names(a) <- names
    r <- tryCatch(suppressWarnings(vapply(seq_len(n), \(k) as.numeric(do.call(f, lapply(a, \(z) z[min(k, length(z))]))), 0)), error = \(e) NULL)
    t <- tryCatch(suppressWarnings(as.numeric(do.call(own_fn, lapply(a, tt)))), error = \(e) NULL)
    if (is.null(r) || is.null(t)) next
    off <- if (length(t) %in% c(1L, n)) abs(t - r) > 1e-6 * (1 + abs(r)) else TRUE
    if (any(off, na.rm = TRUE)) {
      gen_stop(sprintf(paste0("your function `%s()` gives other numbers for all rows at once than for one row at a time. A function such as sum(), ",
        "min() or mean() inside it puts the rows together. Write it as one expression with pmin(), pmax() or ifelse()"), fn))
    }
  }
  invisible()
}

# 編譯器認得、使用者沒有自己寫的函數
gen_known_funs <- function() {
  links <- names(lumos::lumos_links())
  c(gen_language_funs(), links[vapply(links, \(n) is.null(gen_user_fun(n)), logical(1))])
}

# 呼叫 e = f(...) → f 內容的式子，換不了時是 NULL。內容可以是一個式子，或幾個指定加上最後的式子
gen_fun_expr <- function(f, e, known, depth = 0L) {
  tryCatch(gen_fun_body(f, e, known, depth), error = \(err) NULL)
}
gen_fun_body <- function(f, e, known, depth) {
  no <- function() stop("this function cannot be written out")
  if (is.primitive(f) || depth > 20L) no()
  put <- function(x, defs) do.call(substitute, list(x, defs))
  m <- as.list(match.call(f, e))[-1L]
  fm <- formals(f)
  if ("..." %in% names(fm) || !all(names(m) %in% names(fm))) no()
  defs <- m
  own <- environment(f)
  # f 裡呼叫的函數照 f 自己的環境找：tanh() 在 f 裡是 R 的，就不能換成使用者登記的 tanh()
  inner <- function(s) {
    if (!is.call(s)) return(s)
    for (k in seq_along(s)[-1L]) {
      x <- s[[k]]
      if (!missing(x) && is.call(x)) s[[k]] <- inner(x)
    }
    if (!is.name(s[[1L]])) return(s)
    fn <- as.character(s[[1L]])
    if (!grepl("[[:alnum:]]", fn)) return(s)
    g <- get0(fn, envir = own, mode = "function")
    user <- gen_user_fun(fn)
    if (is.null(g)) g <- user
    if (is.null(g) || is.primitive(g) || environmentName(topenv(environment(g))) %in% c("base", "stats")) {
      if (!is.null(user) && !identical(user, g)) no()
      return(s)
    }
    val <- gen_fun_expr(g, s, known, depth + 1L)
    if (is.null(val) && !identical(g, user)) no()
    val %||% s
  }
  for (nm in setdiff(names(fm), names(m))) if (!identical(fm[[nm]], quote(expr = ))) defs[nm] <- list(put(inner(fm[[nm]]), defs))
  st <- body(f)
  st <- if (is.call(st) && identical(st[[1L]], as.name("{"))) as.list(st)[-1L] else list(st)
  if (!length(st)) no()
  is_set <- function(s) is.call(s) && as.character(s[[1L]])[1L] %in% c("<-", "=") && is.name(s[[2L]])
  # f 裡沒有定義的名稱：只收一個數
  fill <- function(s) {
    s <- inner(s)
    for (v in setdiff(all.vars(s), names(defs))) {
      x <- get0(v, envir = own)
      if (!(is.numeric(x) || is.logical(x)) || length(x) != 1L || is.na(x)) no()
      defs[[v]] <<- as.numeric(x)
    }
    put(s, defs)
  }
  for (k in seq_along(st)) {
    s <- st[[k]]
    last <- k == length(st)
    if (last && is.call(s) && identical(s[[1L]], as.name("return")) && length(s) == 2L) s <- s[[2L]]
    if (!last && !is_set(s)) no()
    val <- fill(if (is_set(s)) s[[3L]] else s)
    if (last) break
    defs[[as.character(s[[2L]])]] <- val
  }
  # plogis()、pnorm(x, m, s) 之類換成模式語言的函數
  val <- getFromNamespace("dsl_rename_funs", "jaba.ir")(val, strict = FALSE)
  used <- setdiff(all.names(val), all.vars(val))
  if (!all(used %in% known | vapply(used, \(u) !is.null(gen_user_fun(u)), logical(1)))) no()
  # max(x)、sum(x) 在 f 裡是整個向量的，在這裡是一列的
  if (length(gen_find(val, \(x) as.character(x[[1L]])[1L] %in% c("max", "min", "sum", "prod", "mean") && length(x) == 2L))) no()
  val
}
gen_find <- function(e, test) {
  if (!is.call(e)) return(list())
  c(if (test(e)) list(e), unlist(lapply(as.list(e)[-1L], \(x) if (missing(x)) list() else gen_find(x, test)), recursive = FALSE))
}

# 式子裡自己的函數全部換掉
gen_inline_funs <- function(e, known = gen_known_funs()) {
  if (!is.call(e)) return(e)
  for (k in seq_along(e)[-1L]) {
    x <- e[[k]]
    if (!missing(x) && is.call(x)) e[[k]] <- gen_inline_funs(x, known)
  }
  if (!is.name(e[[1L]])) return(e)
  fn <- as.character(e[[1L]])
  if (fn %in% known || is.null(f <- gen_user_fun(fn))) return(e)
  gen_fun_expr(f, e, known) %||% e
}

# e 對連續的未知數（cont）有沒有跳躍。TRUE：找到跳躍，或看不出來。NA：在 R 裡算不出來（自己的函數裡有 if）。
# (theta > 0) * theta、sign(theta) * theta^2 這種在門檻兩邊接得起來的只是折角。做法：每個不含未知數的部分與每個
# 索引過的變數換成一個隨機的數，一次讓一個未知數走過很寬的格點，在每一格裡二分法找差最大的地方；連續的函數差會趨近 0。
# exp() 在很大的數會溢位：Inf 和 NaN 當成「算不出來」的一段，它的邊緣不算跳躍。
# 小的跳躍在斜的函數上，差最大的地方不一定是它：每個比較、step()、floor() 換值的地方也各找一次
gen_has_jump <- function(e, cont, fun_env) {
  if (length(gen_calls_on(e, c("==", "!=", "equals", "nimEquals"), cont))) return(TRUE)
  key <- character()
  type <- character()
  atom <- function(x, what) {
    txt <- deparse1(x)
    if (!txt %in% key) {
      key <<- c(key, txt)
      type <<- c(type, what)
    }
    as.name(paste0(".a", match(txt, key)))
  }
  swap <- function(x) {
    if (is.numeric(x) || is.logical(x) || is.character(x)) return(x)
    reads <- any(gen_free(x) %in% cont)
    if (is.name(x) || (is.call(x) && identical(x[[1L]], as.name("[")))) return(atom(x, if (reads) "unknown" else "number"))
    if (!is.call(x)) return(x)
    if (!reads && length(all.vars(x))) {
      cond <- is.name(x[[1L]]) && as.character(x[[1L]]) %in% c("==", "!=", "<", ">", "<=", ">=", "&", "|", "!", "is.na", "equals", "step")
      return(atom(x, if (cond) "condition" else "number"))
    }
    for (k in seq_along(x)[-1L]) if (!is.null(x[[k]])) x[[k]] <- swap(x[[k]])
    x
  }
  s <- swap(e)
  move <- which(type == "unknown")
  turns <- unique(gen_find(s, \(x) as.character(x[[1L]])[1L] %in% c("<", ">", "<=", ">=", "step", "sign", "floor", "ceiling", "round", "trunc")))
  if (!length(move)) return(TRUE)
  # 一列只有一個數：彙總函數就是那個數
  env <- list2env(list(max = \(...) pmax(...), min = \(...) pmin(...), sum = \(x) x, prod = \(x) x, mean = \(x) x, inprod = \(a, b) a * b,
    stukel = \(x, a1, a2) as.numeric(lumos::lumos_links()$stukel(tt(x), tt(a1), tt(a2))),
    # 條件只有一個數時 R 的 ifelse() 只回傳一個數
    ifelse = function(test, yes, no) {
      n <- max(length(test), length(yes), length(no))
      ifelse(rep_len(test, n), rep_len(yes, n), rep_len(no, n))
    }), parent = fun_env)
  g <- 10^seq(-3, 4, length.out = 300L)
  grid <- c(-rev(g), 0, g)
  old <- get0(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(if (is.null(old)) suppressWarnings(rm(".Random.seed", envir = globalenv())) else assign(".Random.seed", old, envir = globalenv()))
  set.seed(1L)
  seen <- FALSE
  for (draw in seq_len(24L)) {
    z <- stats::rnorm(length(key))
    if (draw %% 2L == 0L) z <- abs(z) + 0.1
    z[type == "condition"] <- stats::rbinom(sum(type == "condition"), 1L, 0.5)
    at <- stats::setNames(as.list(z), paste0(".a", seq_along(key)))
    for (m in if (length(move) > 8L) sample(move, 8L) else move) {
      f <- function(t, what = s) {
        at[[m]] <- t
        v <- rep_len(as.numeric(suppressWarnings(eval(what, at, env))), length(t))
        v[is.na(v)] <- Inf
        v
      }
      hit <- tryCatch({
        seen <- seen || any(is.finite(f(grid)))
        any(vapply(c(list(s), turns), \(e) gen_jump_at(f, e, grid + 1e-7 * z[m]), logical(1)))
      }, error = \(err) NA)
      if (is.na(hit) || hit) return(hit)
    }
  }
  !seen
}
# 在格點的每一格裡用二分法找 e 差最大的地方，看 f 在那裡有沒有跳躍
gen_jump_at <- function(f, e, grid) {
  gap <- function(a, b) {
    d <- abs(a - b)
    d[a == b] <- 0
    d
  }
  v <- f(grid, e)
  k <- which(v[-1L] != v[-length(v)])
  if (!length(k)) return(FALSE)
  lo <- grid[k]
  hi <- grid[k + 1L]
  elo <- v[k]
  ehi <- v[k + 1L]
  for (it in 1:44) {
    mid <- (lo + hi) / 2
    em <- f(mid, e)
    left <- gap(em, elo) >= gap(ehi, em)
    hi[left] <- mid[left]
    ehi[left] <- em[left]
    lo[!left] <- mid[!left]
    elo[!left] <- em[!left]
  }
  a <- f(lo)
  b <- f(hi)
  i <- which(is.finite(a) & is.finite(b) & gap(a, b) > 1e-5 * (1 + pmin(abs(a), abs(b))))
  if (!length(i)) return(FALSE)
  lo <- lo[i]
  hi <- hi[i]
  a <- a[i]
  b <- b[i]
  # 真的跳躍兩邊各自是平的，走遠一點差還在。(exp(x) - 1) / x 在 0 附近的捨入誤差不是這樣
  far <- 1e-5 * (1 + abs(lo))
  real <- gap(f(lo - far), f(hi + far)) > 0.3 * gap(a, b)
  for (r in 1.7^(0:11)) real <- real & gap(f(lo - r * (hi - lo)), a) + gap(f(hi + r * (hi - lo)), b) < 0.1 * gap(a, b)
  any(real)
}
