# 使用者自己的函數，與「有沒有跳躍」的檢查。
# 自己的函數盡量換成它的式子：ifelse()、pmin() 這些在張量上不能直接用 R 的版本，換成式子以後由編譯器處理，
# 折角與跳躍的檢查也看得到。換不了的（if、迴圈、if 以外的控制流程）照舊直接套在張量上

gen_user_fun <- function(fn) {
  f <- getOption("jaba.ir.custom_funs", list())[[fn]] %||% get0(fn, envir = globalenv(), mode = "function", inherits = FALSE)
  if (is.function(f)) f
}

gen_fun_refusal <- function(fn, ...) {
  gen_stop(sprintf(paste0("your function `%s()` does not work in this engine. It gets a torch tensor in place of numbers. Write it as one expression with ",
    "the functions of the model language (exp(), plogis(), pmax(), ifelse(), ...), without if () and loops, or use jaba::cond_ecm()"), fn), ...)
}

# 編譯器認得的函數（cmp() 與 lumos 的連結函數）
gen_known_funs <- function() {
  c("(", "[", "+", "-", "*", "/", "^", "pow", "==", "!=", "<", ">", "<=", ">=", "&", "|", "!", "equals", "ifelse", "pmin", "pmax", "max", "min",
    names(lumos::lumos_links()))
}

# 呼叫 e = f(...) → f 內容的式子，換不了時是 NULL。內容可以是一個式子，或幾個指定加上最後的式子
gen_fun_expr <- function(f, e, known) {
  if (is.primitive(f)) return(NULL)
  put <- function(x, defs) do.call(substitute, list(x, defs))
  m <- tryCatch(as.list(match.call(f, e))[-1L], error = \(err) NULL)
  fm <- formals(f)
  if (is.null(m) || "..." %in% names(fm) || !all(names(m) %in% names(fm))) return(NULL)
  defs <- m
  for (nm in setdiff(names(fm), names(m))) if (!identical(fm[[nm]], quote(expr = ))) defs[nm] <- list(put(fm[[nm]], defs))
  st <- body(f)
  st <- if (is.call(st) && identical(st[[1L]], as.name("{"))) as.list(st)[-1L] else list(st)
  if (!length(st)) return(NULL)
  own <- environment(f)
  is_set <- function(s) is.call(s) && as.character(s[[1L]])[1L] %in% c("<-", "=") && is.name(s[[2L]])
  # f 裡沒有定義的名稱：只收一個數
  fill <- function(s) {
    for (v in setdiff(all.vars(s), names(defs))) {
      x <- get0(v, envir = own)
      if (!(is.numeric(x) || is.logical(x)) || length(x) != 1L || is.na(x)) return(NULL)
      defs[[v]] <<- as.numeric(x)
    }
    put(s, defs)
  }
  for (k in seq_along(st)) {
    s <- st[[k]]
    last <- k == length(st)
    if (last && is.call(s) && identical(s[[1L]], as.name("return")) && length(s) == 2L) s <- s[[2L]]
    if (!last && !is_set(s)) return(NULL)
    val <- fill(if (is_set(s)) s[[3L]] else s)
    if (is.null(val)) return(NULL)
    if (last) break
    defs[[as.character(s[[2L]])]] <- val
  }
  # plogis()、pnorm(x, m, s) 之類換成模式語言的函數
  val <- tryCatch(getFromNamespace("dsl_rename_funs", "jaba.ir")(val, strict = FALSE), error = \(err) NULL)
  used <- setdiff(all.names(val), all.vars(val))
  if (is.null(val) || !all(used %in% known | vapply(used, \(u) !is.null(gen_user_fun(u)), logical(1)))) return(NULL)
  # max(x)、min(x) 在 f 裡是整個向量的，在這裡是一列的
  if (length(gen_find(val, \(x) as.character(x[[1L]])[1L] %in% c("max", "min") && length(x) == 2L))) return(NULL)
  val
}
gen_find <- function(e, test) {
  if (!is.call(e)) return(list())
  c(if (test(e)) list(e), unlist(lapply(as.list(e)[-1L], \(x) if (missing(x)) list() else gen_find(x, test)), recursive = FALSE))
}

# 式子裡自己的函數全部換掉
gen_inline_funs <- function(e, known = gen_known_funs(), depth = 0L) {
  if (!is.call(e) || depth > 20L) return(e)
  for (k in seq_along(e)[-1L]) {
    x <- e[[k]]
    if (!missing(x) && is.call(x)) e[[k]] <- gen_inline_funs(x, known, depth)
  }
  if (!is.name(e[[1L]])) return(e)
  fn <- as.character(e[[1L]])
  if (fn %in% known || is.null(f <- gen_user_fun(fn))) return(e)
  val <- gen_fun_expr(f, e, known)
  if (is.null(val)) e else gen_inline_funs(val, known, depth + 1L)
}

# e 對連續的未知數（cont）有沒有跳躍。TRUE：找到跳躍，或看不出來。NA：在 R 裡算不出來（自己的函數裡有 if）。
# (theta > 0) * theta、sign(theta) * theta^2 這種在門檻兩邊接得起來的只是折角。做法：每個不含未知數的部分與每個
# 索引過的變數換成一個隨機的數，一次讓一個未知數走過很寬的格點，在每一格裡二分法找差最大的地方；連續的函數差會趨近 0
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
  if (!length(move)) return(TRUE)
  if (length(move) > 8L) move <- move[1:8]
  # 一列只有一個數：彙總函數就是那個數
  env <- list2env(list(max = \(...) pmax(...), min = \(...) pmin(...), sum = \(x) x, prod = \(x) x, mean = \(x) x, inprod = \(a, b) a * b,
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
    for (m in move) {
      f <- function(t) {
        at[[m]] <- t
        rep_len(as.numeric(suppressWarnings(eval(s, at, env))), length(t))
      }
      hit <- tryCatch({
        lo <- grid[-length(grid)] + 1e-7 * z[m]
        hi <- grid[-1L] + 1e-7 * z[m]
        flo <- f(lo)
        fhi <- f(hi)
        seen <- seen || any(is.finite(flo))
        for (it in 1:44) {
          mid <- (lo + hi) / 2
          fm <- f(mid)
          # 中點算不出來（0 / 0）就不動
          left <- !is.na(fm) & (is.na(fhi) | (!is.na(flo) & abs(fm - flo) >= abs(fhi - fm)))
          right <- !is.na(fm) & !left
          hi[left] <- mid[left]
          fhi[left] <- fm[left]
          lo[right] <- mid[right]
          flo[right] <- fm[right]
        }
        both <- is.finite(flo) & is.finite(fhi)
        any(abs(fhi - flo)[both] > 1e-5 * (1 + pmin(abs(flo), abs(fhi))[both]))
      }, error = \(err) NA)
      if (is.na(hit) || hit) return(hit)
    }
  }
  !seen
}
