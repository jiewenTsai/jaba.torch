# 潛在變項的斜率檢查（E14）：MML 把鑑別度或負荷估到很大時，答題曲線近乎階梯，Gauss-Hermite 求積要很多點才準，
# 求積誤差又會回頭把估計值拉偏。估到接近 0 時那個參數幾乎沒有資訊。兩種情況都提醒。
# 做法：在每個 observed 敘述裡找「一邊含求積潛在變項、另一邊只含參數」的乘積，用估計值算出那一邊（斜率），
# 乘上潛在變項的標準差（能算出來時），得到以潛在 SD 為單位的斜率。另一邊含資料（例如 exp(v * x[person])）時不算。
# 潛在變項在函數裡面時也不算：beta(plogis(b + theta) * ph, ...) 的 ph 乘的是平均數，不是潛在變項
jaba_latent_slopes <- function(model, par_nat) {
  if (!inherits(model, "jaba_dsl")) return(NULL)
  st <- jaba_statements(model)   # 決定性敘述已代入
  pars <- names(par_nat)
  lat <- list()
  for (s in st) if (is.name(s[[2L]]) && identical(jaba_unpipe(s[[3L]])$how, "quadrature")) {
    dist <- jaba_unpipe(s[[3L]])$dist
    sdv <- if (is.call(dist) && identical(dist[[1L]], as.name("normal")) && length(dist) >= 3L) dist[[3L]]
    lat[[as.character(s[[2L]])]] <- sdv
  }
  if (!length(lat)) return(NULL)
  env <- list2env(lapply(par_nat, as.numeric), parent = baseenv())
  strip <- function(e) {
    if (is.call(e) && identical(e[[1L]], as.name("[")) && is.name(e[[2L]]) && as.character(e[[2L]]) %in% pars) return(e[[2L]])
    if (is.call(e)) for (i in seq_along(e)[-1L]) if (!is.null(e[[i]])) e[[i]] <- strip(e[[i]])
    e
  }
  only_pars <- function(e) { v <- all.vars(strip(e)); length(v) > 0L && all(v %in% pars) }
  value <- function(e) tryCatch({ x <- eval(strip(e), env); if (is.numeric(x) && all(is.finite(x))) as.numeric(x) }, error = \(err) NULL)
  # e 裡的 lv 只經過加減乘除、次方和索引，沒有經過函數
  plain <- function(e, lv) {
    if (!is.call(e) || !lv %in% all.vars(e)) return(TRUE)
    as.character(e[[1L]])[1L] %in% c("+", "-", "*", "/", "^", "(", "[") && all(vapply(as.list(e)[-1L], plain, NA, lv = lv))
  }
  out <- list()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1L]], as.name("*")) && length(e) == 3L) for (k in 2:3) {
      lv <- intersect(all.vars(e[[k]]), names(lat))
      other <- e[[5L - k]]
      if (length(lv) == 1L && !length(intersect(all.vars(other), names(lat))) && only_pars(other) && plain(e[[k]], lv)) {
        v <- value(other)
        sdv <- if (is.null(lat[[lv]])) 1 else value(lat[[lv]])
        if (!is.null(v) && length(sdv) == 1L) out[[length(out) + 1L]] <<- data.frame(
          term = deparse1(other), latent = lv, element = if (length(v) > 1L) seq_along(v) else NA_integer_,
          slope = v * sdv)
      }
    }
    for (i in seq_along(e)[-1L]) if (!is.null(e[[i]])) walk(e[[i]])
  }
  # 常態反應、平均數是潛在變數的線性式：斜率以反應的單位計，大小不說明什麼，而且適應性求積是精確的
  exact <- function(e) {
    d <- jaba_unpipe(e)$dist
    if (!is.call(d) || !as.character(d[[1L]])[1L] %in% c("normal", "lognormal")) return(FALSE)
    sdv <- if (length(d) >= 3L) d[[3L]]
    !length(intersect(all.vars(sdv), names(lat))) && all(setdiff(all.names(d[[2L]]), all.vars(d[[2L]])) %in% c("+", "-", "*", "(", "["))
  }
  for (s in st) if (length(s) == 3L && is.call(s[[3L]]) && isTRUE(s[[3L]]$observed) && !exact(s[[3L]])) walk(s[[3L]])
  if (!length(out)) return(NULL)
  unique(do.call(rbind, out))
}

# 斜率超過 steep（以潛在 SD 為單位）或絕對值低於 flat 時給警告，回傳檢查結果（存進 records$latent_slope）
jaba_check_slopes <- function(model, fit, steep = 5, flat = 0.05, warn = TRUE) {
  nat <- tryCatch(fit$spec$module$transform$to_natural(fit$par), error = \(e) NULL)
  if (is.null(nat)) return(NULL)
  sl <- tryCatch(jaba_latent_slopes(model, nat), error = \(e) NULL)
  if (is.null(sl)) return(NULL)
  # a[item] 的第 9 個元素寫成 a[9]；其他寫法（例如 exp(la[item])）寫成 exp(la[item]) 第 9 個
  one <- grepl("^[A-Za-z._][A-Za-z0-9._]*\\[[^]]*\\]$", sl$term)
  lab <- ifelse(is.na(sl$element), sl$term,
    ifelse(one, sprintf("%s[%d]", sub("\\[.*$", "", sl$term), sl$element), sprintf("%s element %d", sl$term, sl$element)))
  # fix() 固定的斜率不是估計值
  fm <- fit$spec$module$fixed_meta
  own <- mapply(\(t, k) { h <- fm[[sub("\\[.*$", "", t)]]$held; is.null(h) || is.na(k) || is.na(h[k]) }, sl$term, sl$element)
  hi <- own & abs(sl$slope) > steep
  lo <- own & abs(sl$slope) < flat
  fmt <- function(i) paste(sprintf("%s = %.3g", lab[i], sl$slope[i]), collapse = ", ")
  if (warn && any(hi)) warning(sprintf(paste0(
    "jaba_fit: steep effect of the latent variable (%s, in latent SD units, threshold %g). ",
    "The integral then needs many quadrature points, and too few pull the estimate further; ",
    "with sparse data the slope may not be identified: a prior (method = \"map\") or more points can help"),
    fmt(which(hi)), steep), call. = FALSE)
  if (warn && any(lo)) warning(sprintf(
    "jaba_fit: effect of the latent variable near zero (%s, threshold %g): those parameters carry almost no information",
    fmt(which(lo)), flat), call. = FALSE)
  list(slopes = sl, steep = which(hi), flat = which(lo), thresholds = c(flat = flat, steep = steep))
}

# student_t() 的自由度估到很大：那裡就是常態分配，概似對自由度是平的，最佳化器停在那裡也算收斂。
# 從不好的起始值走過去時，估計值可以差很多而沒有訊息
jaba_check_df <- function(model, fit, large = 1e4, caller = "jaba_fit") {
  nat <- tryCatch(fit$spec$module$transform$to_natural(fit$par), error = \(e) NULL)
  if (is.null(nat) || !inherits(model, "jaba_dsl")) return(invisible())
  st <- tryCatch(jaba_statements(model), error = \(e) NULL)
  for (s in st) {
    d <- if (length(s) == 3L && is.call(s[[3L]])) jaba_unpipe(s[[3L]])$dist
    if (!is.call(d) || !identical(d[[1L]], as.name("student_t")) || length(d) < 2L) next
    v <- intersect(all.vars(d[[2L]]), names(nat))
    v <- v[vapply(v, \(x) max(as.numeric(nat[[x]])) > large, NA)]
    if (length(v)) {
      warning(sprintf(paste0(caller, ": the degrees of freedom `%s` of student_t() went to %.2g, where the t distribution is a normal ",
        "distribution. The fit can stop there from poor starting values: fit again with inits = list(%s = 5) and keep the fit with ",
        "the %s. If that one ends here too, use normal()"), v[1L], max(as.numeric(nat[[v[1L]]])), v[1L],
        if (caller == "jaba_cut") "lower `obj` of this stage in print()" else "higher logLik()"), call. = FALSE)
      return(invisible())
    }
  }
  invisible()
}
