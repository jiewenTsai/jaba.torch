# MAP 的預設先驗調整（E16、D13）。jaba.torch 的 MAP 預設不含 Jacobian（眾數在自然尺度，和 Stan optimize、
# PyMC find_MAP 相同），於是邊界上密度不是 0 的先驗可能讓眾數落在邊界。這裡做兩件事：
# 1. boundary-avoiding（Chung et al., 2013, Psychometrika；Stan wiki 的 Gamma(2, 0)）：被積掉的潛在變項
#    （quadrature()、laplace()）的分配尺度參數，若使用者的先驗在 0 的密度不是 0，log 密度加上 log(sigma)
# 2. 鑑別度的 floating 先驗（BILOG 的預設；Mislevy & Stocking, 1989）：乘在求積潛在變項上的正值參數，
#    log a ~ N(mu, 0.5)，mu 取 log a 的平均（封閉解），取代使用者寫的先驗

# 模式的敘述（`~` 呼叫）。決定性敘述（`eta <- ...`）代入後面用到它的地方，斜率才找得到
jaba_statements <- function(model) {
  st <- as.list(model$expr)
  if (identical(st[[1L]], as.name("{"))) st <- st[-1L]
  defs <- list()
  out <- list()
  for (s in st) {
    if (!is.call(s)) next
    if (length(defs)) s <- do.call(substitute, list(s, defs))
    if ((identical(s[[1L]], as.name("<-")) || identical(s[[1L]], as.name("="))) && is.name(s[[2L]])) {
      defs[[as.character(s[[2L]])]] <- s[[3L]]
    } else if (identical(s[[1L]], as.name("~"))) {
      out <- c(out, list(s))
    }
  }
  out
}
jaba_unpipe <- function(r) {
  # quadrature(dist(...), points = ) / laplace(dist(...)) → dist(...) 與推論方式；fix()、tie()、ordered() 這類包裝
  # 一併剝掉（可疊好幾層）
  how <- NA_character_
  while (is.call(r) && length(r) >= 2L && is.name(r[[1L]])) {
    h <- as.character(r[[1L]])
    if (h %in% c("quadrature", "grid", "laplace", "enumerate", "latent", "vi", "variational")) {
      if (is.na(how)) how <- h
    } else if (!h %in% c("fix", "tie", "ordered")) {
      break
    }
    r <- r[[2L]]
  }
  list(dist = r, how = how)
}
jaba_dist_arg <- function(dist, arg) {
  if (!is.call(dist)) return(NULL)
  fam <- as.character(dist[[1L]])
  spec <- jaba.ir::dsl_dists[[fam]]
  if (is.null(spec)) return(NULL)
  a <- as.list(dist)[-1L]
  nm <- names(a) %||% rep("", length(a))
  if (arg %in% nm) return(a[[arg]])
  pos <- a[nm == ""]
  i <- match(arg, spec$args[!spec$args %in% nm])
  if (is.na(i) || i > length(pos)) NULL else pos[[i]]
}
# 先驗在 0 的密度是否不是 0（會讓眾數落在 0）
jaba_positive_at_zero <- function(dist) {
  if (!is.call(dist)) return(FALSE)
  fam <- as.character(dist[[1L]])
  if (fam %in% c("half_normal", "exponential", "pc_sd", "half_flat", "uniform", "student_t", "normal", "flat")) return(TRUE)
  if (fam == "gamma") {
    al <- jaba_dist_arg(dist, "alpha")
    return(is.numeric(al) && al <= 1)
  }
  FALSE
}

# 被積掉的潛在變項的尺度參數裡，使用者先驗在 0 的密度不是 0 的那些
jaba_hier_scales <- function(model, positive, any_prior = FALSE) {
  st <- jaba_statements(model)
  prior_of <- list()
  for (s in st) if (is.name(s[[2L]])) prior_of[[as.character(s[[2L]])]] <- jaba_unpipe(s[[3L]])
  out <- character()
  for (s in st) {
    u <- jaba_unpipe(s[[3L]])
    if (is.na(u$how) || u$how == "enumerate") next
    sg <- jaba_dist_arg(u$dist, "sigma") %||% jaba_dist_arg(u$dist, "sd")
    if (is.call(sg) && identical(sg[[1L]], as.name("["))) sg <- sg[[2L]]
    if (!is.name(sg)) next
    v <- as.character(sg)
    if (v %in% positive && !is.null(prior_of[[v]]) && is.na(prior_of[[v]]$how) && (any_prior || jaba_positive_at_zero(prior_of[[v]]$dist))) out <- c(out, v)
  }
  unique(out)
}

# 被積掉的多變量常態潛在變項的相關矩陣或共變數矩陣，使用者先驗在奇異的邊界上密度不是 0 的那些
# （lkj_corr(eta <= 1)、wishart(nu <= d + 1)）。Chung et al. (2015, JEBS) 的 Wishart(d + 2, 尺度 → ∞) 先驗
# 在眾數估計時等於 log 密度加 0.5 log det Sigma；Sigma = D R D 時是各 log sd（已由上面的尺度項處理）加 0.5 log det R
# a constant argument of a prior: a number, or a symbol given in the data or the model's environment
jaba_const <- function(e, model, data = NULL) {
  if (is.numeric(e)) return(e)
  if (!is.name(e)) return(NULL)
  nm <- as.character(e)
  v <- if (!is.null(data) && !is.null(data[[nm]])) data[[nm]] else if (is.environment(model$env)) get0(nm, envir = model$env) else NULL
  if (is.numeric(v) && length(v) == 1L) v else NULL
}

jaba_hier_corr <- function(model, data = NULL) {
  st <- jaba_statements(model)
  prior_of <- list()
  for (s in st) if (is.name(s[[2L]])) prior_of[[as.character(s[[2L]])]] <- jaba_unpipe(s[[3L]])
  at_edge <- function(d) {
    if (!is.call(d)) return(FALSE)
    fam <- as.character(d[[1L]])
    # eta 省略時是 1（均勻的相關矩陣）。寫成符號時到資料與模式的環境找值
    if (fam == "lkj_corr") { e <- jaba_const(jaba_dist_arg(d, "eta") %||% 1, model, data); return(is.numeric(e) && e <= 1) }
    if (fam == "wishart") {
      nu <- jaba_const(jaba_dist_arg(d, "nu"), model, data); S <- jaba_dist_arg(d, "Sigma")
      k <- if (is.call(S) && identical(S[[1L]], as.name("diag"))) jaba_const(S[[2L]], model, data) else NULL
      return(is.numeric(nu) && is.numeric(k) && nu <= k + 1)
    }
    FALSE
  }
  out <- character()
  for (s in st) {
    u <- jaba_unpipe(s[[3L]])
    if (is.na(u$how) || u$how == "enumerate" || !is.call(u$dist) || !identical(u$dist[[1L]], as.name("multi_normal"))) next
    for (arg in c("corr", "cov")) {
      v <- jaba_dist_arg(u$dist, arg)
      if (!is.name(v)) next
      v <- as.character(v)
      if (!is.null(prior_of[[v]]) && is.na(prior_of[[v]]$how) && at_edge(prior_of[[v]]$dist)) out <- c(out, v)
    }
  }
  unique(out)
}

# 乘在求積潛在變項上的斜率參數：p[idx]（p 是正值外層參數）或 exp(q[idx])（q 是 log 斜率）
jaba_slope_params <- function(model, positive, outer) {
  st <- jaba_statements(model)
  lat <- character()
  for (s in st) if (is.name(s[[2L]]) && identical(jaba_unpipe(s[[3L]])$how, "quadrature")) lat <- c(lat, as.character(s[[2L]]))
  if (!length(lat)) return(list())
  base <- function(e) if (is.call(e) && identical(e[[1L]], as.name("["))) e[[2L]] else e
  out <- list()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1L]], as.name("*")) && length(e) == 3L) for (k in 2:3) {
      if (length(intersect(all.vars(e[[k]]), lat)) == 1L && !length(intersect(all.vars(e[[5L - k]]), lat))) {
        f <- e[[5L - k]]
        b <- base(f)
        if (is.name(b) && as.character(b) %in% positive) out[[as.character(b)]] <<- "positive"
        if (is.call(f) && identical(f[[1L]], as.name("exp")) && is.name(base(f[[2L]])) && as.character(base(f[[2L]])) %in% outer) {
          out[[as.character(base(f[[2L]]))]] <<- "log"
        }
      }
    }
    for (i in seq_along(e)[-1L]) if (!is.null(e[[i]])) walk(e[[i]])
  }
  for (s in st) if (length(s) == 3L && is.call(s[[3L]]) && isTRUE(s[[3L]]$observed)) walk(s[[3L]])
  out
}

# 參數的先驗敘述裡沒有 dim（或 dim = 1）：純量
jaba_scalar_param <- function(model, v) {
  for (s in jaba_statements(model)) {
    if (!is.name(s[[2L]]) || as.character(s[[2L]]) != v) next
    dm <- jaba_dist_arg(jaba_unpipe(s[[3L]])$dist, "dim")
    return(is.null(dm) || (is.numeric(dm) && prod(dm) == 1))
  }
  FALSE
}

# 目標裡的項只帶自己的引數（不帶模式物件與它的環境，見 P0-4 的測試）
map_ba_term <- function(v) {
  force(v)
  function(E) E$val[[v]]$log()$sum()
}
map_ba_logdet_term <- function(v) {
  force(v)
  function(E) {
    x <- E$val[[v]]
    d <- as.integer(round(sqrt(x$numel())))
    torch::torch_logdet(x$reshape(c(d, d))) * 0.5
  }
}
# 先驗定義在 log a 上（normal），眾數也在 log a 上（E16 驗證的版本）。不加 lognormal 在 a 尺度的 -log a：
# 中心跟著 log a 的平均走，-log a 沒有回拉的力量，會把所有 a 往 0 壓（D13 試跑：a 平均從 0.8 掉到 0.6）
map_float_term <- function(v, s2, pos = TRUE) {
  force(v)
  force(s2)
  function(E) {
    x <- E$val[[v]]
    la <- if (pos) x$log() else x
    d <- la - la$mean()
    (d * d)$sum()$neg() / s2
  }
}

# gen_model(outer = ) 的設定：回傳一個函數，產生器拿到各外層參數的變換種類（kinds）後呼叫它
jaba_map_outer <- function(model, jacobian, boundary, slope_prior, slope_sd = 0.5, data = NULL) {
  force(model); force(jacobian); force(boundary); force(slope_prior); force(slope_sd); force(data)
  function(kinds) {
  outer <- names(kinds)
  positive <- outer[kinds == "log"]
  extra <- list()
  info <- list(jacobian = jacobian, boundary = character(), slope = list())
  if (!jacobian && boundary) {
    bs <- jaba_hier_scales(model, positive)
    for (v in bs) extra <- c(extra, list(map_ba_term(v)))
    bc <- jaba_hier_corr(model, data)
    for (v in bc) extra <- c(extra, list(map_ba_logdet_term(v)))
    info$boundary <- c(bs, bc)
  }
  drop <- character()
  if (slope_prior == "float") {
    sp <- jaba_slope_params(model, positive, outer)
    # 只有一個斜率時 floating 先驗是常數（log a 減自己的平均恆為 0）：保留使用者的先驗
    sp <- sp[!vapply(names(sp), \(v) jaba_scalar_param(model, v), logical(1))]
    for (v in names(sp)) {
      extra <- c(extra, list(map_float_term(v, 2 * slope_sd^2, sp[[v]] == "positive")))
    }
    drop <- names(sp)
    info$slope <- sp
  }
  list(jacobian = jacobian, extra = extra, drop = drop, info = info)
  }
}

# 邊界檢查：MAP 估計後，被積掉的潛在變項的尺度參數小於 tol_scale，或其他正值參數小於 tol 時提醒
jaba_check_boundary <- function(model, fit, tol_scale = 1e-3, tol = 1e-8) {
  nat <- tryCatch(fit$spec$module$transform$to_natural(fit$par), error = \(e) NULL)
  fm <- fit$spec$module$fixed_meta
  if (is.null(nat) || is.null(fm)) return(NULL)
  pos <- intersect(names(fm)[vapply(fm, \(e) identical(e$kind, "log"), logical(1))], names(nat))
  hier <- if (inherits(model, "jaba_dsl")) tryCatch(jaba_hier_scales(model, pos, any_prior = TRUE), error = \(e) character()) else character()
  hit <- unlist(lapply(pos, \(v) {
    x <- as.numeric(nat[[v]])
    if (any(x < if (v %in% hier) tol_scale else tol)) sprintf("%s = %.2g", if (length(x) > 1L) sprintf("%s[%d]", v, which.min(x)) else v, min(x))
  }))
  if (length(hit)) {
    warning("jaba_fit: MAP estimate at the boundary (", paste(hit, collapse = ", "), "). ",
      "Its prior has positive density at 0; for the scale of an integrated latent variable a boundary-avoiding prior ",
      "(gamma(2, small rate), the default with boundary = TRUE) keeps the mode inside", call. = FALSE)
  }
  hit
}
