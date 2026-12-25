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
# 把推論方式（how：具名，quadrature 或 laplace）寫回沒有標記的變數的敘述，只給本檔的分析用，不拿去產生程式
jaba_mark_held <- function(model, how) {
  if (!length(how) || !inherits(model, "jaba_dsl")) return(model)
  for (i in seq_along(model$expr)) {
    s <- model$expr[[i]]
    if (!is.call(s) || !identical(s[[1L]], as.name("~")) || !is.name(s[[2L]])) next
    v <- as.character(s[[2L]])
    if (v %in% names(how) && is.na(jaba_unpipe(s[[3L]])$how)) model$expr[[i]][[3L]] <- call(how[[v]], s[[3L]])
  }
  model
}
# 敘述裡有 fix() 的變數（全部是 NA 時 jaba.ir 不記在 held 裡，但一樣不能標記）
jaba_fix_vars <- function(model) {
  if (!inherits(model, "jaba_dsl")) return(character())
  has <- function(r) is.call(r) && is.name(r[[1L]]) && as.character(r[[1L]]) %in% c("fix", "tie", "ordered") && length(r) > 1L &&
    (identical(r[[1L]], as.name("fix")) || has(r[[2L]]))
  as.character(unlist(lapply(jaba_statements(model), \(s) if (is.name(s[[2L]]) && has(s[[3L]])) as.character(s[[2L]]))))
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
# 先驗在 0 的密度是否不是 0（會讓眾數落在 0）。NA：形狀參數不是常數，看不出來
jaba_positive_at_zero <- function(dist, model = NULL, data = NULL) {
  if (!is.call(dist)) return(FALSE)
  fam <- as.character(dist[[1L]])
  if (fam %in% c("half_normal", "exponential", "pc_sd", "half_flat", "uniform", "student_t", "normal", "flat")) return(TRUE)
  shape <- switch(fam, gamma = "alpha", weibull = "shape")
  if (!is.null(shape)) {
    al <- jaba_const(jaba_dist_arg(dist, shape), model, data)
    return(if (is.null(al)) NA else al <= 1)
  }
  FALSE
}

# 潛在變項的 SD 寫成外層參數的乘積：log SD = 常數 + sum_k power_k log p_k（或 power_k q_k，若以 exp(q) 出現）。
# 回傳 list(terms, ok)；ok = FALSE 表示不是這種形式（例如 sqrt(v1 + v2)）。kinds：各外層參數的變換種類
jaba_monomial <- function(e, kinds, latent = character(), power = 1) {
  none <- function(ok) list(terms = list(), ok = ok)
  if (is.numeric(e)) return(none(TRUE))
  is_idx <- is.call(e) && identical(e[[1L]], as.name("["))
  if (is.name(e) || (is_idx && is.name(e[[2L]]))) {
    v <- as.character(if (is_idx) e[[2L]] else e)
    if (v %in% latent) return(none(FALSE))
    if (!v %in% names(kinds)) return(none(TRUE))
    neg <- kinds[[v]] == "identity"   # 可以是負的
    return(list(terms = list(list(var = v, power = power, idx = if (is_idx) as.list(e)[-(1:2)], log = FALSE, neg = neg)), ok = !neg))
  }
  if (!is.call(e)) return(none(FALSE))
  fn <- if (is.name(e[[1L]])) as.character(e[[1L]]) else ""
  both <- function(x, y) list(terms = c(x$terms, y$terms), ok = x$ok && y$ok)
  if (fn == "(") return(jaba_monomial(e[[2L]], kinds, latent, power))
  if (fn == "*" && length(e) == 3L) return(both(jaba_monomial(e[[2L]], kinds, latent, power), jaba_monomial(e[[3L]], kinds, latent, power)))
  if (fn == "/" && length(e) == 3L) return(both(jaba_monomial(e[[2L]], kinds, latent, power), jaba_monomial(e[[3L]], kinds, latent, -power)))
  if (fn == "sqrt") return(jaba_monomial(e[[2L]], kinds, latent, power / 2))
  if (fn == "^" && is.numeric(k <- jaba_number(e[[3L]]))) return(jaba_monomial(e[[2L]], kinds, latent, power * k))
  if (fn == "exp") return(jaba_log_sum(e[[2L]], kinds, latent, power))
  none(!length(intersect(all.vars(e), c(names(kinds), latent))))
}
# exp(q) 的 q 寫成 常數 + sum_k power_k q_k：exp(1 + ls) 和 exp(ls) 只差一個常數
jaba_log_sum <- function(q, kinds, latent = character(), power = 1) {
  if (!length(intersect(all.vars(q), c(names(kinds), latent)))) return(list(terms = list(), ok = TRUE))
  again <- function(q, power) jaba_log_sum(q, kinds, latent, power)
  h <- if (is.call(q) && is.name(q[[1L]])) as.character(q[[1L]]) else ""
  if (h == "(") return(again(q[[2L]], power))
  if (h %in% c("+", "-")) {
    sign <- if (h == "-") -1 else 1
    if (length(q) == 2L) return(again(q[[2L]], sign * power))
    x <- again(q[[2L]], power)
    y <- again(q[[3L]], sign * power)
    return(list(terms = c(x$terms, y$terms), ok = x$ok && y$ok))
  }
  if (h == "*" && !is.null(k <- jaba_number(q[[2L]]))) return(again(q[[3L]], power * k))
  if (h == "*" && !is.null(k <- jaba_number(q[[3L]]))) return(again(q[[2L]], power * k))
  if (h == "/" && !is.null(k <- jaba_number(q[[3L]]))) return(again(q[[2L]], power / k))
  qi <- h == "["
  v <- if (is.name(q)) as.character(q) else if (qi && is.name(q[[2L]])) as.character(q[[2L]]) else ""
  if (v %in% names(kinds) && kinds[[v]] == "identity") {
    return(list(terms = list(list(var = v, power = power, idx = if (qi) as.list(q)[-(1:2)], log = TRUE, neg = FALSE)), ok = TRUE))
  }
  list(terms = list(), ok = FALSE)
}
jaba_number <- function(e) {
  if (missing(e) || identical(e, quote(expr = ))) return(NULL)
  if (!is.numeric(e) && length(all.vars(e))) return(NULL)
  v <- tryCatch(eval(e, baseenv()), error = \(err) NULL)
  if (is.numeric(v) && length(v) == 1L) v
}

# 潛在變項 v 在運算式 e 裡的每一次出現：下標，以及（在同一個線性式子裡）乘在它上面的因子。
# plogis()、exp() 這類函數以外的因子不算；除以 v、v 乘以自己時 fac 是 NULL
jaba_occurrences <- function(e, v) {
  out <- list()
  # ix：外面已經有的下標，(s * z)[person] 等於 s * z[person]
  walk <- function(e, fac, ix = NULL) {
    if (is.name(e)) {
      if (identical(as.character(e), v)) out[[length(out) + 1L]] <<- list(idx = ix, fac = fac)
      return(invisible())
    }
    if (!is.call(e)) return(invisible())
    fn <- if (is.name(e[[1L]])) as.character(e[[1L]]) else ""
    if (fn == "[") {
      own <- as.list(e)[-(1:2)]
      if (is.name(e[[2L]])) {
        if (identical(as.character(e[[2L]]), v)) out[[length(out) + 1L]] <<- list(idx = own, fac = fac)
      } else walk(e[[2L]], fac, own)
      for (k in seq_along(own)) if (!identical(own[[k]], quote(expr = ))) walk(own[[k]], list())
      return(invisible())
    }
    if (fn %in% c("*", "%*%") && length(e) == 3L) {
      has <- c(v %in% all.vars(e[[2L]]), v %in% all.vars(e[[3L]]))
      for (k in 1:2) if (has[k]) walk(e[[k + 1L]], if (all(has) || is.null(fac)) NULL else c(fac, list(e[[4L - k]])), ix)
    } else if (fn == "/" && length(e) == 3L) {
      walk(e[[2L]], if (is.null(fac)) NULL else c(fac, list(call("/", 1, e[[3L]]))), ix)
      walk(e[[3L]], NULL, ix)
    } else {
      pass <- fn %in% c("(", "+", "-", "sum", "rowSums", "colSums", "t", "c", "cbind")
      for (k in seq_along(e)[-1L]) if (!is.null(e[[k]]) && !identical(e[[k]], quote(expr = ))) walk(e[[k]], if (pass) fac else list(), ix)
    }
  }
  walk(e, list())
  out
}

# 同一個參數出現幾次（s * s、exp(l1 + l1)）：冪次相加，和 s^2、exp(2 * l1) 一樣
jaba_add_powers <- function(terms) {
  out <- list()
  for (t in terms) {
    k <- paste(t$var, t$log, deparse1(t$idx))
    if (is.null(out[[k]])) out[[k]] <- t else out[[k]]$power <- out[[k]]$power + t$power
  }
  Filter(\(t) abs(t$power) > 1e-12, out)
}
# 兩次出現共同的因子：同一個參數、同一個方向，取比較小的冪次
jaba_common_powers <- function(x, y) {
  for (k in names(x)) {
    p <- c(x[[k]]$power, if (!is.null(y[[k]])) y[[k]]$power else 0)
    x[[k]]$power <- if (prod(p) > 0) sign(p[1L]) * min(abs(p)) else 0
  }
  Filter(\(t) t$power != 0, x)
}

# 每個被積掉的潛在變項的 SD：中心化寫法是分配的 sigma（或 sd）；非中心化寫法（s * z，z 的 sigma 是常數）是每次出現都
# 乘在它上面的純量參數。s[1] * z[i, 1] 這樣的常數下標、s[g[person]] * z[person] 這樣沿著 z 的下標走的組別 SD 也算；
# a[item] * theta[person] 是斜率，不算。寫法不同的同一個模式得到同一組 terms
jaba_latent_sds <- function(model, kinds) {
  st <- jaba_statements(model)
  how <- list()
  for (s in st) if (is.name(s[[2L]])) how[[as.character(s[[2L]])]] <- jaba_unpipe(s[[3L]])
  latent <- names(how)[!vapply(how, \(u) is.na(u$how), logical(1))]
  out <- list()
  for (v in latent) {
    u <- how[[v]]
    if (u$how == "enumerate" || !is.call(u$dist)) next
    sg <- jaba_dist_arg(u$dist, "sigma") %||% jaba_dist_arg(u$dist, "sd")
    m <- if (is.null(sg)) list(terms = list(), ok = TRUE) else jaba_monomial(sg, kinds, latent)
    occ <- list()
    for (s in st) if (!identical(as.character(s[[2L]])[1L], v)) occ <- c(occ, jaba_occurrences(s[[3L]], v))
    common <- list()
    for (o in occ) {
      own <- unique(all.vars(as.call(c(list(as.name("c")), o$idx))))
      tm <- if (!is.null(o$fac)) unlist(lapply(o$fac, \(f) jaba_monomial(f, kinds, latent)$terms), recursive = FALSE)
      tm <- Filter(\(t) {
        if (is.null(t$idx)) return(jaba_scalar_param(model, t$var))
        num <- all(vapply(t$idx, \(i) !is.null(jaba_number(i)), logical(1)))
        num || (length(own) > 0L && all(own %in% all.vars(as.call(c(list(as.name("c")), t$idx)))))
      }, tm %||% list())
      # 常數下標跟著 z 的欄：s[1] * z[i, 1] 和 s[2] * z[i, 2] 各有自己的 SD，合起來是 s 的這兩個元素
      col <- Filter(\(i) !is.null(jaba_number(i)), o$idx %||% list())
      key <- if (length(col)) paste(vapply(col, \(i) as.character(jaba_number(i)), ""), collapse = ",") else "all"
      tm <- jaba_add_powers(tm)
      common[[key]] <- if (is.null(common[[key]])) tm else jaba_common_powers(common[[key]], tm)
    }
    # 每一欄的 SD 是分配的 sigma 乘上那一欄共同的因子
    tm <- if (length(common)) unlist(lapply(unname(common), \(x) jaba_add_powers(c(m$terms, x))), recursive = FALSE) else jaba_add_powers(m$terms)
    if (length(tm)) tm <- unname(tm[!duplicated(vapply(tm, \(t) paste(t$var, t$power, t$log, deparse1(t$idx)), ""))])
    out[[v]] <- list(sd = sg, terms = tm, ok = m$ok)
  }
  out
}

# 避免邊界的項（Chung et al., 2013）是 log SD，所以對變異數 v 是 0.5 log v，對精確度 tau 是 -0.5 log tau：寫法不同，
# 眾數相同。只有先驗在 SD = 0 那一端的密度不是 0 的參數才加：冪次為正看 0，冪次為負（精確度）看無限大，那裡只有
# 平坦先驗不趨近 0；exp(q) 的 q 也只有平坦先驗。沒有加的原因記在 why
jaba_boundary_terms <- function(model, kinds, data = NULL, any_prior = FALSE) {
  prior_of <- list()
  for (s in jaba_statements(model)) if (is.name(s[[2L]])) prior_of[[as.character(s[[2L]])]] <- jaba_unpipe(s[[3L]])
  # half_flat() 的參數在產生的程式裡沒有變換，但只能是正的
  for (v in names(kinds)) if (kinds[[v]] == "identity" && is.call(prior_of[[v]]$dist) && identical(prior_of[[v]]$dist[[1L]], as.name("half_flat"))) kinds[[v]] <- "log"
  add <- list()
  why <- character()
  for (z in names(sds <- jaba_latent_sds(model, kinds))) {
    x <- sds[[z]]
    if (!x$ok && length(intersect(all.vars(x$sd), names(kinds)))) {
      why <- c(why, sprintf("the SD of `%s`, `%s`, is not a product of positive parameters", z, deparse1(x$sd)))
      next
    }
    for (t in x$terms) {
      pr <- prior_of[[t$var]]
      if (is.null(pr) || !is.na(pr$how)) next
      fam <- if (is.call(pr$dist)) as.character(pr$dist[[1L]]) else ""
      open <- if (t$log || t$power < 0) fam %in% c("flat", "half_flat") else jaba_positive_at_zero(pr$dist, model, data)
      if (t$neg) {
        why <- c(why, sprintf("`%s`, the SD of `%s`, can be negative", t$var, z))
        next
      }
      if (!t$log && kinds[[t$var]] != "log") {
        why <- c(why, sprintf("`%s` has the bounded prior `%s`", t$var, deparse1(pr$dist)))
        next
      }
      if (any_prior || isTRUE(open)) {
        el <- if (length(t$idx) == 1L) jaba_number(t$idx[[1L]])
        # 多維下標：整個參數
        add[[paste(t$var, el %||% "")]] <- list(var = t$var, power = t$power, log = t$log, el = el)
      } else {
        why <- c(why, if (is.na(open)) sprintf("the shape of the prior `%s` of `%s` is not a constant", deparse1(pr$dist), t$var)
          else sprintf("the prior `%s` of `%s` already has density 0 where the SD of `%s` is 0", deparse1(pr$dist), t$var, z))
      }
    }
  }
  # 整個參數已經有項時，同一參數的個別元素不重複加
  all_of <- vapply(add, \(t) if (is.null(t$el)) t$var else "", "")
  add <- add[vapply(add, \(t) is.null(t$el) || !t$var %in% all_of, logical(1))]
  list(add = unname(add), why = unique(why))
}

# 被積掉的潛在變項的尺度參數裡，使用者先驗在 SD = 0 的密度不是 0 的那些（名稱）
jaba_hier_scales <- function(model, positive, any_prior = FALSE, data = NULL) {
  kinds <- stats::setNames(rep("log", length(positive)), positive)
  unique(vapply(jaba_boundary_terms(model, kinds, data, any_prior)$add, \(t) t$var, ""))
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

# 乘在求積潛在變項上的每一個斜率參數（任何寫法）與它在模式裡的先驗，去掉潛在變項的 SD
jaba_written_slopes <- function(model, kinds) {
  st <- jaba_statements(model)
  pr <- list()
  for (s in st) if (is.name(s[[2L]])) pr[[as.character(s[[2L]])]] <- jaba_unpipe(s[[3L]])
  lat <- names(pr)[vapply(pr, \(u) u$how %in% c("quadrature", "grid"), logical(1))]
  sds <- unlist(lapply(jaba_latent_sds(model, kinds), \(x) vapply(x$terms, \(t) t$var, "")))
  hit <- character()
  for (s in st) if (is.call(s[[3L]]) && isTRUE(s[[3L]]$observed)) for (v in lat) for (o in jaba_occurrences(s[[3L]], v)) {
    hit <- c(hit, unlist(lapply(o$fac, \(f) vapply(jaba_monomial(f, kinds, lat)$terms, \(t) t$var, ""))))
  }
  hit <- setdiff(unique(hit), sds)
  vapply(stats::setNames(hit, hit), \(v) {
    d <- pr[[v]]$dist
    if (is.call(d)) d$dim <- NULL
    deparse1(d)
  }, "")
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

# floating 先驗只看 log a 減自己的平均，a -> c a、theta -> theta / c 時概似和它都不變。潛在變項的 SD 也自由估計時，
# 尺度只剩 SD 自己的先驗在決定：估計值就是先驗的尺度。以 theta 的敘述判斷（中心化、非中心化、變異數、共變數矩陣都算）：
# 每一個用到 theta 的觀察敘述都有一個自由的 floating 斜率乘在 theta 上，而且 SD 能自由縮放，才算不能識別
jaba_refuse_free_scale <- function(model, kinds, slopes, fixed = NULL, at = list()) {
  st <- jaba_statements(model)
  # fix()、tie() 或 fixed = 給了任何一個元素的參數，尺度就定下來了
  held <- names(fixed)[vapply(fixed, \(x) any(!is.na(x)), logical(1))]
  how <- list()
  for (s in st) if (is.name(s[[2L]])) {
    v <- as.character(s[[2L]])
    how[[v]] <- jaba_unpipe(s[[3L]])
    r <- s[[3L]]
    while (is.call(r) && is.name(r[[1L]]) && as.character(r[[1L]]) %in% c("fix", "tie", "ordered")) {
      if (identical(r[[1L]], as.name("fix"))) held <- c(held, v)
      r <- r[[2L]]
    }
  }
  latent <- names(how)[!vapply(how, \(u) is.na(u$how), logical(1))]
  # at：fix() 的值。潛在變項有一個元素固定在 0 以外的數，尺度就定下來了
  latent <- setdiff(latent, names(at)[vapply(at, \(h) any(as.numeric(h$values) != 0, na.rm = TRUE), logical(1))])
  free <- setdiff(names(kinds), held)
  slopes <- setdiff(slopes, held)
  # 運算式能否靠自由參數縮放任意倍
  scales <- function(e) {
    if (is.name(e)) return(as.character(e) %in% free && kinds[[as.character(e)]] != "logit")
    if (!is.call(e)) return(FALSE)
    fn <- if (is.name(e[[1L]])) as.character(e[[1L]]) else ""
    if (fn %in% c("[", "(", "sqrt", "^")) return(scales(e[[2L]]))
    if (fn %in% c("*", "/") && length(e) == 3L) return(scales(e[[2L]]) || scales(e[[3L]]))
    if (fn == "+" && length(e) == 3L) return(scales(e[[2L]]) && scales(e[[3L]]))
    if (fn == "exp") {
      shift <- function(q) if (is.name(q)) as.character(q) %in% free else if (is.call(q)) {
        h <- as.character(q[[1L]])[1L]
        if (h %in% c("[", "(")) shift(q[[2L]]) else if (h %in% c("+", "-") && length(q) == 3L) shift(q[[2L]]) || shift(q[[3L]]) else FALSE
      } else FALSE
      return(shift(e[[2L]]))
    }
    FALSE
  }
  # 一個因子拆成乘積的各項，留下能縮放的
  leaves <- function(e) {
    if (is.call(e) && as.character(e[[1L]])[1L] %in% c("*", "/", "(")) return(unlist(lapply(as.list(e)[-1L], leaves), recursive = FALSE))
    if (scales(e)) list(e)
  }
  # theta 的平均數能不能跟著縮放：0，或每一項都有自由的係數，或是也能縮放的潛在變項
  zero_or_scales <- function(e, S) {
    if (is.null(e) || identical(as.numeric(jaba_number(e)), 0)) return(TRUE)
    if (is.call(e) && as.character(e[[1L]])[1L] %in% c("+", "-", "(", "c")) return(all(vapply(as.list(e)[-1L], zero_or_scales, logical(1), S = S)))
    if (is.call(e) && identical(e[[1L]], as.name("rep"))) return(zero_or_scales(e[[2L]], S))
    scales(e) || length(intersect(all.vars(e), S)) > 0L
  }
  # 能一起縮放的潛在變項：從全部開始，拿掉被固定的，直到不再變動
  S <- latent
  info <- list()
  repeat {
    keep <- vapply(S, \(v) {
      d <- how[[v]]$dist
      if (!is.call(d) || how[[v]]$how == "enumerate") return(FALSE)
      sc <- jaba_dist_arg(d, "sigma") %||% jaba_dist_arg(d, "sd") %||% jaba_dist_arg(d, "cov") %||% jaba_dist_arg(d, "prec")
      own <- !is.null(sc) && scales(sc) && zero_or_scales(jaba_dist_arg(d, "mu"), S)
      by <- if (own) sc
      hit <- character()
      for (s in st) {
        to <- as.character(s[[2L]])[1L]
        if (identical(to, v)) next
        for (o in jaba_occurrences(s[[3L]], v)) {
          if (is.null(o$fac)) return(FALSE)
          lf <- unlist(lapply(o$fac, leaves), recursive = FALSE)
          is_slope <- vapply(lf %||% list(), \(f) length(intersect(all.vars(f), slopes)) > 0L, logical(1))
          if (length(lf) + (to %in% S) + own < 2L) return(FALSE)
          hit <- c(hit, unlist(lapply(lf[is_slope], \(f) intersect(all.vars(f), slopes))))
          if (is.null(by) && any(!is_slope)) by <- lf[!is_slope][[1L]]
        }
      }
      info[[v]] <<- list(own = own, by = by, hit = unique(hit))
      TRUE
    }, logical(1))
    if (all(keep)) break
    S <- S[keep]
  }
  for (v in S) {
    a <- info[[v]]$hit
    by <- info[[v]]$by
    if (!length(a) || is.null(by) || !how[[v]]$how %in% c("quadrature", "grid")) next
    by <- deparse1(by)
    gen_stop(sprintf(paste0("the scale of `%s` is not identified: its SD `%s` and all slopes `%s` are free, and the floating ",
      "slope prior fixes only the ratios of the slopes, so the estimate of the SD would only repeat its prior. Fix the SD at 1 (%s), ",
      "or use slope_prior = \"model\" so that the prior of `%s` in the model sets the scale."),
      v, by, paste(a, collapse = "`, `"),
      if (info[[v]]$own) sprintf("write 1 in place of `%s` in the distribution of `%s`", by, v) else sprintf("leave out the factor `%s`", by), a[1L]))
  }
  invisible(NULL)
}

# 目標裡的項只帶自己的引數（不帶模式物件與它的環境，見 P0-4 的測試）
# t：jaba_boundary_terms() 的一項。power * log(參數)，log = TRUE 時參數本身就在 log 尺度
# held：fix() 固定的元素不加項（那個 SD 不估計）
map_ba_term <- function(t, held = NULL) {
  v <- t$var
  free <- if (!is.null(held)) which(is.na(as.numeric(held$values)))
  if (!is.null(free) && !is.null(t$el)) free <- intersect(free, t$el)
  if (!is.null(free)) free <- tl(free)
  k <- t$power
  is_log <- t$log
  el <- t$el
  function(E) {
    x <- E$val[[v]]
    if (!is.null(free)) x <- x$reshape(-1L)$index_select(1L, free) else if (!is.null(el)) x <- x$reshape(-1L)$narrow(1L, el, 1L)
    (if (is_log) x else x$log())$sum() * k
  }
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
# free：fix() 固定的斜率不算先驗的資料時，只有自由的元素進平均與離差
map_float_term <- function(v, s2, pos = TRUE, free = NULL) {
  force(v)
  force(s2)
  force(pos)
  free <- if (!is.null(free)) tl(free)
  function(E) {
    x <- E$val[[v]]
    if (!is.null(free)) x <- x$reshape(-1L)$index_select(1L, free)
    la <- if (pos) x$log() else x
    d <- la - la$mean()
    (d * d)$sum()$neg() / s2
  }
}

# gen_model(outer = ) 的設定：回傳一個函數，產生器拿到各外層參數的變換種類（kinds）後呼叫它
jaba_map_outer <- function(model, jacobian, boundary, slope_prior, slope_sd = 0.5, data = NULL, fixed = NULL) {
  force(fixed); force(model); force(jacobian); force(boundary); force(slope_prior); force(slope_sd); force(data)
  # how：有 fix() 而且被積掉的變數，和自動選的方法。使用者不能標記它們，所以補上標記，預設才和沒有 fix() 的模式相同
  function(kinds, held = list(), how = NULL) {
  written <- model
  model <- jaba_mark_held(model, how)
  outer <- names(kinds)
  # fix() 固定、不算先驗的資料的元素
  free_of <- function(v) if (!is.null(h <- held[[v]]) && !isTRUE(h$as_data)) which(is.na(as.numeric(h$values)))
  positive <- outer[kinds == "log"]
  extra <- list()
  info <- list(jacobian = jacobian, boundary = character(), slope = list(), slope_written = jaba_written_slopes(model, kinds))
  if (jacobian || !boundary) {
    n <- length(jaba_boundary_terms(model, kinds, data)$add) + length(jaba_hier_corr(model, data))
    if (n) info$no_boundary <- if (jacobian) "the objective includes the Jacobian (jacobian = TRUE)" else "boundary = FALSE"
  } else {
    bt <- jaba_boundary_terms(model, kinds, data)
    for (t in bt$add) extra <- c(extra, list(map_ba_term(t, held[[t$var]])))
    bs <- unique(vapply(bt$add, \(t) t$var, ""))
    info$no_boundary <- bt$why
    bc <- jaba_hier_corr(model, data)
    # 整個固定的相關矩陣不估計
    bc <- bc[!vapply(bc, \(v) !is.null(held[[v]]) && !anyNA(held[[v]]$values), logical(1))]
    for (v in bc) extra <- c(extra, list(map_ba_logdet_term(v)))
    info$boundary <- c(bs, bc)
  }
  drop <- character()
  if (slope_prior == "float") {
    sp <- jaba_slope_params(model, positive, outer)
    # 只有一個斜率時 floating 先驗是常數（log a 減自己的平均恆為 0）：保留使用者的先驗
    sp <- sp[!vapply(names(sp), \(v) jaba_scalar_param(model, v) || length(free_of(v)) == 1L, logical(1))]
    for (v in names(sp)) {
      extra <- c(extra, list(map_float_term(v, 2 * slope_sd^2, sp[[v]] == "positive", free_of(v))))
    }
    drop <- names(sp)
    info$slope <- sp
    if (length(sp)) jaba_refuse_free_scale(model, kinds, names(sp), fixed, held)
  }
  # 哪些是因為 fix() 才加的（沒有標記時不會有）：每次估計都說出來
  if (length(how)) {
    b <- if (length(info$boundary)) setdiff(info$boundary, c(vapply(jaba_boundary_terms(written, kinds, data)$add, \(t) t$var, ""), jaba_hier_corr(written, data)))
    s <- if (length(drop)) setdiff(drop, names(jaba_slope_params(written, positive, outer)))
    by <- names(how)[vapply(names(how), \(z) {
      one <- jaba_mark_held(written, how[z])
      any(b %in% c(vapply(jaba_boundary_terms(one, kinds, data)$add, \(t) t$var, ""), jaba_hier_corr(one, data))) ||
        any(s %in% names(jaba_slope_params(one, positive, outer)))
    }, logical(1))]
    if (length(by)) info$by_fix <- list(vars = by, boundary = b, slope = s)
  }
  list(jacobian = jacobian, extra = extra, drop = drop, info = info)
  }
}

# 邊界檢查：MAP 估計後，被積掉的潛在變項的尺度參數小於 tol_scale，或其他正值參數小於 tol 時提醒
jaba_check_boundary <- function(model, fit, tol_scale = 1e-3, tol = 1e-8) {
  nat <- tryCatch(fit$spec$module$transform$to_natural(fit$par), error = \(e) NULL)
  fm <- fit$spec$module$fixed_meta
  if (is.null(nat) || is.null(fm)) return(NULL)
  kinds <- vapply(fm, \(e) as.character(e$kind %||% "identity")[1L], character(1))
  pos <- intersect(names(fm)[kinds == "log"], names(nat))
  hier <- if (inherits(model, "jaba_dsl")) tryCatch(jaba_boundary_terms(model, kinds[pos], any_prior = TRUE)$add, error = \(e) list()) else list()
  # 變異數與精確度換成 SD 再比；精確度的邊界在無限大
  pw <- stats::setNames(vapply(hier, \(t) t$power, numeric(1)), vapply(hier, \(t) t$var, ""))
  hit <- unlist(lapply(pos, \(v) {
    x <- as.numeric(nat[[v]])
    # fix() 固定的元素不是估計值（列出元素時照位置，所以長度相同才對得上）
    if (length(h <- fm[[v]]$held) == length(x)) x[!is.na(h)] <- NA
    k <- if (v %in% names(pw)) pw[[v]] else 1
    low <- which.min(x^k)
    if (x[low]^k < if (v %in% names(pw)) tol_scale else tol) sprintf("%s = %.2g", if (length(x) > 1L) sprintf("%s[%d]", v, low) else v, x[low])
  }))
  if (length(hit)) {
    warning("jaba_fit: MAP estimate at the boundary (", paste(hit, collapse = ", "), "). ",
      "Its prior has positive density at 0; for the scale of an integrated latent variable a boundary-avoiding prior ",
      "(gamma(2, small rate), the default with boundary = TRUE) keeps the mode inside", call. = FALSE)
  }
  hit
}
