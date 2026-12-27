# exp-advb：從 jaba 的 IR 產生新引擎要的模式函數（2026-12-18）。設計與限制見 notes/gen_design.md
#
#   m <- gen_model(model, data)        # model：jaba({...}) 的物件，或已經建好的外層規格（jaba.torch:::gen_plan() 或 gen_program(ir)）
#   m$lj(par, u, dat)、m$prior(par)、m$par、m$data、m$psi、m$d、m$points    # lumos 的函數式模式（見 lumos 的 ?lumos_fit）
#
# 資料的排法（TD240）：補齊加遮罩。每個宣告的觀測列排成 [單位, 最多列數(, 每列的長度)]，節點是另一維，靠廣播對齊成
# [n, S, R]，列的加總是那一維上的遮罩加總。沒有 index_add，沒有依節點平移的索引。
# 不支援的模式回傳長度 0 的 list，原因在 attr(, "why")（R 的 NULL 不能掛屬性）。用 gen_ok() 判斷

gen_integer_dists <- c("dbern", "dbern_logit", "dbern_probit", "dbern_cloglog", "dbern_3pl", "dbin", "dbin_logit", "dbin_probit", "dbin_cloglog",
  "dbetabin", "dcat", "dcatlogit", "dcatlogit_cols", "dcat_sum_one", "dmulti", "dpois", "dpois_log", "dnegbin", "dnegbin_log", "dzipois",
  "dzipois_logit", "dzinb", "dordlogit", "dordprobit", "dordlogit_cols", "dordprobit_cols", "dpcm", "dtppcm", "dpcm_cols", "dtppcm_cols")
gen_stop <- function(...) stop(structure(class = c("gen_refuse", "error", "condition"), list(message = paste0(...), call = NULL)))
gen_refuse <- function(why) structure(list(), why = why, class = "gen_refused")
gen_ok <- function(m) {
  length(m) > 0L && (is.function(m$lj) || (is.list(m$lj) && length(m$lj) > 0L) ||
    (identical(as.integer(m$d), 0L) && is.function(m$prior)))
}

# 式子裡當變數用的名字（$ 後面的欄位名與 pkg::name 不算）
gen_free <- function(e) {
  if (is.name(e)) return(as.character(e))
  if (!is.call(e) && !is.pairlist(e)) return(character())
  if (is.call(e)) {
    h <- e[[1L]]
    if (identical(h, quote(`$`)) || identical(h, quote(`@`))) return(gen_free(e[[2L]]))
    if (identical(h, quote(`::`)) || identical(h, quote(`:::`))) return(character())
  }
  out <- character()
  for (i in seq_along(e)) {
    el <- e[[i]]
    if (!missing(el)) out <- c(out, gen_free(el))
  }
  out
}

# e 裡讀到 vars 的 fns 呼叫（文字）
gen_calls_on <- function(e, fns, vars) {
  if (!is.call(e)) return(character())
  own <- if (is.name(e[[1L]]) && as.character(e[[1L]]) %in% fns && any(gen_free(e) %in% vars)) deparse1(e)
  c(own, unlist(lapply(as.list(e)[-1L], \(x) if (missing(x)) character() else gen_calls_on(x, fns, vars))))
}
# 文字裡的呼叫最後讀到哪些未知數（穿過決定性變數）
gen_roots <- function(txt, ir, unknown) {
  seen <- character()
  todo <- unique(unlist(lapply(txt, \(z) regmatches(z, gregexpr("[A-Za-z.][A-Za-z0-9._]*", z))[[1L]])))
  while (length(todo)) {
    v <- todo[1L]
    todo <- todo[-1L]
    if (v %in% seen) next
    seen <- c(seen, v)
    for (d in ir$decls) if (!identical(d$type, "stoch") && identical(d$target, v)) todo <- c(todo, gen_free(d$rhs))
  }
  intersect(unknown, seen)
}

# 把產生的閉包搬到只裝它用到的變數的小環境（父環境是套件的命名空間）。產生器的框架（root）裡有 IR、長格式資料、
# 各宣告的列對照；閉包若直接留在那個框架裡，存檔的 fit 會把它們全部帶著，求值時也一直佔著記憶體
# （2026-12-20 審查 P0-4）。變數在建立閉包的當下複製（依值）；用到的函數若也在 root 裡，一併搬。
# 搬完以後產生的函數沒有一個指回 root，root 在 gen_build() 結束時就能回收
gen_slim <- function(f, root) {
  top <- parent.env(root)
  inside <- function(e) {
    while (!identical(e, emptyenv()) && !identical(e, top) && !identical(e, globalenv())) {
      if (identical(e, root)) return(TRUE)
      e <- parent.env(e)
    }
    FALSE
  }
  fix <- function(v) {
    if (is.function(v)) return(if (!is.primitive(v) && inside(environment(v))) go(v) else v)
    if (is.list(v) && !is.data.frame(v) && length(v) > 0L) v[] <- lapply(v, fix)
    v
  }
  go <- function(f) {
    src <- environment(f)
    e <- new.env(parent = top)
    for (nm in setdiff(unique(c(gen_free(body(f)), gen_free(formals(f)))), c(names(formals(f)), ""))) {
      s <- src
      repeat {
        if (exists(nm, envir = s, inherits = FALSE)) {
          assign(nm, fix(get(nm, envir = s, inherits = FALSE)), envir = e)
          break
        }
        if (identical(s, root)) break
        s <- parent.env(s)
      }
    }
    environment(f) <- e
    f
  }
  if (is.function(f) && !is.primitive(f) && inside(environment(f))) go(f) else f
}

# 使用者登記的函數（jaba_register(fun = )）用在張量上：一元負號換成 $neg()（見 lumos_lpdf() 的說明）
gen_safe_fn <- function(f) {
  e <- new.env(parent = environment(f))
  assign("-", function(e1, e2) {
    if (!missing(e2)) return(base::`-`(e1, e2))
    if (inherits(e1, "torch_tensor")) e1$neg() else base::`-`(e1)
  }, envir = e)
  environment(f) <- e
  f
}

# 截斷與設限的區間機率支援的分配（界限是每列一個數）
gen_mass_dists <- c("dnorm", "dlnorm", "dlogis", "dexp", "dweib", "dshash")

# outer：外層目標的調整（bayes 時用）。jacobian：目標含未受限尺度的 log|Jacobian|（抽樣與 Laplace 要；MAP 預設不含，
# 和 Stan optimize、PyMC find_MAP 相同，眾數在自然尺度）。extra：function(E) 回傳加到 log 密度的項。drop：這些變數自己的先驗不算
gen_model <- function(model, data = NULL, inits = list(), bayes = FALSE, latent = c("own", "std"), points = NULL,
                           share = TRUE, check = TRUE, coords = NULL, outer = list(), fold_fine = FALSE) {
  latent <- match.arg(latent)
  tryCatch(gen_build(model, data, inits, bayes, latent, points, share, check, coords = coords, outer = outer, fold_fine = fold_fine),
    gen_refuse = \(e) gen_refuse(conditionMessage(e)),
    # jaba.ir 的訊息已經是給使用者看的
    error = \(e) gen_refuse(if (grepl("^jaba", conditionMessage(e))) conditionMessage(e) else paste0("generator error: ", conditionMessage(e))))
}

# 點數：一個 1 以上的整數。grid(nodes = ) 給的是節點的位置，這個引擎自己放節點
gen_check_points <- function(grid, lay, rules, points) {
  if (!is.null(grid)) {
    v <- names(grid)[1L] %||% c(lay$vars$sr, "theta")[1L]
    g <- grid[[1L]]
    whole <- is.numeric(g) && length(g) == 1L && is.finite(g) && g >= 2 && g == round(g)
    n <- if (whole) g else if (is.numeric(g) && length(unique(g)) > 1L) length(unique(g)) else 21L
    gen_stop(sprintf(paste0("`%s |> grid(nodes = )`: this engine places the nodes itself, around the peak of each unit, so it cannot use given nodes. ",
      "Write `|> quadrature(points = %d)` for %d nodes per unit. The package jaba.rtmb takes the positions of the nodes, for example grid(nodes = seq(-6, 6, 0.2))"),
      v, as.integer(n), as.integer(n)))
  }
  ok <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x) && x >= 1 && x == round(x)
  if (!is.null(points) && !ok(points)) gen_stop("`points` must be one whole number of 1 or more, for example points = 21, not ", deparse1(points))
  for (v in names(rules)) {
    p <- rules[[v]]$points
    if (!is.null(p) && !ok(p)) gen_stop(sprintf("`%s |> quadrature(points = %s)`: `points` must be one whole number of 1 or more, for example 21", v, deparse1(p)))
  }
}

# fix() 的變數在模式裡寫的分配。固定的元素在 IR 裡沒有先驗那一列，全部固定時整個變數都沒有
gen_held_dist <- function(dsl, held) {
  out <- list()
  for (s in jaba_statements(dsl)) {
    if (!is.name(s[[2L]]) || !as.character(s[[2L]]) %in% names(held)) next
    d <- jaba_unpipe(s[[3L]])$dist
    if (is.call(d)) out[[as.character(s[[2L]])]] <- d
  }
  out
}

gen_family <- function(d) if (is.call(d)) as.character(d[[1L]])[1L] else ""

# fix() 把參數設成先驗範圍的端點（猜測 0、鑑別度 0）：先驗的 log 密度、log 或 logit 在那裡是無限大。
# slopes：預設的鑑別度先驗（在 log a 上）管的參數。zero_end：先驗的 log 密度在 0 是無限大的變數（gen_zero_end()）
gen_fix_at_end <- function(held, dists, slopes = character(), zero_end = character()) {
  for (v in names(held)) {
    x <- as.numeric(held[[v]]$values)
    beta <- gen_family(dists[[v]]) %in% c("beta", "beta_proportion")
    if (!beta && !v %in% c(slopes, zero_end)) next
    at <- which(!is.na(x) & (x == 0 | beta & x == 1))
    if (!length(at)) next
    k <- dim(held[[v]]$values) %||% length(x)
    nm <- if (length(x) == 1L) v else if (length(k) > 1L) sprintf("%s[%s]", v, apply(arrayInd(at, k), 1L, paste, collapse = ", ")) else sprintf("%s[%d]", v, at)
    nm <- paste0(paste(sprintf("`%s`", utils::head(nm, 3L)), collapse = ", "), if (length(nm) > 3L) ", ...")
    gen_stop(sprintf("fix() sets %s to %s, the end of the range of its prior, and %s. ", nm,
      paste(unique(x[at]), collapse = " and "), if (beta) "beta() does not allow the ends: its log density or its logit is infinite there" else
        if (v %in% slopes) "the default prior of the slopes (slope_prior = \"float\") is a prior of their logs, which are infinite there" else "the log density of the prior is infinite there"),
      if (beta) sprintf("Use a prior that allows the end, `%s ~ uniform(0, 1)`, or ", v) else if (v %in% slopes) "Use slope_prior = \"model\", or " else
        sprintf("Use a prior that allows 0, for example `%s ~ normal(1, 0.5, lower = 0)`, with slope_prior = \"model\", or ", v),
      if (beta && any(x[at] == 1)) "a value inside (0, 1)" else if (length(x) == 1L) sprintf("leave `%s` out of the model", v) else
        sprintf("take the element out of the model: a vector `use` of 0 and 1 in the data and `use[item] * %s[item]` in place of `%s[item]`, without fix()", v, v))
  }
}
# gamma()、weibull() 的形狀不是 1（或是未知數）時，先驗在 0 的密度是 0 或無限大
gen_zero_end <- function(held, dists, data) {
  Filter(function(v) {
    if (!gen_family(dists[[v]]) %in% c("gamma", "weibull") || !any(held[[v]]$values == 0, na.rm = TRUE)) return(FALSE)
    shape <- jaba_dist_arg(dists[[v]], if (gen_family(dists[[v]]) == "gamma") "alpha" else "shape")
    shape <- tryCatch(eval(shape, data, baseenv()), error = \(e) NULL)
    !(is.numeric(shape) && length(shape) > 0L && all(shape == 1))
  }, names(held))
}

# 固定的類別（和其他整數）：加總的程式不看固定值，停下並說明怎麼寫
gen_fix_classes <- function(held, dists) {
  whole <- c("categorical", "bernoulli", "binomial", "poisson", "negative_binomial", "zero_inflated_poisson", "ordered_logistic", "ordered_probit",
    "partial_credit")
  for (v in names(held)) {
    if (!gen_family(dists[[v]]) %in% whole) next
    known <- !anyNA(held[[v]]$values)
    gen_stop(sprintf(paste0("`%s` is a class (or another integer), and fix() on a class is not available in this engine. ", if (known) {
      paste0("All of its values are known: take fix() off, give `%s` in `data`, and write `%s ~ dist(..., observed = TRUE)` without enumerate(). ",
        "The classes then count as data for the class probabilities. Not to count them, leave the statement of `%s` out")
    } else {
      paste0("Take fix() off, give `%s` in `data` with the known values and NA for the unknown ones, and write `%s ~ dist(..., observed = TRUE) |> enumerate()`. ",
        "The known classes then count as data for the class probabilities. Not to count them, write the outcomes with a known class as an observed ",
        "variable of their own, with the class in `data` in place of `%s`")
    }), v, v, v, v))
  }
}

# 固定元素的一行說明（jaba.ir 寫好的 held$note），三個引擎的字相同
# float：用預設鑑別度先驗的斜率。模式裡的先驗沒有用到，固定值算不算資料改變的是 log 斜率的平均
# idle：只有固定的元素讀到的未知數，還在參數裡，但是沒有資料
# by_fix：沒有標記、因為 fix() 而得到的 MAP 預設（jaba_map_outer()）
gen_held_notes <- function(held, lost = character(), float = character(), idle = character(), bayes = FALSE, by_fix = NULL) {
  mean_of <- "the mean of the log slopes (slope_prior = \"float\")"
  for (v in intersect(float, names(held))) {
    h <- held[[v]]
    what <- sprintf("holds %d of the %d elements of `%s`", h$n_fixed, h$n, v)
    held[[v]]$note <- if (isTRUE(h$as_data)) sprintf("fix(as_data = TRUE) %s, and the fixed values count as data for %s", what, mean_of) else
      sprintf("fix() %s, and the fixed values do not count as data for %s. fix(as_data = TRUE) counts them", what, mean_of)
  }
  nm <- function(v) paste(sprintf("`%s`", v), collapse = ", ")
  c(unlist(lapply(held, `[[`, "note"), use.names = FALSE),
    if (length(by_fix)) sprintf("%s with fix() %s the MAP defaults of a variable marked quadrature() or laplace(): %s", nm(by_fix$vars),
      if (length(by_fix$vars) > 1L) "get" else "gets", paste(c(
        if (length(by_fix$boundary)) sprintf("the boundary term for %s (boundary = FALSE leaves it out)", nm(by_fix$boundary)),
        if (length(by_fix$slope)) sprintf("the floating prior for %s (slope_prior = \"model\" uses the prior in the model)", nm(by_fix$slope))),
        collapse = ", ")),
    if (length(idle)) sprintf("only fixed elements depend on %s, so there are no data for %s: %s", paste(sprintf("`%s`", idle), collapse = ", "),
      if (length(idle) > 1L) "them" else "it", if (bayes) "the result is the mode of the prior" else "the result stays near the starting value and means nothing"),
    if (length(lost)) sprintf("%s %s no data and %s not estimated", paste(sprintf("`%s`", lost), collapse = ", "),
      if (length(lost) > 1L) "have" else "has", if (length(lost) > 1L) "are" else "is"))
}

# nobs()、BIC() 的 n，和 jaba.rtmb 的數法相同：有自由潛在變項的單位各算一個，讀到固定的元素、不讀自由潛在變項的觀測
# （能力固定的人的答案）一列算一個。固定值算資料、先驗又有未知數時，每個固定值也算一個。
# 沒有單位層時（n_unit = 0）本來就是一列一個
gen_held_nobs <- function(ir, held, row_unit, n_unit, n_obs, psi, lay, obs_rows) {
  below <- function(rows) seq_along(row_unit) %in% jaba.ir::ir_dependents(ir, unique(rows[!is.na(rows)]), through_stoch = FALSE)
  own <- unlist(lapply(held, \(h) if (length(h$unknown)) h$data_var), use.names = FALSE)
  own <- ir$row_stoch & ir$row_obs & vapply(ir$decls, \(d) d$target %in% own, logical(1))[ir$row_decl]
  if (n_unit == 0L) return(as.integer(n_obs + sum(own)))
  # 固定的外層參數（題目難度）不是潛在變項：整個固定的純量也不是
  lat <- Filter(\(v) if (is.null(f <- held[[v]]$free_var)) held[[v]]$n > 1L else f %in% c(lay$random, lay$sr), names(held))
  # 設限資料的 dinterval 列是 y 的另一種寫法，y 有值時不重複算
  twice <- vapply(ir$decls, \(d) identical(d$dist, "dinterval"), logical(1))[ir$row_decl] & obs_rows
  twice[twice] <- vapply(which(twice), \(g) any(ir$row_obs[jaba.ir::ir_stoch_parents(ir, g)]), logical(1))
  alone <- is.na(row_unit) & (own | obs_rows & !twice & below(unlist(lapply(lat, \(v) ir$def[[v]][which(!is.na(held[[v]]$values))]))))
  if (length(psi)) alone <- alone & !below(unlist(lapply(psi, \(v) ir$def[[v]][ir$layer$idx[[v]]])))
  alone <- sum(alone)
  # 共用的隨機效果把所有單位連成一個時取大的
  one <- length(psi) && unit_labels(ir, c(psi, lay$sr), lay$marginalize)$n_unit == 1L
  as.integer(if (one) max(n_unit, 1L + alone) else n_unit + alone)
}

# ψ 層固定元素的那一格：normal(固定值, 1)。len：整個變數的長度；ψ 疊了 S 組時（E$draw）每一組都要算
gen_held_dummy <- function(v, at, value, len) {
  force(v)
  force(len)
  it <- tl(at)
  x0 <- tt(value)
  const <- 0.5 * length(at) * log(2 * pi)
  function(E) {
    x <- E$psi[[v]]
    S <- as.integer(x$numel() / len)
    if (S > 1L) {
      E$hit <- TRUE
      x <- x$reshape(c(S, len))$index_select(2L, it)
    } else {
      x <- x$index_select(1L, it)
    }
    (x - x0)$pow(2)$sum() * (-0.5) - const * S
  }
}

gen_build <- function(model, data, inits, bayes, latent, points, share, check, coords = NULL, outer = list(), fold_fine = FALSE) {
  root <- environment()
  slim <- function(f) gen_slim(f, root)
  ir_decl_rows <- jaba.ir::ir_decl_rows
  ir_dist_args <- jaba.ir::ir_dist_args

  prog <- if (inherits(model, "jaba_dsl")) {
    gen_plan(model, data, inits = inits, bayes = bayes, coords = coords)
  } else if (is.list(model) && !is.null(model$decls) && !is.null(model$layer)) {
    gen_program(model)
  } else {
    model
  }
  ir <- prog$meta$ir
  if (is.null(ir)) gen_stop("`model` is neither a jaba model nor a compiled program")
  known <- gen_known_funs()
  for (k in seq_along(ir$decls)) {
    e <- ir$decls[[k]]$rhs
    if (!is.call(e)) next
    if (identical(ir$decls[[k]]$type, "stoch")) {
      # 最外面是分配的名稱，不是函數
      for (j in seq_along(e)[-1L]) if (is.call(e[[j]])) e[[j]] <- gen_inline_funs(e[[j]], known)
      gen_check_names(unlist(lapply(as.list(e)[-1L], \(x) setdiff(all.names(x), all.vars(x)))))
    } else {
      gen_check_names(setdiff(all.names(e), all.vars(e)))
      e <- gen_inline_funs(e, known)
    }
    ir$decls[[k]]$rhs <- e
  }
  lay <- ir$layer$vars
  mz <- ir$layer$mz
  # fix() 固定的元素：值是常數，位置在 ir$held。held_all：整個變數都固定
  held <- prog$meta$held %||% list()
  held_at <- ir$held %||% list()
  held_all <- setdiff(names(held_at)[vapply(names(held_at), \(v) length(held_at[[v]]) == length(ir$values[[v]]), logical(1))], unlist(lay))
  held_data <- unlist(lapply(held, `[[`, "data_var"), use.names = FALSE)
  # fix() 不能和 quadrature()、laplace() 寫在一起：有固定元素、又被積掉的變數記下自動選的方法，之後和標記過的變數一樣處理
  held_how <- unlist(lapply(stats::setNames(nm = union(names(held), jaba_fix_vars(model))), \(v) {
    f <- held[[v]]$free_var %||% v
    if (f %in% lay$sr) "quadrature" else if (f %in% lay$random) "laplace"
  }))
  if (length(lay$marginalize) > 0L && is.null(mz)) gen_stop("the enumerated variable has no layout in the IR")
  # 還沒實作的組合要明確擋下（2026-12-20 審查 P0-6）：markov() 需要前向遞迴（不是逐類別的常數陣列），
  # IR 只帶第一組 enumerate() 的版面（其他組會被默默忽略）
  if (isTRUE(mz$is_markov)) {
    z <- mz$z %||% "z"
    gen_stop(sprintf(paste0("`%s ~ markov()` (hidden Markov, latent transition) is not supported here, nor in jaba or jaba.rtmb: it needs the forward ",
      "algorithm. For a few time points write one class variable for each time point, `%s1 ~ categorical(p = p0, dim = N) |> enumerate()`, ",
      "`%s2 ~ categorical(p = P[%s1[id], ], dim = N) |> enumerate()`, and so on (id = 1:N in `data`), with one statement for the data of each time point, ",
      "`y1 ~ dist(mu[%s1[id]], ...)`. jaba::cond_ecm(), jaba::cond_gibbs() and jaba.rtmb::jaba() fit this form; the sum has K^T terms for K classes ",
      "and T time points. This engine takes one class variable: use one class for each path of K^T, see the section on hidden Markov models in ?jaba_fit"),
      z, z, z, z, z))
  }
  if (length(lay$marginalize) > 1L) {
    gen_stop("only one enumerate() variable per model is supported, and this model has ", length(lay$marginalize), " (",
      paste(sprintf("`%s`", lay$marginalize), collapse = ", "), "). Write one class variable with one class for every combination of their values")
  }
  if (!is.null(mz) && latent == "std") gen_stop("latent = \"std\" is not available with enumerated (mixture) variables")
  gen_check_points(prog$meta$sr_grid, ir$layer, prog$meta$rules, points)

  # 有尖角的分配（分位數迴歸、Laplace）碰到積分的變數：眾數可能正好在尖角上，那裡沒有二階導數，
  # 適應式求積與 Laplace 近似都放不了格點
  integrated <- c(lay$random, lay$sr)
  if (length(integrated) > 0L) {
    reads <- integrated
    for (k in ir$order) {
      dk <- ir$decls[[k]]
      hit <- any(all.vars(as.call(c(quote(list), as.list(dk$rhs)))) %in% reads)
      if (!identical(dk$type, "stoch")) {
        if (hit) reads <- c(reads, dk$target)
        next
      }
      if (!(hit || dk$target %in% integrated) || dk$dist != "dald") next
      gen_stop(sprintf(paste0("the density of `%s` has a kink (asymmetric_laplace(), double_exponential()) and depends on a variable that is ",
        "integrated out (%s). Quadrature and the Laplace approximation need a smooth density. Use jaba::cond_gibbs() for this model"),
        dk$target, paste(sprintf("`%s`", integrated), collapse = ", ")))
    }
  }

  # 連續未知數的階梯函數（ifelse(theta > b, ...)、step()）：梯度到處是 0，最佳化看不到它，求積的節點也跨不過跳躍。
  # 有折角的函數（max()、abs()）可以求積，但眾數可能正好在折角上，擬合後要用細格點檢查
  unknown <- c(lay$fixed, integrated)
  steps <- c("==", "!=", "<", ">", "<=", ">=", "equals", "nimEquals", "step", "nimStep", "sign", "floor", "ceiling", "round", "trunc")
  bends <- c("max", "min", "pmax", "pmin", "abs")
  cont <- unknown
  # 給使用者看的式子：去掉 jaba.ir 加上的迴圈索引（theta[person[i]] 寫成 theta[person]）
  short <- function(x) {
    loop <- unique(unlist(lapply(ir$decls, \(d) colnames(d$grid))))
    if (length(loop)) x <- gsub(sprintf("\\[(%s)(, (%s))*\\]", paste(loop, collapse = "|"), paste(loop, collapse = "|")), "", x)
    if (nchar(x) > 80L) paste0(substr(x, 1L, 77L), "...") else x
  }
  # 換不成式子的自己的函數：看它的內容
  own <- setdiff(unique(unlist(lapply(ir$decls, \(d) all.names(d$rhs)))), known)
  own <- own_funs <- Filter(\(f) !is.null(gen_user_fun(f)) && !is.primitive(gen_user_fun(f)), own)
  uses <- function(set) Filter(\(f) any(all.names(body(gen_user_fun(f))) %in% set), own)
  steps <- c(steps, uses(c(steps, "findInterval", "cut", "as.integer", "signif", "%%", "%/%")))
  bends <- c(bends, uses(c(bends, "ifelse", "if")))
  # 決定性變數換成它的定義（只有一個敘述時），整個引數才看得出在門檻兩邊接不接得起來
  defs <- Filter(\(d) !identical(d$type, "stoch"), ir$decls)
  def_name <- vapply(defs, \(d) d$target, "")
  whole <- function(e, depth = 0L) {
    if (depth > 30L) return(e)
    idx <- list()
    v <- if (is.name(e)) as.character(e) else if (is.call(e) && identical(e[[1L]], as.name("[")) && is.name(e[[2L]])) as.character(e[[2L]]) else ""
    if (nzchar(v)) {
      if (is.call(e)) idx <- as.list(e)[-(1:2)]
      if (sum(def_name == v) != 1L) return(e)
      d <- defs[[which(def_name == v)]]
      at <- if (is.call(d$lhs)) as.list(d$lhs)[-(1:2)] else list()
      if (length(at) != length(idx) || !all(vapply(at, is.name, logical(1)))) return(e)
      return(whole(do.call(substitute, list(d$rhs, stats::setNames(idx, vapply(at, as.character, "")))), depth + 1L))
    }
    if (is.call(e)) for (k in seq_along(e)[-1L]) if (!is.null(e[[k]])) e[[k]] <- whole(e[[k]], depth)
    e
  }
  jump_env <- jaba.ir::ir_fun_env()
  for (f in own) assign(f, gen_user_fun(f), envir = jump_env)
  # 有門檻的函數接得起來時只是折角；有折角的函數也可能跳（abs(x) / x）
  jumps_in <- function(dk) {
    parts <- c(ir_dist_args(dk), as.list(dk$rhs)[c("lower_", "upper_")])
    parts <- Filter(\(e) is.call(e) || is.name(e) && nzchar(as.character(e)), parts)
    any(vapply(parts, function(e) {
      e <- whole(e)
      if (!length(gen_calls_on(e, c(steps, bends, "ifelse"), cont))) return(FALSE)
      hit <- gen_has_jump(e, cont, jump_env)
      # if () 對一整個向量算不出來；套在一個元素的張量上會默默固定在某一邊
      if (is.na(hit) && length(o <- intersect(all.names(e), own))) gen_fun_refusal(o[1L])
      is.na(hit) || hit
    }, logical(1)))
  }
  jump_of <- list()
  bend_of <- list()
  bent <- list()
  bent_outer <- character()
  for (k in ir$order) {
    dk <- ir$decls[[k]]
    e <- as.call(c(quote(list), as.list(dk$rhs)))
    if (!identical(dk$type, "stoch")) e <- as.call(list(quote(list), dk$rhs))
    vars <- all.vars(e)
    jumps <- c(gen_calls_on(e, steps, cont), unlist(jump_of[intersect(vars, names(jump_of))]))
    turn <- c(gen_calls_on(e, bends, cont), unlist(bend_of[intersect(vars, names(bend_of))]))
    if (!identical(dk$type, "stoch")) {
      if (any(vars %in% cont)) cont <- c(cont, dk$target)
      if (length(jumps)) jump_of[[dk$target]] <- jumps
      if (length(turn)) bend_of[[dk$target]] <- turn
      next
    }
    if (length(jumps) + length(turn) > 0L && !jumps_in(dk)) {
      turn <- c(turn, jumps)
      jumps <- character()
    } else if (!length(jumps)) {
      jumps <- turn
    }
    if (length(jumps)) {
      w <- gen_roots(jumps, ir, unknown)
      gen_stop(sprintf(paste0("`%s` depends on %s through a jump (%s%s). %s ",
        "Write a steep curve in its place, for example plogis(10 * (x - y)) for x > y, or use jaba::cond_gibbs()"), dk$target,
        paste(sprintf("`%s`", w), collapse = ", "), short(jumps[1L]),
        if (length(turn)) "" else ": a comparison, ifelse(), step() or rounding",
        if (any(w %in% integrated)) "Quadrature, the Laplace approximation and the gradient need a function without jumps." else
          "The gradient is 0 on both sides of a jump, so the optimizer would leave the starting value where it is."))
    }
    if (length(turn)) {
      w <- intersect(gen_roots(turn, ir, unknown), integrated)
      if (length(l <- intersect(w, lay$random))) {
        gen_stop(sprintf(paste0("`%s` depends on `%s` through a function with a bend (%s). The Laplace approximation needs a smooth function. ",
          "Use `|> quadrature()` for `%s` if every unit has its own, or a smooth function, for example log(1 + exp(5 * x)) / 5 for max(x, 0)"),
          dk$target, l[1L], short(turn[1L]), l[1L]))
      }
      if (length(w)) bent[[dk$target]] <- list(vars = w, call = short(turn[1L]))
      own <- unlist(lapply(turn, \(z) if (length(o <- intersect(gen_roots(z, ir, unknown), lay$fixed))) short(z)))
      if (length(own)) bent_outer <- unique(c(bent_outer, own))
    }
  }

  # 積掉的變數只在數線的一段上有值：格點與 Laplace 近似會放到界限外面，算出來的是沒有界限的模式
  for (k in ir$order) {
    dk <- ir$decls[[k]]
    v <- dk$target
    if (!identical(dk$type, "stoch") || !v %in% integrated || !any(!ir$observed[[v]])) next
    how <- if (v %in% lay$random) "laplace()" else "quadrature()"
    cut <- isTRUE(dk$truncated) || identical(dk$dist, "dunif")
    if (!cut && !(v %in% lay$sr && dk$dist %in% c(positive_dists, "dbeta"))) next
    gen_stop(sprintf(paste0("the latent variable `%s` %s, and |> %s needs a latent variable that can take every value. ",
      "Write it as a function of a normal variable, for example `z ~ normal(0, 1)` and `exp(z)` or `plogis(z)` in place of `%s`, ",
      "or use jaba::cond_gibbs()"), v, if (cut) "has a bound (lower, upper, half_normal() or uniform())" else "is positive or a probability", how, v))
  }

  # 沒有觀測、又沒有 enumerate() 的整數變數：引擎會把它當成連續的參數或潛在變項，算出來的不是它的分配
  for (k in ir$order) {
    dk <- ir$decls[[k]]
    v <- dk$target
    if (!identical(dk$type, "stoch") || !v %in% c(lay$fixed, lay$random, lay$sr) || v %in% lay$marginalize) next
    if (!dk$dist %in% gen_integer_dists) next
    count <- grepl("^d(pois|negbin|zip|zinb)", dk$dist)
    gen_stop(sprintf("`%s` is an unknown integer (%s), and this engine treats every unknown as a continuous number. %s", v,
      if (count) "a count" else if (grepl("^dbern", dk$dist)) "0 or 1" else "a category or a number of successes",
      if (count) {
        sprintf(paste0("Sum it out yourself, for example with loglik(), or write the mixture directly: a poisson() count with a gamma() mean ",
          "is negative_binomial(). A count with few possible values can be `%s ~ categorical(p) |> enumerate()`"), v)
      } else {
        sprintf("Write `%s ~ categorical(p) |> enumerate()`, which sums over its values", v)
      }))
  }

  # ---- 檢查觀測反應變項支撐（防二元資料編成 1/2 靜默跑出天價目標） ----
  obs_summary <- list()
  for (k in ir$order) {
    dk <- ir$decls[[k]]
    if (!identical(dk$type, "stoch")) next
    v <- dk$target
    if (!isTRUE(ir$vars[[v]]$data) || v %in% held_data) next
    vals <- as.numeric(ir$values[[v]])
    obs_m <- ir$observed[[v]]
    if (!is.null(obs_m)) vals <- vals[as.logical(obs_m)]
    vals <- vals[!is.na(vals)]
    if (length(vals) == 0L) next
    obs_summary[[v]] <- list(dist = dk$dist, n = length(vals), min = min(vals), max = max(vals))
    if (dk$dist %in% c("dbern", "dbern_logit", "dbern_probit", "dbern_cloglog", "dbern_3pl")) {
      if (any(vals != 0 & vals != 1)) {
        uvals <- sort(unique(vals))
        hint <- if (identical(uvals, c(1, 2))) " (looks like 1/2-coded factor or matrix; subtract 1 to make it 0/1)" else ""
        gen_stop(sprintf("observed response `%s` for bernoulli() has values in [%g, %g] (expected 0/1)%s",
          v, min(vals), max(vals), hint))
      }
    } else if (dk$dist %in% c("dpois", "dpois_log", "dnegbin", "dnegbin_log", "dzipois", "dzipois_logit", "dzinb")) {
      if (any(vals < 0) || any(abs(vals - round(vals)) > 1e-8)) {
        gen_stop(sprintf("observed count response `%s` for %s() must be non-negative integers (got [%g, %g])",
          v, dk$dist, min(vals), max(vals)))
      }
    }
  }

  # ---- 單位：d >= 1（有 quadrature()/vi()/variational() 變數）或 d = 0（純外層、純 laplace()、純離散 enumerate()） ----
  gp <- prog$meta$graph_plan
  if (is.null(gp)) {
    eff_r <- stats::setNames(vector("list", length(c(lay$sr, lay$random, lay$marginalize))), c(lay$sr, lay$random, lay$marginalize))
    for (v in lay$sr) eff_r[[v]] <- list(rule = "quadrature")
    for (v in lay$random) eff_r[[v]] <- list(rule = "laplace")
    for (v in lay$marginalize) eff_r[[v]] <- list(rule = "enumerate")
    gp <- jaba.ir::ir_graph_plan(ir, rules = eff_r, prior = if (isTRUE(prog$bayes)) "map" else "ml")
  }
  bf_folds <- list()
  bf_et <- gp$elim_tree
  make_bf_leaf <- function(gen_v, sp_v, person_vec, n_person_v, n_units_v, decls_v) {
    ks_sp <- unique(ir$row_decl[jaba.ir::ir_var_rows(ir, sp_v)])
    ks_sp <- ks_sp[vapply(ks_sp, \(k) identical(ir$decls[[k]]$type, "stoch"), logical(1))]
    if (length(ks_sp) != 1L) return(NULL)
    g_sp1 <- ir_decl_rows(ir, ks_sp[1L])[1L]
    mu_sp <- jaba.ir::ir_row_param(ir, g_sp1, "mean")
    sd_sp <- jaba.ir::ir_row_param(ir, g_sp1, "sd")
    if (!is.finite(mu_sp) || !is.finite(sd_sp) || sd_sp <= 0) return(NULL)
    q_sp <- as.integer(gp$rules[[sp_v]]$points %||% points %||% 10L)
    # fold_fine：求積檢查用，特定因素的固定節點加到兩倍多（固定節點加 2 點看不出誤差）
    if (fold_fine) q_sp <- 2L * q_sp + 1L
    gh_sp <- lumos::lumos_ghq_1d(q_sp)
    b_slot <- stats::ave(seq_along(person_vec), person_vec, FUN = seq_along)
    list(gen = gen_v, spec = sp_v, person = person_vec,
      n_person = n_person_v, n_units = n_units_v, decls = decls_v,
      spec_decl = ks_sp, nodes = mu_sp + sd_sp * gh_sp$nodes, log_w = gh_sp$log_weights,
      q = q_sp, b_slot = as.integer(b_slot), B_max = as.integer(max(b_slot)))
  }
  if (identical(bf_et$kind, "bifactor") && is.null(mz) && identical(latent, "own") &&
      all(c(bf_et$gen, bf_et$spec) %in% lay$sr) &&
      !identical(gp$rules[[bf_et$spec]]$rule, "vi") &&
      identical(as.integer(ir$layer$idx[[bf_et$gen]]), seq_len(bf_et$n_person)) &&
      identical(as.integer(ir$layer$idx[[bf_et$spec]]), seq_len(bf_et$n_units))) {
    lf1 <- make_bf_leaf(bf_et$gen, bf_et$spec, bf_et$person, bf_et$n_person, bf_et$n_units, bf_et$decls)
    if (!is.null(lf1)) bf_folds <- list(lf1)
  } else if (identical(bf_et$kind, "bifactor_multi") && is.null(mz) && identical(latent, "own") &&
      all(c(bf_et$gen, bf_et$specs) %in% lay$sr) &&
      all(!vapply(bf_et$specs, \(sv) identical(gp$rules[[sv]]$rule, "vi"), logical(1))) &&
      identical(as.integer(ir$layer$idx[[bf_et$gen]]), seq_len(bf_et$n_person))) {
    lfl <- lapply(bf_et$specs, function(sv) {
      lv <- bf_et$leaves[[sv]]
      if (!identical(as.integer(ir$layer$idx[[sv]]), seq_len(lv$n_units))) return(NULL)
      make_bf_leaf(bf_et$gen, sv, lv$person, bf_et$n_person, lv$n_units, lv$decls)
    })
    if (all(!vapply(lfl, is.null, logical(1)))) bf_folds <- lfl
  }
  bf_fold <- if (length(bf_folds) > 0L) bf_folds[[1L]] else NULL
  sr_core <- if (length(bf_folds) > 0L) bf_folds[[1L]]$gen else lay$sr
  has_sr <- length(sr_core) > 0L
  uc <- prog$meta$unit_cache %||% new.env(parent = emptyenv())
  ul <- NULL
  ru <- list(lat_rows = integer(0))
  child <- NULL
  lat_unit <- list()
  lat_k <- list()
  unit_pad <- NULL
  unit_held <- NULL
  if (has_sr) {
    ul <- if (is.null(bf_fold)) uc$ul else NULL
    ul <- ul %||% unit_labels(ir, sr_core, if (!is.null(mz)) mz$z else character(), ir$layer$idx[sr_core])
    n_unit <- ul$n_unit
    if (anyNA(ul$elem_unit)) gen_stop("some elements of the quadrature() variable have no distribution")
    cnt <- tabulate(ul$elem_unit, nbins = n_unit)
    d_u <- as.integer(max(cnt))
    # 有些單位的一部分元素由 fix() 固定：缺的維度補標準常態，積分是 1，不改變概似
    if (any(cnt != d_u) && !length(intersect(sr_core, names(held_at)))) gen_stop("units have different numbers of latent elements")
    if (any(cnt != d_u)) unit_pad <- (matrix(cnt, n_unit, d_u) < matrix(seq_len(d_u), n_unit, d_u, byrow = TRUE)) + 0
    if (d_u > 6L) {
      # 常見的原因：交叉設計的兩個潛在變項（人與評分者）都放在單位層，資料拆不成彼此獨立的單位，全部併成一個
      why <- if (length(sr_core) > 1L && n_unit < length(ul$elem_unit) / 6) {
        vi_here <- intersect(sr_core, names(Filter(\(r) identical(r$rule, "vi"), prog$meta$tr$rules %||% list())))
        paste0(". ", paste(sr_core, collapse = ", "), " do not split into independent units: an observation reads elements of ",
          "more than one of them, so they merge into ", n_unit, " unit", if (n_unit == 1L) "" else "s",
          ". Keep the variable of each unit (for example the persons) as `|> quadrature()` and mark the shared one ",
          "(raters, items) with `|> variational()` (collapsed variational inference) or `|> laplace()`",
          if (length(vi_here) > 1L) paste0("; `|> variational()` on all of ", paste(vi_here, collapse = ", "), " asks for one unit-level variational family over all of them") else "")
      } else ""
      gen_stop("a unit has ", d_u, " latent dimensions (quadrature supports at most 6)", why)
    }
    k_of <- stats::ave(seq_along(ul$elem_unit), ul$elem_unit, FUN = seq_along)
    off <- 0L
    for (v in sr_core) {
      idx <- as.integer(ir$layer$idx[[v]])
      mu <- rep(NA_integer_, length(ir$values[[v]]))
      mk <- mu
      mu[idx] <- ul$elem_unit[off + seq_along(idx)]
      mk[idx] <- k_of[off + seq_along(idx)]
      lat_unit[[v]] <- mu
      lat_k[[v]] <- mk
      off <- off + length(idx)
    }
    # 固定的元素不在任何單位的 u 裡：記住每個位置是哪個單位的哪一維，結果照變數的位置排
    # 有 tie() 時積分的是 <name>_free：照 tie() 的對應放回原來的變數
    place <- lapply(stats::setNames(sr_core, sr_core), \(v) {
      ti <- Filter(\(t) identical(t$free_var, v), (prog$meta$tr$tie %||% list())[names(held)])
      if (!length(ti)) return(list(dims = ir$vars[[v]]$dims %||% length(ir$values[[v]]), at = seq_along(ir$values[[v]]), value = as.numeric(ir$values[[v]])))
      h <- held[[names(ti)]]$values
      list(dims = dim(h) %||% length(h), at = as.integer(ti[[1L]]$map), value = as.numeric(h))
    })
    tied <- any(vapply(sr_core, \(v) length(place[[v]]$at) != length(ir$values[[v]]), logical(1)))
    n_row <- unique(vapply(place, \(p) as.integer(p$dims)[1L], integer(1)))
    if ((tied || length(intersect(sr_core, names(held_at)))) && length(n_row) == 1L) {
      by_row <- function(x) do.call(cbind, lapply(sr_core, \(v) matrix(x(v), n_row)))
      free <- by_row(\(v) !is.na(lat_unit[[v]][place[[v]]$at]))
      unit_held <- list(value = by_row(\(v) place[[v]]$value), free = free,
        cell = cbind(by_row(\(v) lat_unit[[v]][place[[v]]$at])[free], by_row(\(v) lat_k[[v]][place[[v]]$at])[free]))
      unit_held$value[free] <- NA
    }
    ru <- (if (is.null(bf_fold)) uc$ru_init else NULL) %||% ir_lat_row_units(ir, sr_core, ul)
    row_unit <- ru$row_unit
    child <- jaba.ir::ir_adjacency(ir, "down")
    # fix() 固定的元素沒有單位：從它們出發會把讀到它們的列蓋成 NA（一列可以同時讀到自由的與固定的元素）
    frontier <- ru$lat_rows[!is.na(row_unit[ru$lat_rows])]
    while (length(frontier) > 0L) {
      to <- unlist(child[frontier], use.names = FALSE)
      from <- rep(frontier, lengths(child[frontier]))
      new <- is.na(row_unit[to])
      if (any(new)) {
        row_unit[to[new]] <- row_unit[from[new]]
        frontier <- unique(to[new])
      } else {
        frontier <- integer(0)
      }
    }
    if (length(bf_folds) > 0L) {
      for (fi in seq_along(bf_folds)) {
        lf <- bf_folds[[fi]]
        sp_rows <- as.integer(ir$def[[lf$spec]])
        row_spec <- rep(NA_integer_, jaba.ir::ir_n_rows(ir))
        row_spec[sp_rows] <- seq_along(sp_rows)
        fr_sp <- sp_rows[!is.na(sp_rows)]
        while (length(fr_sp) > 0L) {
          to <- unlist(child[fr_sp], use.names = FALSE)
          from <- rep(fr_sp, lengths(child[fr_sp]))
          new <- is.na(row_spec[to])
          if (any(new)) {
            row_spec[to[new]] <- row_spec[from[new]]
            fr_sp <- unique(to[new][!ir$row_stoch[to[new]]])
          } else {
            fr_sp <- integer(0)
          }
        }
        bf_folds[[fi]]$row_spec <- row_spec
      }
      bf_fold <- bf_folds[[1L]]
    }
    if (!is.null(mz)) {
      add <- is.na(row_unit) & !is.na(mz$label)
      row_unit[add] <- mz$label[add]
    }
    in_sr <- !is.na(row_unit)
    block_k <- ir$order[ir$order %in% unique(ir$row_decl[in_sr])]
    skip_k <- c(if (!is.null(mz)) mz$z_decl, unlist(lapply(bf_folds, `[[`, "spec_decl"), use.names = FALSE))
    outer_k <- if (length(skip_k) == 0L) outer_plan(ir, block_k, in_sr) else outer_plan(ir, setdiff(block_k, skip_k), in_sr, skip = skip_k)
  } else if (!is.null(mz)) {
    # d = 0 純離散潛在類別（LCA / DCM）
    d_u <- 0L
    row_unit <- mz$label
    if (all(is.na(row_unit))) gen_stop("the enumerated variable has no unit labels")
    n_unit <- as.integer(max(row_unit, na.rm = TRUE))
    in_sr <- !is.na(row_unit)
    block_k <- ir$order[ir$order %in% unique(ir$row_decl[in_sr])]
    outer_k <- outer_plan(ir, setdiff(block_k, mz$z_decl), in_sr, skip = mz$z_decl)
  } else {
    # d = 0 純外層 MLE/MAP 或純 laplace()
    d_u <- 0L
    n_unit <- 0L
    row_unit <- rep(NA_integer_, length(ir$row_decl))
    in_sr <- rep(FALSE, length(ir$row_decl))
    block_k <- integer(0)
    outer_k <- outer_plan(ir, integer(0), in_sr)
  }

  # ---- 參數：外層用 jaba.torch 的未受限尺度（prog$unpack），ψ 層是變數本身（行優先攤平） ----
  fx <- unique(names(prog$par))
  if (!identical(names(prog$par), rep(fx, times = as.integer(table(factor(names(prog$par), levels = fx)))))) {
    gen_stop("the outer parameter vector is not grouped by variable")
  }
  psi <- lay$random %||% character()
  if (length(held) && !length(fx) && !length(psi)) {
    gen_stop("nothing is left to estimate: fix() holds all values of ", paste(sprintf("`%s`", held_all), collapse = ", "), ". ",
      gen_held_notes(list(), prog$meta$held_lost))
  }
  for (v in psi) {
    if (!setequal(c(ir$layer$idx[[v]], held_at[[v]]), seq_along(ir$values[[v]]))) {
      gen_stop("laplace() variable `", v, "` is only partly estimated")
    }
  }
  # ψ 層的向量保留固定的元素（名稱與形狀照整個變數）。模式讀到的是常數；向量裡的那一格給 normal(固定值, 1)，
  # 眾數是固定值，積分是 1，也不和別的元素相關，所以不改變概似與其他元素的 Hessian
  psi_held <- Filter(\(h) length(h$at) > 0L, lapply(stats::setNames(psi, psi), \(v) {
    at <- as.integer(held_at[[v]])
    list(v = v, at = at, value = as.numeric(ir$values[[v]])[at])
  }))
  # abs(b) 在 b = 0 的梯度是 0，從 0 出發不會動：在折角函數裡的參數從 0 旁邊出發
  bend_vars <- gen_roots(bent_outer, ir, lay$fixed)
  par0 <- c(lapply(stats::setNames(fx, fx), \(v) {
      x <- unname(prog$par[names(prog$par) == v])
      if (v %in% bend_vars) x[x == 0 & prog$upper[names(prog$par) == v] > 0.1] <- 0.1
      tt(x)
    }),
    lapply(stats::setNames(psi, psi), \(v) {
      x <- as.numeric(ir$values[[v]])
      x[is.na(x)] <- psi_start(ir, v)
      tt(x)
    }))
  # 逐元素的密度與函數：lumos 的表（可錄製，換一組人數或節點數重播仍然正確）
  row_dists <- lumos::lumos_lpdf()
  links <- lumos::lumos_links()
  lndtr <- lumos::t_log_ndtr
  log1mexp <- lumos::td_log1mexp
  none <- torch::torch_zeros(0L, dtype = dt64())
  zero_t <- tt(0)
  dims_map <- stats::setNames(lapply(names(ir$vars), \(v) as.integer(ir$vars[[v]]$dims %||% length(ir$values[[v]]))), names(ir$vars))
  dims_of <- function(v) dims_map[[v]]
  unpack_fn <- prog$unpack

  # ---- 靜態（只含資料、常數、迴圈索引）的式子在 R 裡逐列算好 ----
  is_data <- vapply(ir$vars, \(x) isTRUE(x$data), logical(1))
  layered <- c(lay$fixed, lay$random, lay$sr)
  dyn_names <- setdiff(union(names(ir$vars)[!is_data], layered), held_all)
  # 列舉變數與 bifactor 單位內一維折疊的特定因素在各節點／各類別下是已知常數：當成靜態的
  if (!is.null(mz)) dyn_names <- setdiff(dyn_names, mz$z)
  if (length(bf_folds) > 0L) dyn_names <- setdiff(dyn_names, vapply(bf_folds, `[[`, character(1), "spec"))
  determ_names <- unique(unlist(lapply(ir$decls, \(dd) if (identical(dd$type, "determ")) dd$target)))
  fun_env <- jaba.ir::ir_fun_env()
  assign("[", jaba.ir::ir_elementwise_bracket, envir = fun_env)
  for (f in own_funs) assign(f, gen_user_fun(f), envir = fun_env)
  sv <- ir$inputs
  for (nm in setdiff(c(names(ir$vars)[is_data], held_all), names(sv))) sv[[nm]] <- ir$values[[nm]]
  static_env <- list2env(sv, parent = fun_env)
  # 沒有迴圈索引的式子（S[1:2, 1:2]）照 R 原本的索引取整塊；有迴圈索引的用逐列配對的索引
  base_env <- new.env(parent = static_env)
  assign("[", base::`[`, envir = base_env)
  const_env <- list2env(ir$inputs, parent = baseenv())
  store <- new.env(parent = emptyenv())
  store$data <- list()
  add_data <- function(arr) {
    for (nm in names(store$data)) if (identical(store$data[[nm]], arr)) return(nm)
    nm <- paste0("x", length(store$data) + 1L)
    store$data[[nm]] <- arr
    nm
  }

  # 一個宣告的列：依單位排好，pos 是單位內的第幾列
  make_ctx <- function(k, keep) {
    dk <- ir$decls[[k]]
    rows <- ir_decl_rows(ir, k)
    act <- which(keep[rows])
    if (length(act) == 0L) return(NULL)
    unit <- row_unit[rows[act]]
    if (anyNA(unit)) gen_stop("a row of `", dk$target, "` has no unit")
    o <- order(unit)
    act <- act[o]
    unit <- unit[o]
    grid <- dk$grid[act, , drop = FALSE]
    per <- tabulate(unit, nbins = n_unit)
    b_idx <- NULL
    B_max <- NULL
    if (length(bf_folds) > 0L) {
      for (lf in bf_folds) {
        if (k %in% lf$decls) {
          sp_el <- lf$row_spec[rows[act]]
          if (anyNA(sp_el)) gen_stop("a bifactor row of `", dk$target, "` has no specific factor element")
          b_idx <- lf$b_slot[sp_el]
          B_max <- lf$B_max
          break
        }
      }
    }
    ctx_env(list(n = length(act), unit = unit, pos = stats::ave(seq_along(unit), unit, FUN = seq_along), R = max(per), full = all(per == max(per)),
      per = per, nu = n_unit, outer = FALSE, b_idx = b_idx, B_max = B_max,
      sub = stats::setNames(lapply(seq_len(ncol(grid)), \(j) as.integer(grid[, j])), colnames(grid))))
  }
  # 外層（不屬於任何單位）的敘述：全部的列當成一個單位，沒有節點維度。同一套編譯器，節點的形狀是 [1, 1, 列(, C)]
  outer_ctx <- function(k, keep) {
    dk <- ir$decls[[k]]
    act <- which(keep[ir_decl_rows(ir, k)])
    if (length(act) == 0L) return(NULL)
    grid <- dk$grid[act, , drop = FALSE]
    n <- length(act)
    ctx_env(list(n = n, unit = rep(1L, n), pos = seq_len(n), R = n, full = TRUE, per = n, nu = 1L, outer = TRUE,
      sub = stats::setNames(lapply(seq_len(ncol(grid)), \(j) as.integer(grid[, j])), colnames(grid))))
  }
  # 補齊：val 是 [列, C] 的矩陣，回傳 [單位, R, C]。補的格子抄同一單位的第一列（沒有列的單位抄第一列），值有限，之後被遮罩乘掉
  pad <- function(ctx, val) {
    val <- as.matrix(val)
    if (ctx$outer) return(array(val, c(1L, nrow(val), ncol(val))))
    n_unit <- ctx$nu
    first <- match(seq_len(n_unit), ctx$unit)
    first[is.na(first)] <- 1L
    out <- array(val[rep(first, times = ctx$R), , drop = FALSE], c(n_unit, ctx$R, ncol(val)))
    cc <- ncol(val)
    out[cbind(rep(ctx$unit, cc), rep(ctx$pos, cc), rep(seq_len(cc), each = ctx$n))] <- val
    out
  }
  same_units <- function(ctx, arr) {
    if (ctx$outer) return(TRUE)
    if (!share || !ctx$full) return(FALSE)
    m <- matrix(arr, ctx$nu)
    all(m == m[rep(1L, ctx$nu), , drop = FALSE])
  }
  # 節點：f(E) 回傳張量。rowd：有 [n 或 1, S 或 1, R] 這三維。vec：最後多一維 C。u：含潛在變項。num：靜態的值（[列] 或 [列, C]）
  # cdim：vec 時每列的長度 C（知道的話）
  node <- function(f, rowd, vec, u = FALSE, mat = FALSE, num = NULL, cnum = NULL, cdim = NULL) {
    list(f = slim(f), rowd = rowd, vec = vec, u = u, mat = mat, num = num, cnum = cnum, cdim = cdim)
  }
  # 靜態值變成節點：全部相同 → 常數；各單位相同 → [1, 1, R(, C)] 的常數；否則是資料 [n, R(, C)]
  num_node <- function(ctx, val, vec) {
    val <- as.matrix(val)
    if (anyNA(val)) gen_stop("data used by the rows of a unit contain NA")
    if (all(val == val[rep(1L, nrow(val)), , drop = FALSE])) {
      t <- tt(as.numeric(val[1L, ]))
      return(node(\(E) t, FALSE, vec, num = val, cnum = as.numeric(val[1L, ]), cdim = if (vec) ncol(val)))
    }
    arr <- pad(ctx, val)
    if (!vec) dim(arr) <- dim(arr)[1:2]
    if (same_units(ctx, arr)) {
      t <- tt(if (vec) arr[1L, , , drop = FALSE] else arr[1L, , drop = FALSE])$unsqueeze(2L)
      return(node(\(E) t, TRUE, vec, num = val, cdim = if (vec) ncol(val)))
    }
    key <- add_data(arr)
    node(\(E) E$dat[[key]]$unsqueeze(2L), TRUE, vec, num = val, cdim = if (vec) ncol(val))
  }
  static_node <- function(e, ctx) {
    val <- static_val(e, ctx)
    if (is.list(val)) return(val)
    num_node(ctx, val, ncol(val) > 1L)
  }
  static_val <- function(e, ctx) {
    lv <- intersect(all.vars(e), names(ctx$sub))
    val <- tryCatch({
      if (length(lv) == 0L) {
        v <- eval(e, base_env)
        if (is.matrix(v) && all(dim(v) > 1L)) return(local({
          t <- tt(unclass(v) + 0)
          node(\(E) t, FALSE, FALSE, mat = TRUE)
        }))
        matrix(as.numeric(v), 1L)
      } else {
        v <- row_values(e, ctx$sub, ctx$n, base_env)
        if (is.null(v)) {
          rows <- lapply(seq_len(ctx$n), \(i) as.numeric(eval(e, lapply(ctx$sub, `[`, i), base_env)))
          if (length(unique(lengths(rows))) != 1L) stop("rows of different lengths")
          v <- do.call(rbind, rows)
        }
        if (is.matrix(v)) v else matrix(v, ctx$n)
      }
    }, error = \(err) gen_stop("cannot evaluate `", paste(deparse(e), collapse = ""), "` from the data: ", conditionMessage(err)))
    val
  }
  is_static <- function(e) !any(all.vars(e) %in% dyn_names)

  # 兩個以上的節點對齊：有一個帶 C 時，每列一個純量的那些在最後補一維
  nary <- function(fun, nodes, names = NULL) {
    fun <- slim(fun)
    is_mat <- vapply(nodes, \(x) isTRUE(x$mat), logical(1))
    if (any(is_mat)) {
      # 矩陣只和矩陣或一個數逐元素運算，結果還是矩陣
      if (any(vapply(nodes[!is_mat], \(x) x$rowd || x$vec, logical(1)))) gen_stop("a matrix-valued expression is used elementwise")
      fm <- lapply(nodes, `[[`, "f")
      return(node(function(E) {
        a <- lapply(fm, \(f) f(E))
        if (!is.null(names)) names(a) <- names
        do.call(fun, a)
      }, FALSE, FALSE, any(vapply(nodes, `[[`, logical(1), "u")), mat = TRUE))
    }
    vec <- any(vapply(nodes, `[[`, logical(1), "vec"))
    up <- vapply(nodes, \(x) vec && x$rowd && !x$vec, logical(1))
    fs <- lapply(nodes, `[[`, "f")
    node(function(E) {
      a <- lapply(seq_along(fs), \(i) if (up[i]) fs[[i]](E)$unsqueeze(-1L) else fs[[i]](E))
      if (!is.null(names)) names(a) <- names
      do.call(fun, a)
    }, any(vapply(nodes, `[[`, logical(1), "rowd")), vec, any(vapply(nodes, `[[`, logical(1), "u")),
      cdim = unlist(lapply(nodes, \(x) if (x$vec) x$cdim))[1L])
  }
  reduce_last <- function(x, fun) {
    f <- x$f
    if (isTRUE(x$mat)) return(node(\(E) fun(f(E)$reshape(-1L), FALSE), FALSE, FALSE, x$u))
    if (!x$vec) return(x)
    rowd <- x$rowd
    node(\(E) fun(f(E), rowd), rowd, FALSE, x$u)
  }
  stack_nodes <- function(nodes) {
    if (any(vapply(nodes, \(x) x$vec || isTRUE(x$mat), logical(1)))) gen_stop("vector-valued arguments where scalars are expected")
    fs <- lapply(nodes, `[[`, "f")
    node(\(E) torch::torch_stack(torch::torch_broadcast_tensors(lapply(fs, \(f) f(E))), dim = -1L),
      any(vapply(nodes, `[[`, logical(1), "rowd")), TRUE, any(vapply(nodes, `[[`, logical(1), "u")), cdim = length(nodes))
  }

  # 一個索引式在各列的元素（行優先的線性位置）：[列或 1, C]
  elems <- function(v, idx, ctx) {
    dims <- dims_of(v)
    if (length(idx) == 0L) {
      n_el <- prod(dims)
      return(list(mat = matrix(seq_len(n_el), 1L), ns = if (n_el == 1L) 0L else length(dims), sd = dims))
    }
    if (length(idx) == 1L && length(dims) > 1L) dims <- prod(dims)
    if (length(idx) != length(dims)) gen_stop("`", v, "` is indexed with the wrong number of subscripts")
    ax <- lapply(seq_along(idx), function(a) {
      ix <- idx[[a]]
      if (is.symbol(ix) && !nzchar(as.character(ix))) return(list(slice = seq_len(dims[a])))
      if (!is_static(ix)) gen_stop("the index of `", v, "` depends on a parameter or latent variable")
      s <- static_val(ix, ctx)
      if (is.list(s)) gen_stop("the index of `", v, "` is a matrix")
      if (anyNA(s)) gen_stop("an index of `", v, "` is NA")
      if (ncol(s) > 1L) {
        if (nrow(unique(s)) > 1L) gen_stop("the index range of `", v, "` changes from row to row")
        return(list(slice = as.integer(s[1L, ])))
      }
      list(row = as.integer(s[, 1L]))
    })
    n_r <- max(1L, vapply(ax, \(a) if (is.null(a$row)) 1L else length(a$row), integer(1)))
    stride <- c(1L, cumprod(dims[-length(dims)]))
    base <- rep(1L, n_r)
    for (a in seq_along(ax)) if (!is.null(ax[[a]]$row)) base <- base + (ax[[a]]$row - 1L) * stride[a]
    off <- 0L
    sd <- integer(0)
    for (a in seq_along(ax)) {
      if (!is.null(ax[[a]]$slice)) {
        s <- (ax[[a]]$slice - 1L) * stride[a]
        off <- as.integer(outer(off, s, `+`))
        sd <- c(sd, length(s))
      }
    }
    mat <- outer(base, off, `+`)
    if (anyNA(mat) || any(mat < 1L) || any(mat > prod(dims_of(v)))) gen_stop("an index of `", v, "` is out of range")
    list(mat = mat, ns = length(sd), sd = sd)
  }
  full_rows <- function(el, ctx) if (nrow(el$mat) == ctx$n) el$mat else el$mat[rep(1L, ctx$n), , drop = FALSE]

  # 外層的變數（固定參數、ψ、不含潛在變項的決定性變數）：從每次求值建好的環境裡取元素
  read_outer <- function(v, el, ctx) {
    vec <- el$ns >= 1L
    # ψ 疊起來求值（lumos 的 CVI）：par 裡的 ψ 是 S 組抽樣點接在一起，E$draw [單位, 1] 是每個單位用第幾組（從 0 起算）。
    # 讀的位置加上 組別 × 長度；沒有疊時 E$draw 是 NULL，走下面原本的寫法
    is_psi <- v %in% psi
    len <- prod(dims_of(v))
    stacked <- function(E, ix, shp) {
      E$hit <- TRUE
      ix <- ix + E$draw * len
      lumos::lumos_index_select(E$flat(v), 1L, ix$reshape(-1L))$reshape(c(-1L, 1L, shp))
    }
    with_stack <- function(plain, ix_of, shp) {
      if (!is_psi) return(plain)
      function(E) {
        if (is.null(E$draw)) {
          if (E$flat(v)$numel() != len) stop("jaba.torch: `", v, "` enters a derived quantity; its draws cannot be stacked", call. = FALSE)
          return(plain(E))
        }
        if (is.null(shp)) stop("jaba.torch: `", v, "` is read as a matrix; its draws cannot be stacked", call. = FALSE)
        stacked(E, ix_of(E), shp)
      }
    }
    if (nrow(unique(el$mat)) == 1L) {
      ic <- as.integer(el$mat[1L, ])
      whole <- identical(ic, seq_len(prod(dims_of(v))))
      it <- tl(ic)
      itd <- tt(matrix(as.numeric(ic), 1L))
      if (el$ns == 2L) {
        k1 <- el$sd[1L]
        k2 <- el$sd[2L]
        return(node(with_stack(\(E) E$flat(v)$index_select(1L, it)$reshape(c(k2, k1))$t(), NULL, NULL), FALSE, FALSE, mat = TRUE))
      }
      if (el$ns > 2L) gen_stop("`", v, "` is read as an array with more than two dimensions")
      return(node(with_stack(\(E) if (whole) E$flat(v) else E$flat(v)$index_select(1L, it), \(E) itd,
        if (vec) c(1L, length(ic)) else 1L), FALSE, vec))
    }
    if (el$ns > 1L) gen_stop("`", v, "` is read as a matrix that changes from row to row")
    arr <- pad(ctx, full_rows(el, ctx))
    if (same_units(ctx, arr)) {
      io <- aperm(arr[1L, , , drop = FALSE], c(3L, 2L, 1L))
      it <- tl(io)
      itd <- tt(matrix(as.numeric(io), 1L))
      shp <- if (vec) c(1L, 1L, ctx$R, dim(arr)[3L]) else c(1L, 1L, ctx$R)
      return(node(with_stack(\(E) E$flat(v)$index_select(1L, it)$reshape(shp), \(E) itd, shp[-(1:2)]), TRUE, vec))
    }
    # 各單位不同：索引是資料，用 lumos_index_select() 直接取元素（索引從 1 起算，值不回到 R，所以錄得進 tape）。
    # R torch 的 index_select 會在 R 端讀索引的值，錄不起來，以前改用 n×R×J 的 one-hot 乘法（題庫大時慢 3 到 12 倍，TE E12）
    if (!vec) dim(arr) <- dim(arr)[1:2]
    key <- add_data(arr + 0)
    rest <- dim(arr)[-1L]
    node(with_stack(function(E) {
      ix <- E$dat[[key]]
      # 形狀跟著輸入走（view_as），不在 R 端讀：區塊大小不同時重播也對
      sel <- if (lumos::lumos_ad_available()) lumos::lumos_index_select(E$flat(v), 1L, ix$reshape(-1L)) else E$flat(v)$index_select(1L, ix$reshape(-1L)$to(dtype = torch::torch_long()))
      sel$view_as(ix)$unsqueeze(2L)
    }, \(E) E$dat[[key]]$reshape(c(-1L, prod(rest))), rest), TRUE, vec)
  }
  # 潛在變項：E$th 是 [n, S, d]，一列讀到的是自己單位的第 k 個元素
  read_latent <- function(v, el, ctx) {
    mat <- full_rows(el, ctx)
    un <- lat_unit[[v]][mat]
    kk <- matrix(lat_k[[v]][mat], nrow(mat))
    # ifelse() 沒選到的列：值不用，讀自己單位的元素就好
    if (!is.null(ctx$use)) un <- ifelse(rep(ctx$use, length.out = length(un)), un, rep(ctx$unit, length.out = length(un)))
    # 同一個單位裡讀到 fix() 固定的元素：那一格是資料
    fixed_here <- is.na(un) & matrix(mat %in% held_at[[v]], nrow(mat))
    if (any(fixed_here) && el$ns <= 1L) {
      known <- matrix(0, nrow(mat), ncol(mat))
      known[fixed_here] <- as.numeric(ir$values[[v]])[mat[fixed_here]]
      kn <- num_node(ctx, known, el$ns == 1L)
      if (all(fixed_here)) return(kn)
      un[fixed_here] <- matrix(ctx$unit, nrow(mat), ncol(mat))[fixed_here]
      kk[fixed_here] <- 0L
    } else {
      kn <- NULL
    }
    if (anyNA(un)) gen_stop("a row reads an element of `", v, "` that is not estimated")
    if (any(un != ctx$unit)) gen_stop("a row reads `", v, "` of another unit")
    if (el$ns > 1L) gen_stop("`", v, "` is read as a matrix")
    if (!is.null(kn)) {
      cc <- ncol(kk)
      oh <- array(0, c(ctx$n, cc, d_u))
      on <- which(kk > 0L, arr.ind = TRUE)
      oh[cbind(on, kk[on])] <- 1
      arr <- pad(ctx, matrix(oh, ctx$n))
      dim(arr) <- c(n_unit, ctx$R, cc, d_u)
      key <- add_data(arr)
      one <- el$ns == 0L
      free <- node(function(E) {
        x <- (E$th$unsqueeze(3L)$unsqueeze(4L) * E$dat[[key]]$unsqueeze(2L))$sum(5L)
        if (one) x$squeeze(4L) else x
      }, TRUE, !one, u = TRUE, cdim = if (!one) cc)
      return(nary(\(a, b) a + b, list(free, kn)))
    }
    if (el$ns == 0L) {
      if (d_u == 1L) return(node(\(E) E$th, TRUE, FALSE, u = TRUE))
      k1 <- kk[1L, 1L]
      if (all(kk == k1)) return(node(\(E) E$th$narrow(3L, k1, 1L), TRUE, FALSE, u = TRUE))
      oh <- matrix(0, ctx$n, d_u)
      oh[cbind(seq_len(ctx$n), kk[, 1L])] <- 1
      arr <- aperm(pad(ctx, oh), c(1L, 3L, 2L))
      if (same_units(ctx, arr)) {
        lt <- tt(arr[1L, , ])$reshape(c(d_u, ctx$R))
        return(node(\(E) torch::torch_matmul(E$th, lt), TRUE, FALSE, u = TRUE))
      }
      key <- add_data(arr)
      return(node(\(E) torch::torch_matmul(E$th, E$dat[[key]]), TRUE, FALSE, u = TRUE))
    }
    cc <- ncol(kk)
    if (cc == d_u && all(kk == rep(seq_len(d_u), each = nrow(kk)))) return(node(\(E) E$th$unsqueeze(3L), TRUE, TRUE, u = TRUE))
    oh <- array(0, c(ctx$n, cc, d_u))
    oh[cbind(rep(seq_len(ctx$n), cc), rep(seq_len(cc), each = ctx$n), as.integer(kk))] <- 1
    arr <- pad(ctx, matrix(oh, ctx$n))
    dim(arr) <- c(n_unit, ctx$R, cc, d_u)
    if (same_units(ctx, arr)) {
      wt <- tt(arr[1L, , , , drop = FALSE])
      return(node(\(E) (E$th$unsqueeze(3L)$unsqueeze(4L) * wt$unsqueeze(2L))$sum(5L), TRUE, TRUE, u = TRUE))
    }
    key <- add_data(arr)
    node(\(E) (E$th$unsqueeze(3L)$unsqueeze(4L) * E$dat[[key]]$unsqueeze(2L))$sum(5L), TRUE, TRUE, u = TRUE)
  }
  # 由潛在變項算出來的決定性變數：把它的定義式代進來，迴圈索引換成定義那一列的值
  inline <- function(v, g, ctx, depth) {
    if (depth > 30L) gen_stop("deterministic definitions of `", v, "` are nested too deeply")
    k2 <- unique(ir$row_decl[g])
    if (length(k2) != 1L) gen_stop("`", v, "` is defined by more than one statement for the rows of one statement")
    d2 <- ir$decls[[k2]]
    if (anyDuplicated(stats::na.omit(ir$def[[v]])) > 0L) gen_stop("`", v, "` is defined as a vector per row")
    loc <- g - ir$gid0[k2]
    ctx2 <- ctx_env(as.list(ctx))
    ctx2$sub <- stats::setNames(lapply(seq_len(ncol(d2$grid)), \(j) as.integer(d2$grid[loc, j])), colnames(d2$grid))
    cmp(expand_ranges(d2$rhs, const_env), ctx2, depth + 1L)
  }
  read_var <- function(v, idx, ctx, depth) {
    if (!v %in% names(ir$vars)) gen_stop("unknown variable `", v, "`")
    el <- elems(v, idx, ctx)
    out <- read_var0(v, el, ctx, depth)
    if (out$vec && is.null(out$cdim)) out$cdim <- ncol(el$mat)
    out
  }
  # 值已知的元素（IR 裡的常數如 pi；外層的列讀到潛在變數有觀測到的元素）：當成資料
  read_known <- function(v, el, ctx) {
    all_v <- as.numeric(ir$values[[v]])
    # IR 沒有值的名字（pi）：R 自己的常數
    if (anyNA(all_v) && is.numeric(get0(v, envir = static_env)) && length(get0(v, envir = static_env)) == length(all_v)) {
      all_v <- as.numeric(get0(v, envir = static_env))
    }
    vals <- matrix(all_v[full_rows(el, ctx)], ctx$n)
    if (anyNA(vals) || el$ns > 1L) return(NULL)
    num_node(ctx, vals, el$ns >= 1L)
  }
  read_var0 <- function(v, el, ctx, depth) {
    if (v %in% sr_core) {
      if (ctx$outer) return(read_known(v, el, ctx) %||% gen_stop("an outer row reads an unobserved element of `", v, "`"))
      return(read_latent(v, el, ctx))
    }
    if (v %in% determ_names && !v %in% layered) {
      g <- ir$def[[v]][full_rows(el, ctx)]
      ins <- !is.na(g) & in_sr[g]
      if (all(ins)) {
        if (el$ns > 0L) gen_stop("`", v, "` (computed from the latent variable) is read as a vector")
        return(inline(v, g, ctx, depth))
      }
      if (any(ins)) gen_stop("`", v, "` depends on the latent variable for some of the rows only")
      return(read_outer(v, el, ctx))
    }
    if (v %in% c(lay$fixed, lay$random)) return(read_outer(v, el, ctx))
    read_known(v, el, ctx) %||% gen_stop("`", v, "` is neither data, a parameter, nor a latent variable of this layer")
  }
  signed_sum <- function(terms) {
    acc <- NULL
    for (tm in terms[order(vapply(terms, \(x) x$sign < 0, logical(1)))]) {
      acc <- if (is.null(acc)) {
        if (tm$sign > 0) tm$node else nary(\(a) a$neg(), list(tm$node))
      } else if (tm$sign > 0) {
        nary(\(a, b) a + b, list(acc, tm$node))
      } else {
        nary(\(a, b) a - b, list(acc, tm$node))
      }
    }
    acc
  }
  cmp <- function(e, ctx, depth = 0L) {
    if (is_static(e)) return(static_node(e, ctx))
    if (is.name(e)) return(read_var(as.character(e), list(), ctx, depth))
    if (!is.call(e) || !is.name(e[[1L]])) gen_stop("cannot translate `", paste(deparse(e), collapse = ""), "`")
    fn <- as.character(e[[1L]])
    a <- as.list(e)[-1L]
    if (fn == "(") return(cmp(a[[1L]], ctx, depth))
    if (fn == "[") {
      if (!is.name(a[[1L]])) gen_stop("cannot translate `", paste(deparse(e), collapse = ""), "`")
      return(read_var(as.character(a[[1L]]), a[-1L], ctx, depth))
    }
    if (fn %in% c("+", "-")) {
      # 加減攤平：不含潛在變項的項先加成一個張量，再和含潛在變項的相加。ψ 因此只經過一個線性的張量進到每一列（lumos 的逐列算法）
      flat <- function(x, s) {
        if (is.call(x) && is.name(x[[1L]])) {
          f2 <- as.character(x[[1L]])
          if (f2 == "(") return(flat(x[[2L]], s))
          if (f2 == "+" && length(x) == 3L) return(c(flat(x[[2L]], s), flat(x[[3L]], s)))
          if (f2 == "-" && length(x) == 3L) return(c(flat(x[[2L]], s), flat(x[[3L]], -s)))
          if (f2 == "+" && length(x) == 2L) return(flat(x[[2L]], s))
          if (f2 == "-" && length(x) == 2L) return(flat(x[[2L]], -s))
        }
        list(list(node = cmp(x, ctx, depth), sign = s))
      }
      tm <- flat(e, 1)
      is_u <- vapply(tm, \(x) x$node$u, logical(1))
      if (all(is_u) || !any(is_u)) return(signed_sum(tm))
      return(nary(\(a, b) a + b, list(signed_sum(tm[is_u]), signed_sum(tm[!is_u]))))
    }
    if (fn == "ifelse") return(cmp_ifelse(a, ctx, depth))
    nd <- lapply(a, cmp, ctx = ctx, depth = depth)
    # 使用者自己的函數，換不成式子的：逐元素套在張量上
    user <- gen_user_fun(fn)
    if (is.function(user)) {
      own_fn <- gen_safe_fn(user)
      gen_check_tensor_fun(fn, user, own_fn, lapply(nd, `[[`, "cnum"), names(a))
      return(nary(\(...) tryCatch(own_fn(...), error = \(e) gen_fun_refusal(fn, ". R says: ", conditionMessage(e))), nd, names = names(a)))
    }
    if (fn %in% c("max", "min", "pmax", "pmin") && length(nd) >= 1L) {
      two <- if (fn %in% c("max", "pmax")) torch::torch_maximum else torch::torch_minimum
      # max()、min() 和 R 一樣把每個引數的整串數收成一個；pmax()、pmin() 逐元素
      if (fn %in% c("max", "min")) nd <- lapply(nd, reduce_last, fun = if (fn == "max") \(t, rowd) t$amax(-1L, keepdim = !rowd) else \(t, rowd) t$amin(-1L, keepdim = !rowd))
      return(Reduce(\(x, y) nary(two, list(x, y)), nd))
    }
    if (length(nd) == 2L) {
      op <- switch(fn, `*` = \(a, b) a * b, `/` = \(a, b) a / b, `^` = , pow = \(a, b) torch::torch_pow(a, b),
        equals = , nimEquals = \(a, b) (a == b)$to(dtype = dt64()))
      if (!is.null(op)) return(nary(op, nd))
      if (fn == "inprod") return(reduce_last(nary(\(a, b) a * b, nd), \(t, rowd) t$sum(-1L, keepdim = !rowd)))
    }
    if (fn == "!" && length(nd) == 1L) return(nary(\(a) (a == 0)$to(dtype = dt64()), nd))
    if (length(nd) == 2L && fn %in% c("&", "|")) {
      return(nary(if (fn == "&") \(a, b) ((a != 0) & (b != 0))$to(dtype = dt64()) else \(a, b) ((a != 0) | (b != 0))$to(dtype = dt64()), nd))
    }
    if (length(nd) == 2L && fn %in% c("==", "!=", "<", ">", "<=", ">=")) {
      op <- get(fn, envir = baseenv())
      return(nary(\(a, b) op(a, b)$to(dtype = dt64()), nd))
    }
    if (fn == "inverse" && length(nd) == 1L) {
      if (!isTRUE(nd[[1L]]$mat)) gen_stop("inverse() needs a matrix")
      fm <- nd[[1L]]$f
      return(node(\(E) torch::linalg_inv(fm(E)), FALSE, FALSE, nd[[1L]]$u, mat = TRUE))
    }
    if (fn == "log_mix_k" && length(nd) >= 2L) {
      # 第一個引數是每列一組權重（最後一維是成分），其餘是各成分的對數密度（每列一個數）
      if (!nd[[1L]]$vec || any(vapply(nd[-1L], \(x) x$vec || isTRUE(x$mat), logical(1)))) gen_stop("log_mix_k() needs a weight vector and scalar log densities")
      fs <- lapply(nd, `[[`, "f")
      mix <- links$log_mix_k
      return(node(\(E) do.call(mix, lapply(fs, \(f) f(E))), any(vapply(nd, `[[`, logical(1), "rowd")), FALSE, any(vapply(nd, `[[`, logical(1), "u"))))
    }
    # 條件是未知數的 ifelse()：沒選到的分支裡 sqrt()、log() 的負數不能把梯度變成 NaN
    if (isTRUE(ctx$guard) && fn %in% c("sqrt", "log") && length(nd) == 1L) {
      g <- links[[fn]]
      return(nary(\(x) torch::torch_where(x < 0, tt(NaN), g(x$clamp(min = 1e-300))), nd))
    }
    if (fn %in% names(links)) return(nary(links[[fn]], nd))
    # jaba.ir 的 mixture() 把每個成分寫成 lpdf_<分配>(觀測值, 引數 = ...)（再交給 log_mix／log_mix_k）：
    # 用 lumos 的逐元素密度表。0.4.6 合併編譯器時漏掉了（原本在 gen_outer.R），2026-12-21 補回
    if (startsWith(fn, "lpdf_") && sub("^lpdf_", "", fn) %in% names(row_dists)) {
      dfun <- row_dists[[sub("^lpdf_", "", fn)]]
      an <- names(a) %||% rep("", length(a))
      an[1L] <- "x"
      free <- setdiff(names(formals(dfun)), an)
      if (sum(an == "") > length(free)) gen_stop("too many arguments to `", fn, "`")
      an[an == ""] <- free[seq_len(sum(an == ""))]
      return(nary(dfun, nd, names = an))
    }
    if (length(nd) == 1L && fn %in% c("sum", "prod", "mean")) {
      return(reduce_last(nd[[1L]], switch(fn, sum = \(t, rowd) t$sum(-1L, keepdim = !rowd), prod = \(t, rowd) t$prod(-1L, keepdim = !rowd),
        mean = \(t, rowd) t$mean(-1L, keepdim = !rowd))))
    }
    gen_stop(sprintf("the function `%s()` is not available in this engine. If it is your own, register it: options(jaba.ir.custom_funs = list(%s = %s))", fn, fn, fn))
  }

  # ---- 類別型的分配：觀測值是資料，在式子裡和類別編號比對成 one-hot ----
  # ifelse()：條件由資料（或給定的類別）決定時，每個分支只在自己的列上算。沒選到的列借用一個選到的列的索引，
  # 0 / 0、log(0) 或超出範圍的索引就不會讓梯度變成 NaN
  cmp_ifelse <- function(a, ctx, depth) {
    if (is.null(names(a)) || all(names(a) == "")) names(a) <- c("test", "yes", "no")[seq_along(a)]
    if (length(a) != 3L || !setequal(names(a), c("test", "yes", "no"))) gen_stop("ifelse() needs a test, a value for yes and a value for no")
    test <- cmp(a$test, ctx, depth)
    if (is.list(test) && !is.null(test$num) && !test$vec) {
      on <- rep_len(as.numeric(test$num) != 0, ctx$n)
      used <- ctx$use %||% rep(TRUE, ctx$n)
      if (!any(on & used)) return(cmp(a$no, ctx, depth))
      if (!any(!on & used)) return(cmp(a$yes, ctx, depth))
      part <- function(keep) {
        cx <- ctx_env(as.list(ctx))
        cx$use <- keep & used
        first <- which(cx$use)[1L]
        cx$sub <- lapply(ctx$sub, \(s) replace(s, !cx$use, s[first]))
        cx
      }
      yes <- cmp(a$yes, part(on), depth)
      no <- cmp(a$no, part(!on), depth)
      test <- num_node(ctx, matrix(on + 0, ncol = 1L), FALSE)
    } else {
      cx <- ctx_env(as.list(ctx))
      cx$guard <- TRUE
      yes <- cmp(a$yes, cx, depth)
      no <- cmp(a$no, cx, depth)
    }
    nary(\(t, y, n) torch::torch_where(t != 0, y, n), list(test, yes, no))
  }
  y_onehot <- function(x, k, shift = 0) {
    if (is.null(x$num) || x$vec) gen_stop("a categorical outcome must be observed data")
    ar <- tt(seq_len(k) + shift)
    fx <- x$f
    slim(\(E) (fx(E)$unsqueeze(-1L) == ar)$to(dtype = dt64()))
  }
  n_cat <- function(x) {
    if (is.null(x$cdim)) gen_stop("the number of categories is not known when the statement is built")
    x$cdim
  }
  pick_cat <- function(x, z, norm) {
    k <- z$cdim %||% gen_stop("the number of categories is not known when the statement is built")
    oh <- y_onehot(x, k)
    if (range(x$num)[1L] < 1 || range(x$num)[2L] > k) gen_stop("a categorical outcome is out of range")
    fz <- z$f
    up <- x$rowd && !z$rowd
    node(function(E) {
      zz <- fz(E)
      o <- oh(E)
      (zz * o)$sum(-1L) - norm(zz)
    }, x$rowd || z$rowd, FALSE, z$u)
  }
  with_cdim <- function(x, k) {
    x$cdim <- k
    x
  }
  ord_logit <- function(x, eta, cut, probit = FALSE) {
    k <- if (is.null(cut$cdim) && !cut$vec) 1L else n_cat(cut)
    if (range(x$num)[1L] < 1 || range(x$num)[2L] > k + 1) gen_stop("an ordinal outcome is out of range")
    lo <- y_onehot(x, k, 1)
    hi <- y_onehot(x, k)
    fx <- x$f
    fc <- cut$f
    fe <- eta$f
    cut_scalar <- !cut$vec
    one <- tt(-1)
    ninf <- tt(-Inf)
    zero <- tt(0)
    node(function(E) {
      xv <- fx(E)
      cv <- fc(E)
      if (cut_scalar) cv <- cv$unsqueeze(-1L)
      # 兩個各自對切點線性的張量（上、下切點）；最低與最高類別採解析端點，避免硬編碼 ±1000 在大 |eta| 失效
      chi <- (cv * hi(E))$sum(-1L)
      clo <- (cv * lo(E))$sum(-1L)
      et <- fe(E)
      a <- chi - et
      b <- clo - et
      is_lo <- xv == 1
      is_hi <- xv == k + 1
      if (probit) {
        # log(Φ(a) − Φ(b)) = log Φ(a) + log(1 − exp(log Φ(b) − log Φ(a)))。a + b > 0 時用 Φ(−b) − Φ(−a)
        # （右尾兩個 log Φ 都捨入成 0 時，相減會變 -Inf；和 mass_node() 一樣翻到左半邊）
        la <- lndtr(a)
        ok <- b < a
        flip <- (a + b) > 0
        hi <- torch::torch_where(flip, b$neg(), a)
        lo <- torch::torch_where(flip, a$neg(), b)
        lh <- lndtr(hi)
        lp_mid <- torch::torch_where(ok, lh + log1mexp(torch::torch_where(ok, lndtr(lo) - lh, one)), ninf)
        return(torch::torch_where(is_lo, la, torch::torch_where(is_hi, lndtr(b$neg()), lp_mid)))
      }
      lp_lo <- torch::nnf_softplus(a$neg())$neg()
      lp_hi <- torch::nnf_softplus(b)$neg()
      dba <- b - a
      ok <- dba < zero
      lp_mid <- torch::torch_where(ok, a + log1mexp(torch::torch_where(ok, dba, one)) - torch::nnf_softplus(a) - torch::nnf_softplus(b), ninf)
      torch::torch_where(is_lo, lp_lo, torch::torch_where(is_hi, lp_hi, lp_mid))
    }, TRUE, FALSE, eta$u || cut$u)
  }
  pcm <- function(x, eta, cut, disc) {
    k <- if (is.null(cut$cdim) && !cut$vec) 1L else n_cat(cut)
    if (range(x$num)[1L] < 1 || range(x$num)[2L] > k + 1) gen_stop("a partial-credit outcome is out of range")
    oh <- y_onehot(x, k + 1L)
    if (eta$vec) gen_stop("the linear predictor of a partial-credit statement is a vector")
    fe <- eta$f
    fc <- cut$f
    fd <- disc$f
    cut_scalar <- !cut$vec
    eta_rowd <- eta$rowd
    disc_up <- disc$rowd && !disc$vec
    node(function(E) {
      et <- fe(E)
      if (eta_rowd) et <- et$unsqueeze(-1L)
      cv <- fc(E)
      if (cut_scalar) cv <- cv$unsqueeze(-1L)
      dv <- fd(E)
      if (disc_up) dv <- dv$unsqueeze(-1L)
      zc <- (dv * (et - cv))$cumsum(-1L)
      z <- torch::torch_cat(list(zc$narrow(-1L, 1L, 1L) * 0, zc), dim = -1L)
      (z * oh(E))$sum(-1L) - z$logsumexp(-1L)
    }, TRUE, FALSE, eta$u || cut$u || disc$u)
  }
  vec_len <- function(e, ctx, nd) {
    # 每列的長度 C：靜態的看值，取元素的看索引。其他寫法不知道
    if (!is.null(nd$num)) return(ncol(nd$num))
    if (is.call(e) && identical(e[[1L]], as.name("[")) && is.name(e[[2L]])) return(ncol(elems(as.character(e[[2L]]), as.list(e)[-(1:2)], ctx)$mat))
    if (is.name(e)) return(prod(dims_of(as.character(e))))
    NULL
  }

  # ---- 區間機率 log P(lo < y <= hi)：設限與截斷共用。界限是靜態的（每列一個數） ----
  # 三種列：左邊沒有界限（ml）、右邊沒有界限（mr）、兩邊都有（mi）。沒有用到的那一邊換成有限的安全值，再用遮罩乘掉
  mass_node <- function(dist, args, lo, hi, ctx) {
    if (!dist %in% gen_mass_dists) gen_stop("censoring or truncation of `", dist, "` is not supported")
    need <- switch(dist, dnorm = c("mean", "sd"), dlnorm = c("meanlog", "sdlog"), dlogis = c("location", "scale"), dexp = "rate", dweib = c("shape", "scale"),
      dshash = c("mu", "sigma", "nu", "tau"))
    if (!all(need %in% names(args))) gen_stop("`", dist, "` needs the arguments ", paste(need, collapse = ", "))
    if (any(vapply(args, \(x) x$vec || isTRUE(x$mat), logical(1)))) gen_stop("vector-valued arguments of a censored or truncated distribution")
    positive <- dist %in% c("dlnorm", "dexp", "dweib")
    left <- if (positive) lo <= 0 else is.infinite(lo) & lo < 0
    right <- is.infinite(hi) & hi > 0
    if (anyNA(lo) || anyNA(hi)) gen_stop("a censoring or truncation bound is NA")
    if (any(!right & hi <= ifelse(left, if (positive) 0 else -Inf, lo))) gen_stop("a censoring or truncation interval has zero probability")
    lo_s <- ifelse(left, ifelse(right, 1, if (positive) hi / 2 else hi - 1), lo)
    hi_s <- ifelse(right, lo_s + 1, hi)
    if (dist == "dlnorm") {
      lo_s <- log(lo_s)
      hi_s <- log(hi_s)
    }
    nb <- lapply(list(lo = lo_s, hi = hi_s, ml = left & !right, mr = right & !left, mi = !left & !right), \(v) num_node(ctx, matrix(v + 0, ncol = 1L), FALSE))
    score <- switch(dist, dnorm = \(b, a) (b - a$mean) / a$sd, dlnorm = \(b, a) (b - a$meanlog) / a$sdlog, dlogis = \(b, a) (b - a$location) / a$scale,
      dexp = \(b, a) b * a$rate, dweib = \(b, a) torch::torch_pow(b / a$scale, a$shape),
      dshash = \(b, a) torch::torch_sinh(a$tau * torch::torch_asinh((b - a$mu) / a$sigma) - a$nu))
    logcdf <- if (dist == "dlogis") \(z) torch::nnf_softplus(z$neg())$neg() else lndtr
    if (!is.function(logcdf)) gen_stop("this torch has no log normal distribution function")
    fun <- function(...) {
      v <- list(...)
      a <- v[-(1:5)]
      sl <- score(v$lo, a)
      sh <- score(v$hi, a)
      if (dist %in% c("dexp", "dweib")) return(v$ml * log1mexp(sh$neg()) + v$mr * sl$neg() + v$mi * (sl$neg() + log1mexp(sl - sh)))
      # 對稱的分配：Φ(b) − Φ(a) = Φ(−a) − Φ(−b)，a + b > 0 時翻到左半邊算，避免兩個接近 1 的數相減
      flip <- (sl + sh) > zero_t
      hi_a <- torch::torch_where(flip, sl$neg(), sh)
      lo_a <- torch::torch_where(flip, sh$neg(), sl)
      lh <- logcdf(hi_a)
      v$ml * logcdf(sh) + v$mr * logcdf(sl$neg()) + v$mi * (lh + log1mexp(logcdf(lo_a) - lh))
    }
    nary(fun, c(nb, args), c("lo", "hi", "ml", "mr", "mi", names(args)))
  }
  # 截斷的 log(F(hi) − F(lo))。gen_mass_dists 的分配可微（參數可以是未知數）；對稱分配從位置參數起的半邊是 1/2；
  # 其餘的分配只在參數都已知時支援（質量是常數，用 R 的分配函數算）
  trunc_mass <- function(dist, args, lo, hi, ctx, target) {
    if (dist %in% gen_mass_dists) return(mass_node(dist, args, lo, hi, ctx))
    const <- function(v) num_node(ctx, matrix(v, ncol = 1L), FALSE)
    if (dist %in% c("dflat", "dhalfflat")) return(const(0))
    loc <- if (dist == "dt" && !is.null(args$mu$num) && !args$mu$vec) rep_len(as.numeric(args$mu$num), ctx$n)
    if (!is.null(loc) && ((all(lo == loc) && all(hi == Inf)) || (all(hi == loc) && all(lo == -Inf)))) return(const(log(0.5)))
    if (!all(vapply(args, \(z) !is.null(z$num) && !z$vec, logical(1)))) {
      gen_stop(sprintf(paste0("the bounds of `%s` cut a distribution (%s) whose parameters are unknown. This works for normal(), ",
        "lognormal() and exponential(). Use one of these, fix the parameters of the distribution, or leave out the bounds"),
        target, sub("^d", "", dist)))
    }
    a <- lapply(args, \(z) rep_len(as.numeric(z$num), ctx$n))
    p <- switch(dist,
      dt = \(q, low) stats::pt((q - a$mu) / a$sigma, df = a$df, lower.tail = low, log.p = TRUE),
      dgamma = \(q, low) stats::pgamma(q, shape = a$shape, scale = a$scale, lower.tail = low, log.p = TRUE),
      dinvgamma = \(q, low) stats::pgamma(1 / pmax(q, 0), shape = a$shape, rate = 1 / a$rate, lower.tail = !low, log.p = TRUE),
      dbeta = \(q, low) stats::pbeta(q, a$shape1, a$shape2, lower.tail = low, log.p = TRUE),
      dunif = \(q, low) stats::punif(q, a$min, a$max, lower.tail = low, log.p = TRUE),
      dpc_sd = \(q, low) stats::pexp(pmax(q, 0), -log(a$alpha) / a$u, lower.tail = low, log.p = TRUE),
      gen_stop("truncation is not supported for distribution `", dist, "`"))
    # 在 log 尺度、從比較小的那一邊尾巴算：遠在尾巴的區間機率可以小到 1 - F 捨入成 0
    left <- p(hi, TRUE) <= p(lo, FALSE)
    big <- ifelse(left, p(hi, TRUE), p(lo, FALSE))
    small <- ifelse(left, p(lo, TRUE), p(hi, FALSE))
    mass <- big + log(-expm1(small - big))
    if (any(!is.finite(mass))) {
      gen_stop(sprintf("the bounds of `%s` leave an interval where its distribution (%s) has probability zero", target, sub("^d", "", dist)))
    }
    const(mass)
  }
  sub_ctx <- function(ctx, keep) {
    unit <- ctx$unit[keep]
    per <- tabulate(unit, nbins = ctx$nu)
    ctx_env(list(n = length(keep), unit = unit, pos = stats::ave(seq_along(unit), unit, FUN = seq_along), R = max(per), full = all(per == max(per)), per = per,
      nu = ctx$nu, outer = ctx$outer, b_idx = if (!is.null(ctx$b_idx)) ctx$b_idx[keep], B_max = ctx$B_max, use = ctx$use[keep],
      sub = lapply(ctx$sub, `[`, keep)))
  }
  # 一個宣告的對數密度節點 → 每個單位的和 [n 或 1, S 或 1]（或 bifactor 子單位的和 [n 或 1, S 或 1, B_max]）
  finish <- function(lp, ctx, target) {
    if (isTRUE(lp$mat)) gen_stop("the log density of `", target, "` is a matrix")
    if (lp$vec) lp <- reduce_last(lp, \(t, rowd) t$sum(-1L, keepdim = !rowd))
    f <- lp$f
    # 每一列一個數（outer_rows）：外層的列排成一個單位，f(E) 是 [1, 1, 列] 或每一列相同的一個數
    if (isTRUE(store$by_row)) {
      r <- ctx$R
      return(slim(function(E) {
        t <- f(E)$reshape(-1L)
        if (r > 1L && t$shape[1L] == 1L) t$expand(r) else t
      }))
    }
    if (!is.null(ctx$b_idx)) {
      M <- array(0, c(ctx$nu, ctx$R, ctx$B_max))
      M[cbind(ctx$unit, ctx$pos, ctx$b_idx)] <- 1
      if (same_units(ctx, M)) {
        mt4 <- tt(M[1L, , ])$reshape(c(1L, 1L, ctx$R, ctx$B_max))
        return(if (lp$rowd) slim(\(E) (f(E)$unsqueeze(4L) * mt4)$sum(3L)) else slim(\(E) (f(E)$reshape(c(1L, 1L, 1L, 1L)) * mt4)$sum(3L)))
      }
      mk <- add_data(M)
      return(if (lp$rowd) slim(\(E) (f(E)$unsqueeze(4L) * E$dat[[mk]]$unsqueeze(2L))$sum(3L)) else slim(\(E) (f(E)$reshape(c(1L, 1L, 1L, 1L)) * E$dat[[mk]]$unsqueeze(2L))$sum(3L)))
    }
    if (!lp$rowd) {
      # 每一列的值都相同（一個數）：乘上各單位的列數
      if (ctx$full) {
        r <- ctx$R
        return(slim(\(E) f(E)$reshape(c(1L, 1L)) * r))
      }
      ck <- add_data(matrix(ctx$per + 0, ctx$nu, 1L))
      return(slim(\(E) f(E)$reshape(c(1L, 1L)) * E$dat[[ck]]))
    }
    if (ctx$full) {
      r <- ctx$R
      return(slim(function(E) {
        t <- f(E)
        if (t$shape[3L] == 1L && r > 1L) t$squeeze(3L) * r else t$sum(3L)
      }))
    }
    m <- matrix(0, ctx$nu, ctx$R)
    m[cbind(ctx$unit, ctx$pos)] <- 1
    mk <- add_data(m)
    slim(\(E) (f(E) * E$dat[[mk]]$unsqueeze(2L))$sum(3L))
  }
  # 設限（dinterval）：y 缺失的列換成 log P(lo < y <= hi)，分配與引數是 y 自己那個宣告的（同 torch_prog_compile_decl()）
  build_censor <- function(k, ctx) {
    dk <- ir$decls[[k]]
    d_args <- as.list(dk$rhs)[-1L]
    t_expr <- d_args[[1L]]
    c_expr <- d_args[[2L]]
    y_var <- all.vars(t_expr)[1L]
    yk <- which(vapply(ir$decls, \(dd) identical(dd$type, "stoch") && identical(all.vars(dd$lhs)[1L], y_var), logical(1)))[1L]
    if (is.na(yk)) gen_stop("the censored variable `", y_var, "` has no distribution")
    dy <- ir$decls[[yk]]
    if (isTRUE(dy$truncated)) gen_stop("`", y_var, "` is both censored and truncated")
    if (!is.call(t_expr) || !is.call(dy$lhs)) gen_stop("the censored variable `", y_var, "` is not indexed")
    y_idx <- as.list(dy$lhs)[-(1:2)]
    t_idx <- as.list(t_expr)[-(1:2)]
    if (length(y_idx) != length(t_idx) || !all(vapply(y_idx, is.name, logical(1)))) gen_stop("cannot match the censoring statement to the distribution of `", y_var, "`")
    obs <- ir$observed[[y_var]]
    lin <- jaba.ir::ir_linear_index
    env_vals <- list2env(c(ir$inputs, ir$values), parent = baseenv())
    if (!is.null(mz) && exists(mz$z, envir = static_env, inherits = FALSE)) {
      env_vals[[mz$z]] <- get(mz$z, envir = static_env, inherits = FALSE)
    }
    is_na <- logical(ctx$n)
    lo <- numeric(ctx$n)
    hi <- numeric(ctx$n)
    for (r in seq_len(ctx$n)) {
      for (nm in names(ctx$sub)) env_vals[[nm]] <- ctx$sub[[nm]][r]
      if (isTRUE(obs[lin(lapply(t_idx, \(e) as.integer(eval(e, env_vals))), dims_of(y_var))])) next
      is_na[r] <- TRUE
      cval <- as.numeric(eval(dk$lhs, env_vals))
      cuts <- as.numeric(eval(c_expr, env_vals))
      if (anyNA(cval) || anyNA(cuts)) gen_stop("the censoring indicator or cut points of `", y_var, "` are NA")
      lo[r] <- if (cval == 0) -Inf else cuts[cval]
      hi[r] <- if (cval >= length(cuts)) Inf else cuts[cval + 1L]
    }
    keep <- which(is_na)
    if (length(keep) == 0L) return(NULL)
    store$kept <- keep
    cx <- sub_ctx(ctx, keep)
    sub_y <- stats::setNames(t_idx, vapply(y_idx, as.character, character(1)))
    y_args <- lapply(ir_dist_args(dy), \(ae) cmp(expand_ranges(do.call(substitute, list(ae, sub_y)), const_env), cx))
    finish(mass_node(dy$dist, y_args, lo[keep], hi[keep], cx), cx, dk$target)
  }

  # 結果每列一個數、引數每列一串數（`y ~ normal(b * x[1:n], 1)`）：以前把一串密度加起來，等於每個 y 和每個 x 都配一次
  scalar_row <- function(dk, x, raw, args, ctx) {
    if (x$vec || (identical(dk$dist, "dloglik") && ctx$n == 1L)) return(invisible())
    for (i in seq_along(args)) {
      a <- args[[i]]
      if (is.null(a) || !isTRUE(a$vec) || identical(as.integer(a$cdim), 1L)) next
      txt <- deparse1(raw[[i]])
      gen_stop(sprintf(paste0("each value of `%s` has one density, but the argument `%s` has %s for every value of `%s`. ",
        "Write it without the range (`x`, not `x[1:n]`) to pair the values one by one, or take one number per row with sum()"),
        dk$target, txt, if (is.null(a$cdim)) "several values" else sprintf("%d values", as.integer(a$cdim)), dk$target))
    }
  }
  build_decl <- function(k, ctx) {
    dk <- ir$decls[[k]]
    if (identical(dk$dist, "dinterval")) return(build_censor(k, ctx))
    ex <- function(e) expand_ranges(e, const_env)
    dist <- dk$dist
    raw <- lapply(ir_dist_args(dk), ex)
    raw0 <- raw
    # 連結函數改寫成數值穩定的密度（同 torch_prog_compile_decl()）
    link <- function(e) if (is.call(e) && is.name(e[[1L]])) as.character(e[[1L]]) else ""
    if (dist == "dbern" && link(raw$prob) %in% c("ilogit", "expit", "phi", "iprobit", "icloglog")) {
      dist <- c(ilogit = "dbern_logit", expit = "dbern_logit", phi = "dbern_probit", iprobit = "dbern_probit", icloglog = "dbern_cloglog")[[link(raw$prob)]]
      raw <- list(eta = raw$prob[[2L]])
    } else if (dist == "dbin" && link(raw$prob) %in% c("ilogit", "expit", "phi", "iprobit", "icloglog")) {
      dist <- c(ilogit = "dbin_logit", expit = "dbin_logit", phi = "dbin_probit", iprobit = "dbin_probit", icloglog = "dbin_cloglog")[[link(raw$prob)]]
      raw <- list(size = raw$size, eta = raw$prob[[2L]])
    } else if (dist == "dpois" && link(raw$lambda) == "exp") {
      dist <- "dpois_log"
      raw <- list(log_lambda = raw$lambda[[2L]])
    }
    x <- cmp(ex(dk$lhs), ctx)
    args <- lapply(raw, cmp, ctx = ctx)
    for (i in seq_along(args)) if (args[[i]]$vec && is.null(args[[i]]$cdim)) args[[i]]$cdim <- vec_len(raw[[i]], ctx, args[[i]])
    lp <- if (dist %in% names(row_dists)) {
      if (is.null(names(args)) && length(args) > 0L) gen_stop("unnamed arguments of `", dist, "`")
      if (is.null(row_dists[[dist]])) gen_stop("distribution `", dist, "` is not available")
      scalar_row(dk, x, raw, args, ctx)
      nary(row_dists[[dist]], c(list(x), args), c("x", names(args)))
    } else if (dist %in% c("dmnorm", "dmnorm_rows")) {
      if (!identical(sort(names(args)), c("cov", "mean")) || !isTRUE(args$cov$mat)) gen_stop("multi_normal needs a mean and a covariance matrix that is the same for all rows")
      if (!x$vec) gen_stop("the outcome of multi_normal is not a vector per row")
      df <- nary(\(a, b) a - b, list(x, args$mean))
      fd <- df$f
      fc <- args$cov$f
      # 外層：共變異不正定時回傳 -Inf（最佳化器退回這一步），不丟例外。壞的時候先換成單位矩陣分解再整體換成 -Inf，
      # 梯度是 0，不會帶出 NaN。單位的列要能錄製，照原本的寫法
      guard <- ctx$outer
      node(function(E) {
        dv <- fd(E)
        cv <- fc(E)
        bad <- if (guard) torch::linalg_cholesky_ex(cv$detach())$info != 0L
        ch <- torch::linalg_cholesky(if (guard) torch::torch_where(bad, torch::torch_eye(cv$shape[1L], dtype = dt64()), cv) else cv)
        q <- (torch::torch_matmul(dv, torch::torch_cholesky_inverse(ch)) * dv)$sum(-1L)
        lp <- q * (-0.5) - ch$diag()$log()$sum() - 0.5 * log(2 * pi) * cv$shape[1L]
        if (guard) torch::torch_where(bad, tt(-Inf), lp) else lp
      }, x$rowd || args$mean$rowd, FALSE, df$u)
    } else if (dist %in% c("dwish", "dinvwish")) {
      if (!isTRUE(x$mat) || !isTRUE(args$scale$mat) || args$df$rowd || args$df$vec) gen_stop("`", dist, "` needs a matrix, a scalar df and a scale matrix")
      fx <- x$f
      fs <- args$scale$f
      fd <- args$df$f
      inv <- dist == "dinvwish"
      node(function(E) {
        xv <- fx(E)
        sv <- fs(E)
        dfv <- fd(E)$reshape(1L)
        p <- xv$shape[1L]
        lx <- torch::linalg_cholesky(xv)
        ls <- torch::linalg_cholesky(sv)
        ldx <- lx$diag()$log()$sum() * 2
        lds <- ls$diag()$log()$sum() * 2
        lmg <- torch::torch_lgamma(dfv * 0.5 + tt((1 - seq_len(p)) / 2))$sum() + p * (p - 1) / 4 * log(pi)
        if (inv) {
          dfv * lds * 0.5 - (dfv + (p + 1)) * ldx * 0.5 - torch::torch_cholesky_solve(sv, lx)$diag()$sum() * 0.5 - dfv * (0.5 * p * log(2)) - lmg
        } else {
          (dfv - (p + 1)) * ldx * 0.5 - torch::torch_cholesky_solve(xv, ls)$diag()$sum() * 0.5 - dfv * (0.5 * p * log(2)) - dfv * lds * 0.5 - lmg
        }
      }, FALSE, FALSE)
    } else if (dist == "ddirch") {
      if (!x$vec) gen_stop("the outcome of dirichlet is not a vector")
      el <- nary(\(x, a) (a - 1) * torch::torch_log(x) - torch::torch_lgamma(a), list(x, args$alpha))
      fe <- el$f
      fa <- args$alpha$f
      keep <- !(x$rowd || args$alpha$rowd)
      node(\(E) fe(E)$sum(-1L, keepdim = keep) + torch::torch_lgamma(fa(E)$sum(-1L, keepdim = keep)), !keep, FALSE, el$u)
    } else if (dist == "dordprobit") {
      scalar_row(dk, x, raw["eta"], args["eta"], ctx)
      ord_logit(x, args$eta, args$cut, probit = TRUE)
    } else if (dist == "dordprobit_cols") {
      ord_logit(x, args[[1L]], with_cdim(stack_nodes(args[-1L]), length(args) - 1L), probit = TRUE)
    } else if (dist == "dordlogit") {
      scalar_row(dk, x, raw["eta"], args["eta"], ctx)
      ord_logit(x, args$eta, args$cut)
    } else if (dist == "dordlogit_cols") {
      ord_logit(x, args[[1L]], with_cdim(stack_nodes(args[-1L]), length(args) - 1L))
    } else if (dist == "dcatlogit") {
      pick_cat(x, args$z, \(z) z$logsumexp(-1L))
    } else if (dist == "dcatlogit_cols") {
      pick_cat(x, with_cdim(stack_nodes(args), length(args)), \(z) z$logsumexp(-1L))
    } else if (dist %in% c("dcat", "dcat_sum_one")) {
      p <- args$prob
      fp <- p$f
      p$f <- slim(\(E) fp(E)$clamp(min = 1e-300)$log())
      pick_cat(x, p, if (dist == "dcat") \(z) z$logsumexp(-1L) else \(z) 0)
    } else if (dist == "dpcm") {
      scalar_row(dk, x, raw[c("eta", "disc")], args[c("eta", "disc")], ctx)
      pcm(x, args$eta, args$cut, args$disc)
    } else if (dist == "dtppcm") {
      # disc 每一步一個（a[item, ]），和 cut 一樣是向量
      scalar_row(dk, x, raw["eta"], args["eta"], ctx)
      pcm(x, args$eta, args$cut, args$disc)
    } else if (dist == "dpcm_cols") {
      pcm(x, args[[1L]], with_cdim(stack_nodes(args[-(1:2)]), length(args) - 2L), args[[2L]])
    } else if (dist == "dtppcm_cols") {
      h <- (length(args) - 1L) / 2L
      pcm(x, args[[1L]], with_cdim(stack_nodes(args[1L + seq_len(h)]), h), stack_nodes(args[1L + h + seq_len(h)]))
    } else {
      gen_stop("distribution `", dist, "` is not supported")
    }
    if (isTRUE(dk$truncated)) {
      # 截斷：log p(x) − log(F(hi) − F(lo))。界限要是靜態的。單位的列裡被截斷的要是觀測值（在界限內）；
      # 外層的可以是參數（截斷的先驗，參數的界限由 lower、upper 或 log 變換守住）
      if (x$u) gen_stop("the latent variable itself is truncated")
      if (is.null(x$num) && !ctx$outer) gen_stop("a truncated variable in the rows of a unit must be observed data")
      rl <- as.list(dk$rhs)
      bound <- function(e, default) {
        if (is.null(e) || (is.symbol(e) && !nzchar(as.character(e)))) return(rep(default, ctx$n))
        if (!is_static(e)) gen_stop("truncation bounds that depend on parameters are not supported")
        v <- static_val(ex(e), ctx)
        if (is.list(v) || ncol(v) != 1L) gen_stop("a truncation bound is not a number per row")
        rep_len(as.numeric(v), ctx$n)
      }
      lo <- bound(rl[["lower_"]], -Inf)
      hi <- bound(rl[["upper_"]], Inf)
      if (!is.null(x$num) && any(rep_len(as.numeric(x$num), ctx$n) < lo | rep_len(as.numeric(x$num), ctx$n) > hi)) {
        gen_stop("an observation of `", dk$target, "` lies outside its truncation bounds")
      }
      lp <- nary(\(a, b) a - b, list(lp, trunc_mass(dk$dist, lapply(raw0, cmp, ctx = ctx), lo, hi, ctx, dk$target)))
    }
    finish(lp, ctx, dk$target)
  }

  # 外層的決定性敘述：算出右邊每列的值，寫進目標變數（行優先攤平的向量）的對應元素。右邊讀到目標自己時
  # （cut[k + 1] <- cut[k] + gap[k]）逐列依序算
  build_determ <- function(k, ctx) {
    dk <- ir$decls[[k]]
    v <- dk$target
    n_tot <- length(ir$values[[v]])
    idx <- if (is.name(dk$lhs)) list() else as.list(dk$lhs)[-(1:2)]
    rhs <- expand_ranges(dk$rhs, const_env)
    one <- function(cx) {
      pos <- full_rows(elems(v, idx, cx), cx)
      nd <- cmp(rhs, cx)
      f <- nd$f
      n <- cx$n
      cc <- ncol(pos)
      # 值排成 [列或 1, C 或 1]：矩陣照行優先攤平，再展開到每列的每個元素
      shp <- if (isTRUE(nd$mat) || (nd$vec && !nd$rowd)) c(1L, -1L) else if (nd$vec) c(n, -1L) else if (nd$rowd) c(n, 1L) else c(1L, 1L)
      is_mat <- isTRUE(nd$mat)
      whole <- identical(as.integer(t(pos)), seq_len(n_tot))
      pt <- tl(t(pos))
      slim(function(E) {
        val <- f(E)
        if (is_mat) val <- val$t()
        flat <- val$reshape(shp)$expand(c(n, cc))$reshape(-1L)
        old <- E$val[[v]]
        # fix() 固定的元素在 ψ 裡，而且 ψ 疊了 S 組：每一組都要寫進固定值
        S <- if (v %in% psi && !is.null(old)) as.integer(old$numel() / n_tot) else 1L
        E$val[[v]] <- if (whole) flat else if (S > 1L) {
          old$scatter(1L, tl(outer(as.integer(t(pos)), (seq_len(S) - 1L) * n_tot, `+`)), flat$`repeat`(S))
        } else (old %||% torch::torch_zeros(n_tot, dtype = dt64()))$scatter(1L, pt, flat)
        NULL
      })
    }
    if (ctx$n > 1L && v %in% all.vars(dk$rhs)) lapply(seq_len(ctx$n), \(i) one(sub_ctx(ctx, i))) else list(one(ctx))
  }

  # ---- 外層的敘述：決定性的照順序寫進變數，隨機的加成一個數 ----
  det_steps <- list()
  # outer 可以是函數：拿到各外層參數的變換種類（log、identity……）後才決定調整（jaba_map_outer()）
  if (is.function(outer)) {
    kinds_now <- vapply(stats::setNames(fx, fx), \(v) prog$entries[[v]]$kind %||% ir$layer$transform[[v]]$kind %||% "identity", character(1))
    outer <- outer(kinds_now, held, held_how)
    if (isTRUE(prog$bayes)) gen_fix_at_end(held, prog$meta$held_dist, names(outer$info$slope), gen_zero_end(held, prog$meta$held_dist, prog$meta$data_used))
  }
  use_jac <- isTRUE(outer$jacobian %||% TRUE)
  extra_f <- outer$extra %||% list()
  drop_v <- outer$drop %||% character()
  outer_f <- list()
  # 不屬於任何單位的資料列（直接讀外層參數的觀測值、潛在變數已知的人的反應、as_data = TRUE 的固定值），每一列的對數密度。
  # 三明治標準誤要每一列一項（lumos 的 outer_rows；jaba_casewise()）。有 ψ 層時沒有三明治
  # outer_rows_of：每一列的名稱，例如 z[3]（z 的第 3 個元素）
  row_f <- list()
  row_of <- character()
  for (st in outer_k) {
    cx <- outer_ctx(st$k, st$keep)
    if (is.null(cx)) next
    if (identical(ir$decls[[st$k]]$type, "determ")) {
      det_steps <- c(det_steps, build_determ(st$k, cx))
    } else if (!ir$decls[[st$k]]$target %in% drop_v) {
      fin <- build_decl(st$k, cx)
      if (!is.null(fin)) outer_f <- c(outer_f, list(slim(\(E) fin(E)$sum())))
      seen <- st$keep & ir$row_obs
      if (d_u > 0L && length(psi) == 0L && any(seen[ir_decl_rows(ir, st$k)])) {
        store$by_row <- TRUE
        store$kept <- NULL
        fin <- build_decl(st$k, outer_ctx(st$k, seen))
        store$by_row <- FALSE
        if (!is.null(fin)) {
          v <- ir$decls[[st$k]]$target
          own <- ir_decl_rows(ir, st$k)
          el <- match(own[seen[own]], ir$def[[v]])
          row_f <- c(row_f, list(fin))
          row_of <- c(row_of, sprintf("%s[%d]", v, if (is.null(store$kept)) el else el[store$kept]))
        }
      }
    }
  }
  for (h in psi_held) outer_f <- c(outer_f, list(gen_held_dummy(h$v, h$at, h$value, length(ir$values[[h$v]]))))
  det_all <- unique(unlist(lapply(outer_k, \(st) if (identical(ir$decls[[st$k]]$type, "determ")) ir$decls[[st$k]]$target)))
  # 有固定元素的變數不是算出來的量（tie() 的除外，它的自由元素讀 <name>_free）
  det_all <- setdiff(det_all, c(lay$fixed, lay$random, lay$sr, held_all))
  # 一次求值的環境：val 是各變數的值（外層參數換回自然尺度、ψ、算好的決定性變數），dat 是這一批單位的資料
  new_E <- slim(function(par, dat = NULL) {
    E <- new.env(parent = emptyenv())
    up <- unpack_fn(if (length(fx) > 0L) torch::torch_cat(lapply(unname(par[fx]), \(t) t$reshape(-1L))) else none)
    E$val <- lapply(up$ph, \(t) t$reshape(-1L))
    for (v in psi) E$val[[v]] <- par[[v]]$reshape(-1L)
    E$psi <- E$val[names(psi_held)]
    E$jac <- up$jac_t
    E$dat <- dat
    E$cache <- list()
    E$flat <- function(v) E$val[[v]]
    for (f in det_steps) f(E)
    E
  })
  prior <- if (length(outer_f) > 0L || length(extra_f) > 0L || isTRUE(prog$bayes)) {
    slim(function(par) {
      E <- new_E(par)
      ll <- tt(0)
      for (f in outer_f) ll <- ll + f(E)
      for (f in extra_f) ll <- ll + f(E)
      if (use_jac && !is.null(E$jac)) ll <- ll + E$jac
      ll$neg()
    })
  }
  outer_rows <- if (length(row_f) > 0L) slim(function(par) {
    E <- new_E(par)
    torch::torch_cat(lapply(row_f, \(f) f(E)))
  })
  # 疊 S 組 ψ 的先驗：讀到 ψ 的項已經對 S 組加總，沒讀到的（外層參數的先驗與 Jacobian）乘 S。整個目標因此是 S 組的和
  prior_stacked <- if (!is.null(prior) && length(psi) > 0L) {
    slim(function(S) {
      draw <- tt(matrix(as.numeric(seq_len(S) - 1L), S, 1L))
      function(par) {
        E <- new_E(par)
        E$draw <- draw
        ll <- tt(0)
        for (f in c(outer_f, extra_f)) {
          E$hit <- FALSE
          val <- f(E)
          ll <- ll + if (E$hit) val else val * S
        }
        if (use_jac && !is.null(E$jac)) ll <- ll + E$jac * S
        ll$neg()
      }
    })
  }

  # ---- 單位的列：各宣告 ----
  if (!has_sr && is.null(mz)) {
    # d = 0 純外層或純 laplace()：所有項皆由 prior(par) 直接計算
    lj <- NULL
    lj_list <- list()
    ctxs <- list()
    stoch_k <- integer(0)
  } else {
    stoch_k <- Filter(\(k) identical(ir$decls[[k]]$type, "stoch"), block_k)
    mz_rows <- if (!is.null(mz)) ir_decl_rows(ir, mz$z_decl) else integer(0)
    lat_rows_eff <- unique(c(ru$lat_rows, mz_rows))
    ctxs <- lapply(stats::setNames(stoch_k, stoch_k), \(k) make_ctx(k, unit_obj_rows(ir, ir$decls[[k]], in_sr, lat_rows_eff)))
    stoch_k <- stoch_k[!vapply(ctxs, is.null, logical(1))]
    theta_f <- \(E, u) u
    std_term <- NULL
    if (has_sr && latent == "std") {
      # θ = 平均 + 尺度 × u，u 是標準常態。只在潛在變項自己的宣告是 normal 或 multi_normal、而且參數不含 u 時能用
      lk <- Filter(\(k) ir$decls[[k]]$target %in% sr_core, stoch_k)
      if (length(lk) != 1L || length(sr_core) != 1L) gen_stop("latent = \"std\" needs one quadrature() variable with one distribution statement")
      dl <- ir$decls[[lk]]
      cl <- ctxs[[as.character(lk)]]
      if (isTRUE(dl$truncated) || !dl$dist %in% c("dnorm", "dmnorm")) gen_stop("latent = \"std\" needs a normal or multi_normal latent variable")
      al <- lapply(lapply(ir_dist_args(dl), expand_ranges, env = const_env), cmp, ctx = cl)
      if (any(vapply(al, `[[`, logical(1), "u"))) gen_stop("latent = \"std\": the distribution of the latent variable depends on the latent variable")
      lhs <- dl$lhs
      el <- elems(dl$target, if (is.name(lhs)) list() else as.list(lhs)[-(1:2)], cl)
      kk <- matrix(lat_k[[dl$target]][full_rows(el, cl)], cl$n)
      if (dl$dist == "dnorm") {
        if (!cl$full || cl$R != d_u || ncol(kk) != 1L || any(kk[, 1L] != cl$pos) || al$mean$vec || al$sd$vec) gen_stop("latent = \"std\": unexpected layout of the latent variable")
        fm <- al$mean$f
        fs <- al$sd$f
        theta_f <- \(E, u) u * fs(E) + fm(E)
      } else {
        if (cl$R != 1L || !cl$full || ncol(kk) != d_u || any(kk != rep(seq_len(d_u), each = cl$n)) || !isTRUE(al$cov$mat)) gen_stop("latent = \"std\": unexpected layout of the latent variable")
        fm <- al$mean$f
        fc <- al$cov$f
        sq <- al$mean$rowd
        theta_f <- function(E, u) {
          m <- fm(E)
          if (sq) m <- m$squeeze(3L)
          torch::torch_matmul(u, torch::linalg_cholesky(fc(E))$t()) + m
        }
      }
      std_term <- \(u) u$pow(2)$sum(3L) * (-0.5) - 0.5 * d_u * log(2 * pi)
      stoch_k <- setdiff(stoch_k, lk)
    }
    build_all <- function() Filter(Negate(is.null), lapply(stoch_k, \(k) build_decl(k, ctxs[[as.character(k)]])))
    class_f <- NULL
    class_mask <- NULL
    if (length(bf_folds) > 0L) {
      all_bf_decls <- unique(unlist(lapply(bf_folds, `[[`, "decls"), use.names = FALSE))
      core_k <- setdiff(stoch_k, all_bf_decls)
      core_f <- Filter(Negate(is.null), lapply(core_k, \(k) build_decl(k, ctxs[[as.character(k)]])))
      leaf_fs <- lapply(bf_folds, function(lf) {
        bf_k <- intersect(stoch_k, lf$decls)
        s_dims <- dims_of(lf$spec)
        bf_node_f <- lapply(seq_len(lf$q), function(m) {
          sv <- array(lf$nodes[m], if (length(s_dims) > 1L) s_dims else lf$n_units)
          assign(lf$spec, sv, envir = static_env)
          Filter(Negate(is.null), lapply(bf_k, \(k) build_decl(k, ctxs[[as.character(k)]])))
        })
        lw_t <- tt(lf$log_w)$reshape(c(1L, 1L, 1L, lf$q))
        slim(function(E) {
          parts <- lapply(bf_node_f, function(fl) {
            acc <- fl[[1L]](E)
            if (length(fl) > 1L) for (j in 2:length(fl)) acc <- acc + fl[[j]](E)
            acc
          })
          (torch::torch_stack(torch::torch_broadcast_tensors(parts), dim = 4L) + lw_t)$logsumexp(4L)$sum(3L)
        })
      })
      decl_f <- c(core_f, leaf_fs)
    } else if (is.null(mz)) {
      decl_f <- build_all()
    } else {
      zk <- mz$z_decl
      if (!zk %in% stoch_k) {
        cz <- make_ctx(zk, in_sr)
        if (is.null(cz)) gen_stop("the enumerated variable has no rows in the units")
        ctxs[[as.character(zk)]] <- cz
        stoch_k <- c(zk, stoch_k)
      }
      z_dims <- dims_of(mz$z)
      z_obs_vals <- as.numeric(ir$values[[mz$z]])
      z_obs_flag <- as.logical(ir$observed[[mz$z]])
      is_1d_multi <- isTRUE(mz$multi) && is.matrix(mz$state_tab) && ncol(mz$state_tab) == 1L
      has_obs_z <- (!isTRUE(mz$multi) || is_1d_multi) && length(z_obs_flag) == n_unit && any(z_obs_flag)
      class_f <- lapply(seq_len(mz$n_class), function(cl) {
        zv <- if (isTRUE(mz$multi)) {
          if (length(z_dims) <= 1L && is_1d_multi) {
            rep(mz$state_tab[cl, 1L], length(ir$values[[mz$z]]))
          } else {
            matrix(rep(mz$state_tab[cl, ], each = z_dims[1L]), z_dims[1L])
          }
        } else {
          array(as.integer(cl), if (length(z_dims) > 1L) z_dims else length(ir$values[[mz$z]]))
        }
        assign(mz$z, zv, envir = static_env)
        build_all()
      })
      if (has_obs_z) {
        class_mask <- lapply(seq_len(mz$n_class), function(cl) {
          cl_val <- if (is_1d_multi) as.numeric(mz$state_tab[cl, 1L]) else as.numeric(cl)
          m_v <- ifelse(z_obs_flag & (z_obs_vals != cl_val), 0, 1)
          add_data(m_v)
        })
      }
      decl_f <- class_f[[1L]]
    }
    if (length(decl_f) == 0L && is.null(std_term)) gen_stop("no rows belong to the units")

    ninf_t <- tt(-Inf)
    pad_key <- if (!is.null(unit_pad)) add_data(unit_pad)
    lj_of <- function(decl_f, mask_key = NULL) slim(function(par, u, dat) {
      E <- new_E(par, dat)
      E$draw <- dat[["draw__"]]
      E$th <- theta_f(E, u)
      out <- if (!is.null(std_term)) std_term(u) else u$narrow(3L, 1L, 1L)$squeeze(3L) * 0
      for (f in decl_f) out <- out + f(E)
      if (!is.null(pad_key)) out <- out - 0.5 * ((u$pow(2) + log(2 * pi)) * dat[[pad_key]]$unsqueeze(2L))$sum(3L)
      if (!is.null(mask_key)) out <- torch::torch_where(dat[[mask_key]]$unsqueeze(2L) > 0.5, out, ninf_t)
      out
    })
    lj <- if (is.null(class_f)) {
      lj_of(decl_f)
    } else {
      lapply(seq_along(class_f), \(cl) lj_of(class_f[[cl]], if (!is.null(class_mask)) class_mask[[cl]]))
    }
    lj_list <- if (is.function(lj)) list(lj) else lj
  }
  # 自然尺度：外層參數換回模式裡的尺度（exp、logistic 等，同 prog$unpack()），只留要估計的元素。給 lumos_report() 用
  # 另外加上由外層參數算出來的決定性變數（例如 lkj_corr 的相關矩陣 R）：不依賴 ψ、元素不超過 400 個的才列
  phi_entries <- prog$entries
  tr_plan_all <- ir$layer$transform %||% list()
  fixed_meta <- lapply(stats::setNames(fx, fx), \(v) {
    e <- phi_entries[[v]]
    tr <- tr_plan_all[[v]]
    kind <- e$kind %||% tr$kind %||% "identity"
    list(
      kind = kind,
      dims = as.integer(dims_of(v)),
      est_idx = as.integer(e$est_idx %||% seq_len(prod(dims_of(v)))),
      n_par = par0[[v]]$numel(),
      tr_info = if (!is.null(tr) && kind %in% c("simplex", "ordered", "pd")) tr$info else NULL,
      held = if (length(held_at[[v]])) replace(rep(NA_real_, length(ir$values[[v]])), held_at[[v]], as.numeric(ir$values[[v]])[held_at[[v]]])
    )
  })
  nat_idx <- lapply(stats::setNames(fx, fx), \(v) {
    ix <- phi_entries[[v]]$est_idx
    # fix() 固定的元素照位置列在裡面，種類是 "fixed"：值是固定值，標準誤 0，不算參數
    if (is.null(ix) || length(ix) == 0L) seq_len(prod(dims_of(v))) else sort(as.integer(union(ix, held_at[[v]])))
  })
  # 整個變數都固定的也列出來（元素太多的不列，例如每個人的能力）
  held_out <- held_all[vapply(held_all, \(v) length(ir$values[[v]]) <= 400L, logical(1))]
  det_val <- function(par) new_E(par)$val[det_all]
  derived <- character()
  if (length(det_all) > 0L) {
    derived <- tryCatch({
      pg <- lapply(par0, \(t) t$detach()$clone()$requires_grad_(TRUE))
      dv <- torch::with_enable_grad(det_val(pg))
      Filter(function(v) {
        if (dv[[v]]$numel() > 400L || !dv[[v]]$requires_grad) return(FALSE)
        if (length(psi) == 0L) return(TRUE)
        gp <- torch::autograd_grad(dv[[v]]$sum(), unname(pg[psi]), retain_graph = TRUE, allow_unused = TRUE)
        all(vapply(gp, torch::is_undefined_tensor, logical(1)))
      }, det_all)
    }, error = \(e) character())
  }
  nat_it <- lapply(nat_idx, tl)
  held_val <- lapply(stats::setNames(held_out, held_out), \(v) tt(as.numeric(ir$values[[v]])))
  natural <- slim(function(par) {
    val <- new_E(par)$val
    c(lapply(stats::setNames(fx, fx), \(v) val[[v]]$index_select(1L, nat_it[[v]])), val[derived], held_val)
  })
  # 元素名稱：v[1]、v[2,3]。那一軸有標籤（索引它的因子的水準，或 coords）時用標籤：v[item08]
  axis_labels <- prog$meta$tr$labels %||% list()
  el_names <- function(v, ix) {
    dm <- dims_of(v)
    if (prod(dm) == 1L) return(v)
    sub <- if (length(dm) > 1L) arrayInd(ix, dm) else matrix(as.integer(ix), ncol = 1L)
    lb <- axis_labels[[v]]
    parts <- lapply(seq_along(dm), function(a) {
      l <- if (length(lb) >= a) lb[[a]]
      if (is.character(l) && length(l) == dm[a]) l[sub[, a]] else as.character(sub[, a])
    })
    sprintf("%s[%s]", v, do.call(paste, c(parts, sep = ",")))
  }
  nat_names <- c(unlist(lapply(fx, \(v) el_names(v, nat_idx[[v]]))), unlist(lapply(c(derived, held_out), \(v) el_names(v, seq_len(prod(dims_of(v)))))))
  nat_kind <- c(unlist(lapply(fx, \(v) ifelse(nat_idx[[v]] %in% held_at[[v]], "fixed", "outer"))),
    unlist(lapply(derived, \(v) ifelse(seq_len(prod(dims_of(v))) %in% held_at[[v]], "fixed", "derived"))),
    rep("fixed", sum(vapply(held_out, \(v) length(ir$values[[v]]), integer(1)))))
  nat_shape <- c(
    lapply(stats::setNames(fx, fx), \(v) if (length(nat_idx[[v]]) == prod(dims_of(v))) as.integer(dims_of(v)) else length(nat_idx[[v]])),
    lapply(stats::setNames(c(derived, held_out), c(derived, held_out)), \(v) as.integer(dims_of(v))),
    lapply(stats::setNames(psi, psi), \(v) as.integer(dims_of(v)))
  )
  dat_t <- lapply(store$data, tt)
  if (n_unit > 0L && length(dat_t) == 0L) dat_t <- list(x0 = torch::torch_ones(c(n_unit, 1L), dtype = dt64()))
  rows_per <- if (length(stoch_k) > 0L) vapply(ctxs[as.character(stoch_k)], \(cx) cx$R, numeric(1)) else numeric(0)
  sr_ad <- prog$meta$sr_adaptive
  if (!is.null(bf_fold)) {
    sr_ad <- gp$rules[[bf_fold$gen]]$points
  } else if (!is.null(sr_ad) && (length(sr_ad) > 1L || anyNA(sr_ad))) {
    sr_ad <- if (all(is.na(sr_ad))) NULL else max(sr_ad, na.rm = TRUE)
  }
  pts_out <- if (d_u > 0L) as.integer(points %||% sr_ad %||% default_quad_points(d_u)) else 1L
  lo_out <- prog$lower
  hi_out <- prog$upper
  info_out <- list(rows_max = rows_per,
    full = if (length(stoch_k) > 0L) vapply(ctxs[as.character(stoch_k)], \(cx) cx$full, logical(1)) else logical(0),
    cells = if (length(dat_t) > 0L) sum(vapply(dat_t, \(t) t$numel(), numeric(1))) else 0)
  # 觀測數（nobs()、BIC() 用）：有觀測的隨機列數；bayes：目標含先驗與 Jacobian（MAP），logLik() 據此警告
  # fix(as_data = TRUE) 的固定值是超參數的資料，不是觀測，不算進 n
  obs_rows <- ir$row_stoch & ir$row_obs
  if (length(held_data)) obs_rows <- obs_rows & !vapply(ir$decls, \(d) d$target %in% held_data, logical(1))[ir$row_decl]
  n_obs <- as.integer(sum(obs_rows))
  n_held <- if (length(held)) gen_held_nobs(ir, held, row_unit, n_unit, n_obs, psi, lay, obs_rows)
  # 只有固定的元素讀到的外層參數元素（那一組的效果全部固定時的 SD）：沒有資料，說出是哪一個
  idle <- unlist(lapply(intersect(unlist(lapply(held, `[[`, "unknown")), fx), \(v) {
    at <- setdiff(ir$layer$idx[[v]], held_at[[v]])
    child_rows <- setdiff(which(ir$row_stoch & ir$layer$row_in_obj), ir$def[[v]])
    at <- at[!ir$def[[v]][at] %in% jaba.ir::ir_ancestors(ir, child_rows)]
    if (length(at)) el_names(v, at)
  }))
  bayes_out <- isTRUE(prog$bayes)
  gp_slim <- list(
    est_vars = gp$est_vars,
    rules = gp$rules,
    buckets = gp$buckets,
    decl_scope = gp$decl_scope,
    active_decls = gp$active_decls,
    elim_tree = c(
      gp$elim_tree[intersect(c("kind", "vars", "gen", "spec", "specs", "n_person", "n_units", "dim", "has_discrete", "cont_vars", "disc_vars"), names(gp$elim_tree))],
      if (length(bf_folds) > 0L) list(folded_spec = vapply(bf_folds, `[[`, character(1), "spec"),
        folded_points = vapply(bf_folds, `[[`, integer(1), "q"))
    ),
    nz_pattern = gp$nz_pattern,
    cse_count = length(gp$cse %||% list())
  )
  graph_data <- tryCatch(jaba.ir::ir_graph_data(gp), error = \(e) NULL)
  # 由靜態 IR 直接算出 ψ 的元素級稀疏型樣（精簡三元組），涵蓋 d = 0（供 lumos 略過擾動點稠密 H 探測）
  # 與 d >= 1（消去每單位 θ_i 後，同單位觸及之 ψ 元素形成道德圖 clique，並推導稀疏 Cholesky 型樣供 CVI 用）
  psi_nz_pattern <- if (length(psi) > 0L) {
    outer_ids <- if (length(outer_k) > 0L) vapply(outer_k, `[[`, integer(1), "k") else integer(0)
    gen_psi_nz_pattern(
      ir, psi,
      active_decls = union(outer_ids, block_k),
      row_unit = if (d_u > 0L || !is.null(mz)) row_unit
    )
  }
  psi_chol_pattern <- if (length(psi) > 0L) {
    q_psi <- sum(vapply(psi, \(v) length(ir$values[[v]]), integer(1)))
    gen_psi_chol_pattern(psi_nz_pattern, q_psi)
  }
  out <- list(d = d_u, points = pts_out, psi = psi, data = dat_t, par = par0,
    lj = lj, prior = prior, prior_stacked = prior_stacked, outer_rows = outer_rows, outer_rows_of = row_of,
    # lumos 的尺度轉換介面：自然尺度、fixed 的未受限尺度、名稱與種類、形狀與攤平順序
    transform = list(to_natural = natural, to_unconstrained = slim(function(fixed) gen_to_unconstrained(fixed, fixed_meta, psi)),
      names = nat_names, kinds = nat_kind, shapes = nat_shape, order = "col"),
    n_unit = n_unit, lower = lo_out, upper = hi_out, latent = latent,
    fixed_meta = fixed_meta, held_notes = gen_held_notes(held, prog$meta$held_lost, names(outer$info$slope), idle, bayes_out, outer$info$by_fix), held_how = held_how, n_held = n_held, psi_held = lapply(psi_held, `[[`, "at"), unit_held = unit_held, info = info_out, n_obs = n_obs, bayes = bayes_out, jacobian = bayes_out && use_jac,
    outer_info = outer$info, graph_plan = gp_slim, graph_data = graph_data, nz_pattern = gp$nz_pattern,
    obs_summary = obs_summary, bends = bent, bends_outer = bent_outer,
    psi_nz_pattern = psi_nz_pattern, psi_chol_pattern = psi_chol_pattern,
    psi_method = prog$meta$psi_method %||% "laplace",
    cvi_psi_vars = prog$meta$cvi_psi_vars %||% character(),
    marks = prog$meta$marks %||% character(),
    rules = gp$rules, vi_vars = prog$meta$vi_vars %||% character(),
    # cut()：聯合擬合要停下（jaba_fit_once()）；classes：各類起始值相同時重新出發（class_starts.R）
    cut = prog$meta$cut, classes = if (!is.null(mz)) gen_class_info(ir, mz, prog, fx, new_E))
  # 含 Jacobian 的目標：有界限的參數也換到沒有界限的尺度
  if (isTRUE(out$jacobian)) {
    out <- gen_unbound(out)
    par0 <- out$par
    prior <- out$prior
    lj_list <- if (is.function(out$lj)) list(out$lj) else out$lj %||% list()
  }
  if (check) {
    if (!is.null(prior) && !is.finite(as.numeric(torch::with_no_grad(prior(par0))))) {
      gen_stop("the outer part of the objective is not finite at the starting values")
    }
    if (d_u == 0L && length(lj_list) > 0L) {
      n_chk <- min(n_unit, 3L)
      u_chk <- torch::torch_zeros(c(n_chk, 1L, 1L), dtype = dt64())
      d_chk <- lapply(dat_t, \(t) t$narrow(1L, 1L, n_chk))
      rs <- lapply(lj_list, \(lj1) torch::with_no_grad(lj1(par0, u_chk, d_chk)$squeeze(2L)))
      tot <- if (length(rs) == 1L) rs[[1L]] else torch::torch_logsumexp(torch::torch_stack(rs, dim = 2L), dim = 2L)
      if (!all(is.finite(as.numeric(tot$cpu())))) gen_stop("the generated function is not finite at the starting values (give `inits`)")
    } else for (lj1 in lj_list) {
      # 建好先在兩種大小上各算一次：形狀要是 [n, S]、值要有限。寫死單位數或節點數的寫法在這裡就會出錯
      for (sh in list(c(min(n_unit, 3L), 2L), c(min(n_unit, 2L), 3L))) {
        r <- torch::with_no_grad(lj1(par0, torch::torch_zeros(c(sh[1L], sh[2L], d_u), dtype = dt64()) + 0.1, lapply(dat_t, \(t) t$narrow(1L, 1L, sh[1L]))))
        if (!identical(as.integer(r$shape), as.integer(sh))) gen_stop("the generated function returns shape [", paste(r$shape, collapse = ", "), "], not [n, S]")
      }
      # lumos 的錄製：錄一次，換一組人數與節點數重播，要和 R 的值相同。不同就拒絕（式子裡有東西把大小記成了常數）
      # 沒有 C++ 引擎時（Windows）lumos 用 R 引擎，不錄製，只查值是不是有限
      if (requireNamespace("lumos", quietly = TRUE)) {
        np <- length(par0)
        flat <- function(...) {
          a <- list(...)
          lj1(stats::setNames(a[seq_len(np)], names(par0)), a[[np + 1L]], stats::setNames(a[-seq_len(np + 1L)], names(dat_t)))
        }
        inp <- function(n, s) {
          c(lapply(unname(par0), \(t) t$detach()$clone()$requires_grad_(TRUE)),
            list(torch::torch_linspace(-0.7, 0.9, n * s * d_u, dtype = dt64())$reshape(c(n, s, d_u))$requires_grad_(TRUE)),
            lapply(unname(dat_t), \(t) t$narrow(1L, 1L, n)))
        }
        engine <- lumos::lumos_ad_available()
        tp <- if (engine) tryCatch(lumos::lumos_tape(flat, inp(min(n_unit, 3L), 2L), check = TRUE), error = \(e) gen_stop("the generated function cannot be recorded: ", conditionMessage(e)))
        x <- inp(min(n_unit, 2L), 3L)
        a <- if (engine) tryCatch(as.numeric(do.call(tp, x)$detach()), error = \(e) gen_stop("the recording keeps the number of units or nodes: ", conditionMessage(e)))
        b <- as.numeric(do.call(flat, x)$detach())
        if (!all(is.finite(b))) gen_stop("the generated function is not finite at the starting values (give `inits`)")
        if (engine && (length(a) != length(b) || !isTRUE(max(abs(a - b) / (1 + abs(b))) < 1e-9))) gen_stop("the recording replayed at another size differs from the function")
      }
    }
  }
  out
}

# 將自然尺度的 fixed 具名 list 轉成未受限尺度（給 jaba_fit(..., fixed = ...) 用）
gen_to_unconstrained <- function(fixed_nat, fixed_meta, psi = character()) {
  if (is.null(fixed_nat) || length(fixed_nat) == 0L) return(NULL)
  if (!is.list(fixed_nat) || is.null(names(fixed_nat)) || any(names(fixed_nat) == "")) {
    stop("jaba: fixed must be a named list", call. = FALSE)
  }
  th_nm <- names(fixed_meta)
  bad <- setdiff(names(fixed_nat), th_nm)
  if (length(bad)) {
    stop("jaba: fixed names that are not outer parameters (psi cannot be fixed): ",
      paste(bad, collapse = ", "), call. = FALSE)
  }
  out <- list()
  for (nm in names(fixed_nat)) {
    v_in <- fixed_nat[[nm]]
    if (is.null(v_in)) next
    fm <- fixed_meta[[nm]]
    v <- as.numeric(v_in)
    kind <- fm$kind %||% "identity"
    # fix() 固定的元素不是參數：給了別的值時停下
    if (length(v) == length(fm$held) && any(!is.na(v) & !is.na(fm$held) & abs(v - fm$held) > 1e-8)) {
      stop(sprintf("jaba: fixed$%s has a value for an element that fix() in the model holds at another value", nm), call. = FALSE)
    }
    if (kind %in% c("identity", "log", "logit")) {
      n_full <- prod(fm$dims)
      if (length(v) == fm$n_par) {
        vv <- v
      } else if (length(v) == n_full && length(fm$est_idx) == fm$n_par) {
        vv <- v[fm$est_idx]
      } else {
        stop("jaba: fixed$", nm, " must have ", fm$n_par, " values (NA for free elements)", call. = FALSE)
      }
      sel <- !is.na(vv)
      if (any(sel)) {
        if (any(!is.finite(vv[sel]))) {
          stop("jaba: fixed$", nm, " contains non-finite values", call. = FALSE)
        }
        if (kind == "log") {
          if (any(vv[sel] <= 0)) {
            stop("jaba: fixed$", nm, " is on a positive (log) scale; values must be > 0", call. = FALSE)
          }
          vv[sel] <- log(vv[sel])
        } else if (kind == "logit") {
          if (any(vv[sel] <= 0 | vv[sel] >= 1)) {
            stop("jaba: fixed$", nm, " is on a probability (logit) scale; values must be strictly in (0, 1)", call. = FALSE)
          }
          vv[sel] <- stats::qlogis(vv[sel])
        }
      }
      out[[nm]] <- vv
    } else if (kind %in% c("simplex", "ordered", "pd")) {
      if (all(is.na(v))) {
        out[[nm]] <- rep(NA_real_, fm$n_par)
      } else if (any(is.na(v))) {
        stop("jaba: partial elementwise `fixed` on `", nm, "` (", kind,
          " constraint) is not supported; fix the entire variable or parameterize elementwise", call. = FALSE)
      } else {
        if (length(v) != prod(fm$dims)) {
          stop("jaba: fixed$", nm, " must have ", prod(fm$dims), " natural-scale values to fix the entire ", kind, " parameter", call. = FALSE)
        }
        if (any(!is.finite(v))) stop("jaba: fixed$", nm, " contains non-finite values", call. = FALSE)
        raw_th <- value_tr[[kind]]$forward(array(v, fm$dims), fm$tr_info, nm)
        if (length(raw_th) != fm$n_par) {
          stop("jaba: fixed$", nm, " transformed length (", length(raw_th), ") does not match parameter length (", fm$n_par, ")", call. = FALSE)
        }
        out[[nm]] <- as.numeric(raw_th)
      }
    } else {
      stop("jaba: unsupported fixed transform kind `", kind, "` on `", nm, "`", call. = FALSE)
    }
  }
  out
}

# laplace() 變數（ψ 層，原尺度）的起點：0 落在支撐外時（正值分配、截斷區間）改用內點，否則起點的對數密度就是 -Inf。
# 正值支撐取 1；T(., lo, hi) 取 (lo + hi) / 2，單邊取 lo + 1 或 hi - 1（2026-12-20 審查 P0-6）
psi_start <- function(ir, v) {
  ks <- unique(ir$row_decl[jaba.ir::ir_var_rows(ir, v)])
  ks <- ks[vapply(ks, \(k) identical(ir$decls[[k]]$type, "stoch"), logical(1))]
  if (length(ks) == 0L) return(0)
  d <- ir$decls[[ks[1L]]]
  if (isTRUE(d$truncated)) {
    rl <- as.list(d$rhs)
    num <- function(z) {
      if (is.null(z) || (is.symbol(z) && !nzchar(as.character(z)))) return(NA_real_)
      out <- tryCatch(as.numeric(eval(z, c(ir$inputs, ir$values), baseenv()))[1L], error = \(e) NA_real_)
      if (length(out) == 1L) out else NA_real_
    }
    lo <- num(rl[["lower_"]])
    hi <- num(rl[["upper_"]])
    if (is.finite(lo) && is.finite(hi)) return((lo + hi) / 2)
    if (is.finite(lo)) return(if (lo < 0) 0 else lo + 1)
    if (is.finite(hi)) return(if (hi > 0) 0 else hi - 1)
    return(0)
  }
  if (d$dist %in% positive_dists) return(1)
  if (identical(d$dist, "dbeta")) return(0.5)
  0
}

# 從 IR 靜態計算 d = 0 + laplace() 的元素級 ψ 稀疏型樣 list(q, i, j)（僅存上三角非對角對；對角由 lumos 補齊）。
# 支援決定性中介節點展開、多變量宣告（同列定義多個 ψ）以及 enumerate() 同單位 logsumexp 耦合。
gen_psi_nz_pattern <- function(ir, psi, active_decls, row_unit = NULL, max_q = 5000L, max_pairs = 200000L) {
  if (length(psi) == 0L) return(NULL)
  lens_v <- vapply(psi, \(v) length(ir$values[[v]]), integer(1))
  q <- sum(lens_v)
  if (q < 2L || q > max_q) return(NULL)
  psi_off <- stats::setNames(c(0L, cumsum(lens_v)[-length(lens_v)]), psi)
  r_parts <- list()
  p_parts <- list()
  for (v in psi) {
    d <- ir$def[[v]]
    if (!is.null(d)) {
      ok <- !is.na(d)
      if (any(ok)) {
        r_parts[[length(r_parts) + 1L]] <- as.integer(d[ok])
        p_parts[[length(p_parts) + 1L]] <- as.integer(psi_off[[v]] + which(ok))
      }
    }
  }
  sel <- ir$reads$var %in% psi
  if (any(sel)) {
    r_parts[[length(r_parts) + 1L]] <- as.integer(ir$reads$row[sel])
    p_parts[[length(p_parts) + 1L]] <- as.integer(unname(psi_off[ir$reads$var[sel]]) + as.integer(ir$reads$elem[sel]))
  }
  if (length(r_parts) == 0L) return(list(q = as.integer(q), i = integer(0), j = integer(0)))
  r <- unlist(r_parts, use.names = FALSE)
  p <- unlist(p_parts, use.names = FALSE)
  n_rows <- length(ir$row_decl)
  dedup_rp <- function(rr, pp) {
    if (length(rr) <= 1L) return(list(r = rr, p = pp))
    k <- (as.numeric(rr) - 1) * q + pp
    keep <- !duplicated(k)
    list(r = rr[keep], p = pp[keep])
  }
  dp <- dedup_rp(r, p)
  r <- dp$r
  p <- dp$p
  # 經由決定性列往下傳遞 ψ 相依，碰到隨機列即停
  if (any(!ir$row_stoch[r])) {
    kids <- jaba.ir::ir_adjacency(ir, "down")
    seen_k <- (as.numeric(r) - 1) * q + p
    det_idx <- which(!ir$row_stoch[r])
    cur_r <- r[det_idx]
    cur_p <- p[det_idx]
    max_steps <- length(ir$decls) + 5L
    for (step in seq_len(max_steps)) {
      if (length(cur_r) == 0L) break
      ks <- kids[cur_r]
      ln <- lengths(ks)
      if (!any(ln > 0L)) break
      nr <- unlist(ks, use.names = FALSE)
      np <- rep(cur_p, ln)
      nk <- (as.numeric(nr) - 1) * q + np
      is_new <- !duplicated(nk) & !(nk %in% seen_k)
      if (!any(is_new)) break
      nr <- nr[is_new]
      np <- np[is_new]
      seen_k <- c(seen_k, nk[is_new])
      r <- c(r, nr)
      p <- c(p, np)
      det_new <- !ir$row_stoch[nr]
      cur_r <- nr[det_new]
      cur_p <- np[det_new]
    }
  }
  active_row <- ir$row_stoch & (ir$row_decl %in% active_decls) & (ir$layer$row_layer != "out")
  keep <- active_row[r]
  if (!any(keep)) return(list(q = as.integer(q), i = integer(0), j = integer(0)))
  grp <- r[keep]
  p <- p[keep]
  if (!is.null(row_unit)) {
    in_u <- !is.na(row_unit[grp])
    if (any(in_u)) grp[in_u] <- n_rows + as.integer(row_unit[grp[in_u]])
  }
  ord <- order(grp, p)
  grp <- grp[ord]
  p <- p[ord]
  if (length(grp) > 1L) {
    dup <- c(FALSE, (grp[-1L] == grp[-length(grp)]) & (p[-1L] == p[-length(p)]))
    if (any(dup)) {
      grp <- grp[!dup]
      p <- p[!dup]
    }
  }
  rl <- rle(grp)
  lens <- rl$lengths
  if (all(lens <= 1L)) return(list(q = as.integer(q), i = integer(0), j = integer(0)))
  if (any(lens > q / 2)) return(NULL)
  ends <- cumsum(lens)
  starts <- ends - lens + 1L
  ii_list <- list()
  jj_list <- list()
  is2 <- which(lens == 2L)
  if (length(is2) > 0L) {
    s2 <- starts[is2]
    ii_list[[1L]] <- p[s2]
    jj_list[[1L]] <- p[s2 + 1L]
  }
  is3 <- which(lens >= 3L)
  if (length(is3) > 0L) {
    # 先對相同 ψ 集合去重，避免大量觀測重複組裝同一組高元對
    seen_set <- new.env(parent = emptyenv())
    n_acc <- if (length(ii_list)) length(ii_list[[1L]]) else 0L
    for (g_idx in is3) {
      sub_p <- p[starts[g_idx]:ends[g_idx]]
      sig <- paste(sub_p, collapse = ",")
      if (exists(sig, envir = seen_set, inherits = FALSE)) next
      assign(sig, TRUE, envir = seen_set)
      k <- length(sub_p)
      n_add <- k * (k - 1L) / 2L
      n_acc <- n_acc + n_add
      if (n_acc > max_pairs * 4L) return(NULL)
      ii_list[[length(ii_list) + 1L]] <- rep(sub_p[-k], times = seq.int(k - 1L, 1L, by = -1L))
      jj_list[[length(jj_list) + 1L]] <- unlist(lapply(seq.int(2L, k), \(t) sub_p[t:k]), use.names = FALSE)
    }
  }
  ii <- unlist(ii_list, use.names = FALSE)
  jj <- unlist(jj_list, use.names = FALSE)
  if (length(ii) > 1L) {
    pk <- (as.numeric(ii) - 1) * q + jj
    keep_p <- !duplicated(pk)
    ii <- ii[keep_p]
    jj <- jj[keep_p]
  }
  if (length(ii) > max_pairs) return(NULL)
  list(q = as.integer(q), i = as.integer(ii), j = as.integer(jj))
}

# 委派給 lumos::cvi_resolve_chol_pattern（消除 jaba.torch 與 lumos 的重複實作）
gen_psi_chol_pattern <- function(nz, q, max_dense_q = 250L) {
  q <- as.integer(q)
  if (length(q) != 1L || is.na(q) || q < 1L) return(NULL)
  if (is.null(nz) && q > max_dense_q) return(NULL)
  if (!requireNamespace("Matrix", quietly = TRUE) && !is.null(nz) && q > max_dense_q) return(NULL)
  getFromNamespace("cvi_resolve_chol_pattern", "lumos")(NULL, nz, q, max_dense_q = max_dense_q)
}

# 一個宣告的列與單位的對照（n、unit、pos、R、full、per、nu、outer、sub）。只在建立時用，產生的閉包不拿它
ctx_env <- function(x) list2env(x, parent = emptyenv())

# 外層參數：未受限尺度的參數向量 par、自然支撐的界限 lower／upper，與把 par 拆回各變數自然尺度值的 unpack()。
# 轉換的種類照 ir$layer$transform：identity、log、logit、simplex、ordered、pd。|> fix() 固定的元素是常數，不在 par 裡。
# 轉換本身用 lumos 的 bijector。torch 的小建構子（dt64、tt、tl）也放這裡，全套件共用。

`%||%` <- function(x, y) if (is.null(x)) y else x
dt64 <- function() torch_float64()
# 一律 $clone()：R torch 的 torch_tensor(<矩陣>) 有一維是 1 時借用 R 的記憶體，暫存被回收後張量變成垃圾值
tt <- function(x) torch_tensor(x, dtype = dt64())$clone()
tl <- function(x) torch_tensor(as.integer(x), dtype = torch_long())$clone()

# IR → 外層參數規格：par、lower、upper、bayes、unpack、entries，與 meta$ir
gen_program <- function(ir) {
  tr_plan <- ir$layer$transform %||% list()
  fixed <- names(tr_plan)
  bayes <- isTRUE(ir$layer$bayes)
  par_vec <- numeric(0)
  par_names <- character(0)
  entries <- list()
  const_vals <- numeric(0)
  add_const <- function(x) {
    if (length(x) == 0L) return(integer(0))
    const_vals <<- c(const_vals, x)
    length(const_vals) - length(x) + seq_along(x)
  }
  add_par <- function(v, x) {
    pos <- length(par_vec) + seq_along(x)
    par_vec <<- c(par_vec, x)
    par_names <<- c(par_names, rep(v, length(x)))
    pos
  }
  for (v in fixed) {
    kind <- tr_plan[[v]]$kind
    info <- tr_plan[[v]]$info
    val0 <- ir$values[[v]]
    dims <- ir$vars[[v]]$dims %||% length(val0)
    n_tot <- length(val0)
    if (kind %in% c("identity", "log", "logit")) {
      est_idx <- as.integer(info$idx)
      raw_th <- value_tr[[kind]]$forward(val0, info, v)
      pos <- add_par(v, raw_th)
      e <- list(kind = kind, n_tot = n_tot, dims = dims, est_idx = est_idx, free_pos_t = tl(pos), unique_pos = pos)
      rem <- setdiff(seq_len(n_tot), est_idx)
      if (length(rem) > 0L) {
        e$rem_const_t <- tl(add_const(as.numeric(val0)[rem]))
        e$rem_ord_t <- tl(order(c(est_idx, rem)))
      }
      entries[[v]] <- e
    } else if (kind %in% c("simplex", "pd", "ordered")) {
      pos <- add_par(v, value_tr[[kind]]$forward(val0, info, v))
      # 每一塊在這個變數的參數裡佔的位置，與塊的元素在變數裡的位置
      n_th <- switch(kind, simplex = lengths(info$blocks) - 1L, ordered = lengths(info$blocks),
        pd = vapply(info$blocks, \(b) length(b$lt), integer(1)))
      out_pos <- unlist(if (kind == "pd") lapply(info$blocks, `[[`, "pos") else info$blocks)
      rem <- setdiff(seq_len(n_tot), out_pos)
      rem_c <- add_const(as.numeric(val0)[rem])
      ends <- cumsum(n_th)
      entries[[v]] <- list(kind = kind, positive = isTRUE(info$positive), n_tot = n_tot, dims = dims, blocks = info$blocks,
        blk_slices = lapply(seq_along(n_th), \(i) tl(ends[i] - n_th[i] + seq_len(n_th[i]))),
        out_ord_t = tl(order(c(out_pos, rem))), rem_const_t = if (length(rem_c) > 0L) tl(rem_c), free_pos_t = tl(pos))
    } else {
      stop("jaba.torch: unsupported transform kind `", kind, "` on `", v, "`", call. = FALSE)
    }
  }
  names(par_vec) <- par_names
  bounds <- gen_bounds(ir, entries, length(par_vec))
  # 起點在界限內
  par_vec <- pmin(pmax(par_vec, bounds$lower), bounds$upper)
  list(par = par_vec, lower = stats::setNames(bounds$lower, par_names), upper = stats::setNames(bounds$upper, par_names),
    bayes = bayes, entries = entries,
    unpack = gen_unpack(fixed, entries, if (length(const_vals) > 0L) tt(const_vals), bayes),
    meta = list(ir = ir))
}

# 自由參數的自然支撐（正值分配、dbeta、dunif、lower = 與 upper =）：界限往內縮 1e-8，再換到參數自己的尺度（log、logit）。
# 有序參數的界限沒有對應的 par 界限：不能忽略，停下
gen_bounds <- function(ir, entries, n_par) {
  lower <- rep(-Inf, n_par)
  upper <- rep(Inf, n_par)
  empty <- function(z) is.null(z) || (is.symbol(z) && !nzchar(as.character(z)))
  # 一個元素的自然尺度界限 c(lo, hi)
  natural <- function(v, el) {
    out <- c(-Inf, Inf)
    g <- ir$def[[v]][el]
    if (is.null(g) || is.na(g) || !isTRUE(ir$row_stoch[g])) return(out)
    dk <- ir$row_decl[g]
    d <- ir$decls[[dk]]
    r <- g - ir$gid0[dk]
    env <- list2env(c(ir$inputs, ir$values), parent = baseenv())
    if (ncol(d$grid) > 0L && r >= 1L && r <= nrow(d$grid)) {
      for (ax in seq_len(ncol(d$grid))) env[[colnames(d$grid)[ax]]] <- as.integer(d$grid[r, ax])
    }
    num <- function(z) tryCatch(as.numeric(eval(z, env))[1L], error = function(err) NA_real_)
    if (d$dist %in% c(positive_dists, "dbeta")) out[1L] <- 0
    if (identical(d$dist, "dbeta")) out[2L] <- 1
    if (identical(d$dist, "dunif")) {
      da <- ir_dist_args(d)
      lo <- num(da$min)
      hi <- num(da$max)
      if (is.finite(lo) && is.finite(hi) && hi > lo) out <- c(lo, hi) + c(1e-8, -1e-8) * (hi - lo)
    }
    if (isTRUE(d$truncated)) {
      va <- as.list(d$rhs)
      lo <- if (empty(va[["lower_"]])) NA_real_ else num(va[["lower_"]])
      hi <- if (empty(va[["upper_"]])) NA_real_ else num(va[["upper_"]])
      if (is.finite(lo)) out[1L] <- max(out[1L], lo + 1e-8)
      if (is.finite(hi)) out[2L] <- min(out[2L], hi - 1e-8)
    }
    out
  }
  for (v in names(entries)) {
    e <- entries[[v]]
    if (identical(e$kind, "ordered")) {
      b <- vapply(unlist(e$blocks), \(el) natural(v, el), numeric(2))
      if (any(b[2L, ] < Inf) || any(b[1L, ] > if (e$positive) 1e-7 else -Inf)) {
        gen_stop(sprintf(paste0("`%s` is ordered() and its prior has a bound (lower, upper or uniform()). This engine cannot keep ordered ",
          "parameters inside bounds. Leave out the bound, or use jaba::cond_gibbs()"), v))
      }
      next
    }
    if (!e$kind %in% c("identity", "log", "logit")) next
    for (ii in seq_along(e$unique_pos)) {
      b <- natural(v, e$est_idx[ii])
      lo <- b[1L]
      hi <- b[2L]
      if (lo > hi) gen_stop(sprintf("the bounds of the prior of `%s` leave no value for an element", v))
      p <- e$unique_pos[ii]
      if (e$kind == "log") {
        lo <- if (lo > 0) log(lo) else -Inf
        hi <- if (hi > 0) log(hi) else gen_stop(sprintf("the upper bound of `%s` is not above 0, and `%s` is positive", v, v))
      } else if (e$kind == "logit") {
        if (hi <= 0 || lo >= 1) gen_stop(sprintf("the bounds of `%s` leave no value between 0 and 1", v))
        lo <- if (lo > 0) stats::qlogis(lo) else -Inf
        hi <- if (hi < 1) stats::qlogis(hi) else Inf
      } else {
        # 沒有變換的正值參數
        if (lo == 0) lo <- 1e-8
        if (hi == 1) hi <- 1 - 1e-8
      }
      lower[p] <- lo
      upper[p] <- hi
    }
  }
  list(lower = lower, upper = upper)
}

# 外層參數向量 p_t（未受限尺度）→ 各變數的值（自然尺度，行優先攤平）與 bayes 時的 log|Jacobian|。
# 工廠函數：回傳的閉包只帶 fixed、entries、const_t、bayes，不帶 IR
gen_unpack <- function(fixed, entries, const_t, bayes) {
  force(fixed)
  force(entries)
  force(const_t)
  force(bayes)
  # 逐元素的轉換：回傳值與 log|Jacobian|
  scalar_tr <- function(kind, th) {
    if (kind == "log") return(list(x = torch::torch_exp(th), jac = torch::torch_sum(th)))
    if (kind == "logit") return(lumos::lumos_bijector_unit(th))
    list(x = th, jac = NULL)
  }
  function(p_t) {
    ph <- list()
    jac_t <- if (bayes) tt(0) else NULL
    add_jac <- function(j) if (bayes && !is.null(j)) jac_t <<- jac_t + j
    for (v in fixed) {
      e <- entries[[v]]
      if (e$kind %in% c("identity", "log", "logit")) {
        res <- scalar_tr(e$kind, p_t$index_select(1L, e$free_pos_t))
        vals <- res$x
        add_jac(res$jac)
        ph[[v]] <- if (is.null(e$rem_const_t)) vals else {
          torch::torch_cat(list(vals, const_t$index_select(1L, e$rem_const_t)), dim = 1L)$index_select(1L, e$rem_ord_t)
        }
      } else {
        th_all <- p_t$index_select(1L, e$free_pos_t)
        parts <- lapply(seq_along(e$blocks), function(b) {
          th <- th_all$index_select(1L, e$blk_slices[[b]])
          if (e$kind == "simplex") {
            res <- lumos::lumos_bijector_simplex(th)
          } else if (e$kind == "pd") {
            bi <- e$blocks[[b]]
            res <- lumos::lumos_bijector_pd(th, bi$p, bi$lt, bi$dg)
          } else {
            # ordered：第一個元素自由（positive 時取 exp），其餘是正的增量的累加
            m <- th$numel()
            first <- th$narrow(1L, 1L, 1L)
            res <- list(x = if (e$positive) torch::torch_exp(first) else first, jac = if (e$positive) torch::torch_sum(first))
            if (m > 1L) {
              rest <- th$narrow(1L, 2L, m - 1L)
              res$x <- torch::torch_cumsum(torch::torch_cat(list(res$x, torch::torch_exp(rest)), dim = 1L), dim = 1L)
              res$jac <- if (is.null(res$jac)) torch::torch_sum(rest) else res$jac + torch::torch_sum(rest)
            }
          }
          add_jac(res$jac)
          res$x
        })
        if (!is.null(e$rem_const_t)) parts <- c(parts, list(const_t$index_select(1L, e$rem_const_t)))
        ph[[v]] <- torch::torch_cat(parts, dim = 1L)$index_select(1L, e$out_ord_t)
      }
    }
    list(ph = ph, jac_t = jac_t)
  }
}
