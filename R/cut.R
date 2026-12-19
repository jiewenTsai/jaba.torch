# 模組化估計（cut）：內嵌語法 b ~ normal(...) |> cut() 標記的參數 ψ 只由測量模組決定。
# 設計見讀書筆記 doc3（doc3_modular_design.md）§4。第一期只做兩步 ML（doc3 的 A、B）：
#   第一步：從同一份模式碼切出測量模組（§4.2 的規則），估 ψ̂ 與它的共變異 Σ₁₁；
#   第二步：ψ 移進 data，估其餘參數 β；
#   SE：預設 cut(se = "auto") 依獨立單位數在下列三種中選（cut_se_auto）。兩步修正 V₂ + V₂ H₂₁ Σ₁₁ H₁₂ V₂（"corrected"）、堆疊三明治（"sandwich"，doc3 §3.2）、
#   加上 Mancl–DeRouen 修正的三明治（"md"，doc3 §3.2b），或不修正（"naive"）。
# 為什麼內部一定是兩步：兩步估計解 ∂ℓ₁/∂ψ = 0 與 ∂ℓ/∂β = 0。若有單一目標函數同時給出這兩條，
# 交叉二階導數要對稱，即 ∂²ℓ/∂β∂ψ = 0（兩模組不耦合，cut 與完整模式本來就相同）。
# 修正 SE 的式子：第二步的估計方程 g(β, ψ) = 0 對 ψ 微分得 dβ̂/dψ = −V₂ H₂₁（V₂ = H₂₂⁻¹），
# 再用 delta method；兩步估計的通式見 Murphy & Topel (1985)，SAM 的同一個式子見
# Rosseel & Loh (2024, Psychological Methods)。這裡略去兩步分數的共變異（同一份資料時的交叉項，doc3 §3.2 的 C），
# 和 lavaan::sam(se = "twostep") 相同。

# cut() 的設定：se（method = "ml"）；draws、feedback、seed、mode（method = "bayes"）
# from：模組 1 只用哪些觀測（jaba.torch 任務 2，TD28 語法 (b)；jaba 沒有。lab/jaba_torch/eng_U1_cut_from.md）
cut_args <- c("se", "draws", "feedback", "seed", "from", "mode")

# 模式裡有沒有 |> cut()
dsl_has_cut <- function(model) {
  body <- model$expr
  if (!is.call(body) || !identical(body[[1]], as.name("{"))) return(FALSE)
  any(vapply(as.list(body)[-1], \(s) !is.null(cut_split(s)$cut), logical(1)))
}

# 一個敘述 → list(stmt = 拿掉 cut() 的敘述, cut = cut() 的引數（沒有 cut 是 NULL）)
# 支援任意順序組合管線（例如 |> cut() |> fix(...)、|> fix(...) |> cut()、|> tie(...) |> cut()）
cut_split <- function(s) {
  if (!is.call(s) || !identical(s[[1]], as.name("~"))) return(list(stmt = s, cut = NULL))
  rhs <- s[[3]]
  if (!cut_inside(rhs)) return(list(stmt = s, cut = NULL))
  wraps <- list()
  cur <- rhs
  cut_args_found <- NULL
  pipe_verbs <- c("cut", "fix", "tie", "ordered", "censor", names(dsl_methods), "integrate")
  while (is.call(cur) && is.name(cur[[1]]) && as.character(cur[[1]]) %in% pipe_verbs) {
    fn <- as.character(cur[[1]])
    if (fn == "cut") {
      if (!is.null(cut_args_found)) {
        stop(sprintf("jaba_model: `%s` repeats `|> cut()`", deparse1(s[[2]])), call. = FALSE)
      }
      args <- as.list(cur)[-(1:2)]
      nm <- names(args) %||% rep("", length(args))
      if (length(cur) < 2L || any(nm == "") || !all(nm %in% cut_args)) {
        stop(sprintf("jaba_model: write `%s ~ dist(...) |> cut()`; cut() takes %s", deparse1(s[[2]]),
          paste(paste(cut_args, "="), collapse = ", ")), call. = FALSE)
      }
      cut_args_found <- args
    } else {
      wraps <- c(list(cur), wraps)
    }
    cur <- cur[[2]]
  }
  if (is.null(cut_args_found)) {
    stop(sprintf("jaba_model: invalid cut() placement on `%s`", deparse1(s[[2]])), call. = FALSE)
  }
  rebuilt <- cur
  for (w in wraps) {
    w[[2]] <- rebuilt
    rebuilt <- w
  }
  s[[3]] <- rebuilt
  list(stmt = s, cut = cut_args_found)
}

cut_inside <- function(e) {
  if (!is.call(e)) return(FALSE)
  if (identical(e[[1]], as.name("cut"))) return(TRUE)
  any(vapply(as.list(e)[-1], cut_inside, logical(1)))
}

# 敘述右邊的分配呼叫（拿掉 quadrature()、laplace()、fix() 等管線）與包在外面的管線
cut_peel <- function(rhs) {
  wraps <- list()
  while (is.call(rhs) && is.name(rhs[[1]]) && !as.character(rhs[[1]]) %in% names(dsl_dists)) {
    wraps <- c(list(rhs), wraps)
    rhs <- rhs[[2]]
  }
  list(dist = rhs, wraps = wraps)
}

cut_wrap <- function(dist, wraps) {
  for (w in rev(wraps)) {
    w[[2]] <- dist
    dist <- w
  }
  dist
}

# 一個名稱有沒有出現在式子裡
uses_any <- function(e, names) any(all.vars(e) %in% names)

# 式子裡 op（"*" 或 "+"/"-"）的兩邊：一邊含 a 的名稱、另一邊含 b 的名稱時，回傳 b 那一邊的名稱
paired_names <- function(e, ops, a, b) {
  if (!is.call(e)) return(character())
  out <- character()
  if (is.name(e[[1]]) && as.character(e[[1]]) %in% ops && length(e) == 3) {
    l <- all.vars(e[[2]])
    r <- all.vars(e[[3]])
    if (any(l %in% a)) out <- c(out, intersect(r, b))
    if (any(r %in% a)) out <- c(out, intersect(l, b))
  }
  unique(c(out, unlist(lapply(as.list(e)[-1], paired_names, ops = ops, a = a, b = b))))
}

# 常態潛在變項的平均數與尺度，以及換掉它們重建分配的函數。
#   內嵌語法：normal(mu, sigma, ...)；BUGS：dnorm(mean, tau) 或 dnorm(mean, sd = ) / dnorm(mean, var = )
cut_normal_args <- function(d, v, bugs) {
  a <- as.list(d)[-1]
  an <- names(a) %||% rep("", length(a))
  names(a) <- an
  if (!bugs) {
    pos <- which(an == "")
    if (is.null(a$mu) && length(pos) >= 1) names(a)[pos[1]] <- "mu"
    pos <- which(names(a) == "")
    if (is.null(a$sigma) && length(pos) >= 1) names(a)[pos[1]] <- "sigma"
    if (is.null(a$mu) || is.null(a$sigma)) stop(sprintf("jaba_model: write `%s ~ normal(mu, sigma, ...)`", v), call. = FALSE)
    rebuild <- function(mu, s, kind) {
      a$mu <- mu
      a$sigma <- s
      as.call(c(list(as.name("normal")), a))
    }
    return(list(mu = a$mu, scale = a$sigma, kind = "sigma", rebuild = rebuild))
  }
  pos <- which(an == "")
  mu <- a$mean %||% (if (length(pos) >= 1) a[[pos[1]]] else NULL)
  if (is.null(a$mean) && length(pos) >= 1) pos <- pos[-1]
  kind <- intersect(c("sd", "tau", "var"), an)
  if (length(kind) == 0 && length(pos) >= 1) {
    kind <- "tau"
    s <- a[[pos[1]]]
  } else if (length(kind) == 1) {
    s <- a[[kind]]
  } else {
    s <- NULL
  }
  if (is.null(mu) || is.null(s)) stop(sprintf("jaba: write `%s ~ dnorm(mean, tau)` or dnorm(mean, sd = )", v), call. = FALSE)
  rebuild <- function(mu, s, kind) {
    if (kind == "tau") return(call("dnorm", mu, s))
    out <- call("dnorm", mu)
    out[[kind]] <- s
    out
  }
  list(mu = mu, scale = s, kind = kind, rebuild = rebuild)
}

# BUGS 碼裡的 cut()（WinBUGS／OpenBUGS 的函數，doc3 §4.5）：x 的每一處使用都包了 cut(x) 時，等同內嵌語法的
# x ~ dist() |> cut()。敘述攤平成「變數名 → 敘述」（迴圈另外記下），切好模組後再包回原本的迴圈。
# 第一版要求每個變數只由一個敘述定義
bugs_cut_parse <- function(code) {
  entries <- list()
  walk <- function(e, loops) {
    if (is.call(e) && identical(e[[1]], as.name("{"))) {
      for (s in as.list(e)[-1]) walk(s, loops)
      return(invisible())
    }
    if (is.call(e) && identical(e[[1]], as.name("for"))) {
      walk(e[[4]], c(loops, list(list(var = e[[2]], range = e[[3]]))))
      return(invisible())
    }
    if (!is.call(e) || !as.character(e[[1]]) %in% c("~", "<-")) {
      stop("jaba: cut() in BUGS code: cannot read the statement ", deparse1(e), call. = FALSE)
    }
    lhs <- e[[2]]
    if (is.call(lhs) && !identical(lhs[[1]], as.name("["))) lhs <- lhs[[2]]
    nm <- if (is.call(lhs)) as.character(lhs[[2]]) else as.character(lhs)
    entries[[length(entries) + 1]] <<- list(name = nm, stmt = e, loops = loops)
  }
  walk(code, list())
  nms <- vapply(entries, `[[`, character(1), "name")
  dup <- unique(nms[duplicated(nms)])
  # cut(x) 的 x：名稱或 x[...]
  cut_targets <- function(e) {
    if (!is.call(e)) return(character())
    if (identical(e[[1]], as.name("cut"))) {
      a <- e[[2]]
      if (is.call(a) && identical(a[[1]], as.name("["))) a <- a[[2]]
      if (!is.name(a)) stop("jaba: write cut(x) or cut(x[...]) with a variable x: ", deparse1(e), call. = FALSE)
      return(as.character(a))
    }
    unlist(lapply(as.list(e)[-1], cut_targets))
  }
  strip <- function(e) {
    if (!is.call(e)) return(e)
    if (identical(e[[1]], as.name("cut"))) return(strip(e[[2]]))
    for (i in seq_along(e)[-1]) if (!is.null(e[[i]])) e[[i]] <- strip(e[[i]])
    e
  }
  hits <- unlist(lapply(entries, \(en) cut_targets(en$stmt[[3]])))
  psi <- unique(hits)
  # 每一處使用都要包 cut()：右邊出現 x 的次數等於 cut() 裡 x 的次數
  for (v in psi) {
    n_all <- sum(unlist(lapply(entries, \(en) sum(all.names(en$stmt[[3]]) == v))))
    if (n_all != sum(hits == v)) {
      stop(sprintf(paste0("jaba: `%s` is wrapped in cut() at some uses but not at others. jaba cuts a variable at ",
        "all its uses: wrap every use in cut(), or write the model with jaba_model() and `%s ~ dist() |> cut()`"), v, v),
        call. = FALSE)
    }
  }
  if (length(dup) > 0) {
    stop(sprintf(paste0("jaba: cut() in BUGS code needs each variable defined by one statement, but `%s` has several. ",
      "Write the model with jaba_model() (fix() marks fixed elements)"), dup[1]), call. = FALSE)
  }
  stmts <- list()
  meta <- list()
  for (en in entries) {
    rhs <- strip(en$stmt[[3]])
    stmts[[en$name]] <- call(as.character(en$stmt[[1]]), as.name(en$name), rhs)
    meta[[en$name]] <- en
  }
  list(stmts = stmts, meta = meta, psi = psi)
}

# 切好的（攤平）敘述 → BUGS 碼：原本的敘述換上新的右邊，包回原本的迴圈；jaba 加的參數是純量
bugs_cut_emit <- function(stmts, meta) {
  out <- lapply(stmts, \(s) {
    nm <- as.character(s[[2]])
    en <- meta[[nm]]
    if (is.null(en)) return(s)
    e <- en$stmt
    e[[3]] <- s[[3]]
    for (h in rev(en$loops)) e <- call("for", h$var, h$range, call("{", e))
    e
  })
  as.call(c(list(as.name("{")), out))
}

# BUGS 碼裡有沒有呼叫 cut()（有序模式的切點常叫 cut，但那是變數，不是呼叫）
bugs_has_cut <- function(e) {
  if (!is.call(e)) return(FALSE)
  if (identical(e[[1]], as.name("cut"))) return(TRUE)
  any(vapply(as.list(e)[-1], bugs_has_cut, logical(1)))
}

# 模組 → jaba() 的第一個引數
cut_code <- function(m) if (inherits(m, "jaba_cut_bugs")) m$expr else m

# jaba(latent = ) 只留模組裡有的變數
cut_build_args <- function(m, build) {
  if (is.null(build$latent)) return(build)
  nm <- all.vars(m$expr)
  lat <- build$latent
  if (is.list(lat)) {
    lat <- lapply(lat, \(x) intersect(as.character(x), nm))
    lat <- lat[lengths(lat) > 0]
    if (length(lat) == 0) lat <- NULL
  } else {
    lat <- intersect(as.character(lat), nm)
    if (length(lat) == 0) lat <- NULL
  }
  build$latent <- lat
  build
}

# 從一份模式碼切出兩步需要的三個模式（doc3 §4.2）。model 是內嵌語法（jaba_dsl），
# 或含 cut() 的 BUGS 碼（`{` 呼叫；latent_arg 是 jaba(latent = ) 的值）
cut_modules <- function(model, data, latent_arg = NULL) {
  bugs <- !inherits(model, "jaba_dsl")
  meta <- NULL
  if (bugs) {
    pb <- bugs_cut_parse(model)
    stmts <- pb$stmts
    meta <- pb$meta
    name_of <- names(stmts)
    psi <- pb$psi
    sp <- list()
    is_cut <- logical()
    model <- list(expr = model, env = globalenv())
  } else {
    raw <- as.list(model$expr)[-1]
    sp <- lapply(raw, cut_split)
    stmts <- lapply(sp, `[[`, "stmt")
    is_cut <- vapply(sp, \(x) !is.null(x$cut), logical(1))
    name_of <- vapply(stmts, \(s) {
      if (!is.call(s) || length(s) < 3 || !is.name(s[[2]])) {
        stop("jaba_model: each statement is `x ~ dist(...)` or `x <- expression`: ", deparse1(s), call. = FALSE)
      }
      as.character(s[[2]])
    }, character(1))
    names(stmts) <- name_of
    psi <- name_of[is_cut]
  }
  cut_eval_env <- list2env(
    if (is.list(data) && !is.null(names(data))) data[nzchar(names(data))] else list(),
    parent = if (bugs || !isTRUE(getOption("jaba.ir.strict", TRUE))) model$env else baseenv()
  )
  setting <- function(a, default) {
    vals <- unique(lapply(sp[is_cut], \(x) {
      v <- x$cut[[a]]
      if (is.null(v)) NULL else eval(v, cut_eval_env)
    }))
    vals <- Filter(Negate(is.null), vals)
    if (length(vals) > 1) stop(sprintf("jaba_model: cut(%s =) must be the same for every variable", a), call. = FALSE)
    if (length(vals) == 0) default else vals[[1]]
  }
  se <- setting("se", "auto")
  if (!is.character(se) || length(se) != 1 || !se %in% c("auto", "corrected", "sandwich", "md", "naive")) {
    stop(paste0("jaba_model: cut(se =) is \"auto\" (the default: chosen by the number of independent units), ",
      "\"corrected\" (two-step corrected SE), \"sandwich\" ",
      "(stacked sandwich, also for the same data in both steps), \"md\" (the sandwich with the ",
      "Mancl-DeRouen correction for few units) or \"naive\""), call. = FALSE)
  }
  draws <- setting("draws", 50)
  if (!is.numeric(draws) || length(draws) != 1 || draws < 2) {
    stop("jaba_model: cut(draws =) is the number of stage-1 draws, at least 2", call. = FALSE)
  }
  feedback <- setting("feedback", FALSE)
  if (!is.logical(feedback) || length(feedback) != 1 || is.na(feedback)) {
    stop("jaba_model: cut(feedback =) is TRUE or FALSE", call. = FALSE)
  }
  seed <- setting("seed", 1)
  mode <- setting("mode", "mc")
  if (!is.character(mode) || length(mode) != 1L || !mode %in% c("mc", "deterministic")) {
    stop("jaba_model: cut(mode =) must be \"mc\" or \"deterministic\"", call. = FALSE)
  }
  # from 不求值：所有 cut() 寫的要是同一個式子，沒寫的沿用
  from_expr <- unique(Filter(Negate(is.null), lapply(sp[is_cut], \(x) x$cut$from)))
  if (length(unique(vapply(from_expr, deparse1, character(1)))) > 1) {
    stop("jaba_model: cut(from =) must be the same for every variable (all cut parameters share one measurement module)",
      call. = FALSE)
  }
  from_expr <- if (length(from_expr) > 0) from_expr[[1]] else NULL
  is_stoch <- vapply(stmts, \(s) identical(s[[1]], as.name("~")), logical(1))
  is_obs <- is_stoch & name_of %in% names(data)
  bad <- psi[psi %in% names(data)]
  if (length(bad) > 0) stop(sprintf("jaba_model: `%s` is in `data`, so cut() does not apply", bad[1]), call. = FALSE)
  rhs_of <- lapply(stmts, \(s) s[[3]])
  peeled <- if (bugs) lapply(rhs_of, \(r) list(dist = r, wraps = list())) else lapply(rhs_of, cut_peel)
  wrap_names <- lapply(peeled, \(p) vapply(p$wraps, \(w) as.character(w[[1]]), character(1)))
  integ <- c("quadrature", "grid", "laplace", "enumerate", "vi", "integrate")
  is_latent_marked <- if (bugs) {
    stats::setNames(name_of %in% unlist(latent_arg), name_of)
  } else {
    vapply(wrap_names, \(w) any(w %in% integ), logical(1))
  }
  # BUGS 碼的 cut(mx) 只是包住使用處：mx 沒有自己的分配時，下面按名稱取值會拿到 NA（內嵌語法的 |> cut()
  # 接在敘述上，ψ 一定有敘述）
  no_decl <- setdiff(psi, name_of[vapply(stmts, \(s) identical(s[[1]], as.name("~")), logical(1))])
  if (length(no_decl) > 0) {
    stop(sprintf(paste0("jaba: `%s` is wrapped in cut() but has no distribution of its own; declare one, for ",
      "example `%s ~ dnorm(0, sd = 10)`, so that it can be estimated in the first step"), no_decl[1], no_decl[1]),
      call. = FALSE)
  }
  if (any(is_latent_marked[psi])) {
    stop(sprintf("jaba_model: `%s` is integrated out, so it cannot be cut; cut() is for parameters such as item parameters",
      psi[is_latent_marked[psi]][1]), call. = FALSE)
  }
  unknown <- name_of[is_stoch & !is_obs]
  # 觀測式（經過決定性式子）有沒有用到 ψ
  tainted <- psi
  repeat {
    hit <- name_of[!is_stoch & vapply(rhs_of, uses_any, logical(1), names = tainted)]
    new <- setdiff(hit, tainted)
    if (length(new) == 0) break
    tainted <- c(tainted, new)
  }
  # ψ 只能出現在觀測式（直接或經過決定性式子）裡，不能在潛在變項或其他參數的分配裡（doc3 §4.2 第 6 條）
  in_prior <- name_of[is_stoch & !is_obs & vapply(rhs_of, uses_any, logical(1), names = tainted)]
  if (length(in_prior) > 0) {
    stop(sprintf(paste0("jaba_model: the cut() parameters are used in the distribution of `%s`; jaba can only cut ",
      "parameters that enter the observed data. Fit the two modules yourself: estimate the measurement model, then ",
      "give the estimates in `data`"), in_prior[1]), call. = FALSE)
  }
  obs1 <- name_of[is_obs & vapply(rhs_of, uses_any, logical(1), names = tainted)]
  if (length(obs1) == 0) stop("jaba_model: no observed variable depends on the cut() parameters", call. = FALSE)
  from <- NULL
  if (!is.null(from_expr)) {
    from <- cut_from_check(from_expr, psi, name_of, is_stoch, is_obs, rhs_of, data, model$env)
    from$stage2_only <- setdiff(obs1, from$vars)
    obs1 <- from$vars
  }
  # 有結構部分的未知數：分配裡用到其他未知數或決定性變數（例如 theta ~ normal(u[school], sw)）。
  # 模組 1 用到它時換成飽和版本 normal(0, sd)，它的上游（u、sw、z 的係數）不進模組 1
  structural <- vapply(unknown, \(v) !v %in% psi && uses_any(peeled[[v]]$dist, setdiff(name_of, v)), logical(1))
  # 離散潛在變項 cls ~ categorical(p)，p 是自由的比例參數（p 自己的分配不含其他未知數，例如 dirichlet(alpha)）：
  # 已經是飽和的類別比例，模組 1 照原樣保留（Bakk & Kuha 2018 第一步的 π），不算有結構部分
  is_cat <- function(v) !bugs && identical(peeled[[v]]$dist[[1]], as.name("categorical"))
  free_par <- function(nm) {
    nm %in% unknown && !nm %in% psi && !uses_any(peeled[[nm]]$dist, setdiff(name_of, nm))
  }
  for (v in unknown[structural]) {
    if (!is_cat(v)) next
    d <- peeled[[v]]$dist
    nms <- names(d) %||% rep("", length(d))
    arg_p <- if (!is.null(d$p)) d$p else if (length(d) >= 2 && nms[2] == "") d[[2]] else NULL
    # 只有 p 本身是一個自由參數的名稱時才算飽和；logit = 共變量的式子是結構部分
    if (is.name(arg_p) && free_par(as.character(arg_p))) structural[[v]] <- FALSE
  }
  cand <- unknown[structural]
  # 模組 1：從 obs1 往上追（經決定性式子與參數），遇到有結構的潛在變項就停
  keep <- obs1
  repeat {
    open <- setdiff(keep, cand)
    used <- unique(unlist(lapply(rhs_of[open], all.vars)))
    new <- setdiff(intersect(used, name_of), keep)
    if (length(new) == 0) break
    keep <- c(keep, new)
  }
  latent <- keep[keep %in% cand]
  # 模組 1 裡的離散潛在變項（enumerate 的 categorical）：一次只支援一個
  cat_in_m1 <- keep[keep %in% unknown & vapply(keep, \(v) v %in% unknown && is_cat(v), logical(1))]
  if (length(cat_in_m1) > 1) {
    stop(sprintf(paste0("jaba_model: cut() supports one discrete latent variable in the measurement module; `%s` are ",
      "all categorical. Models with several latent class variables (for example latent transitions) are not supported ",
      "yet; fit the measurement model yourself and give the estimates in `data`"), paste(cat_in_m1, collapse = "`, `")),
      call. = FALSE)
  }
  cat_latent <- latent[vapply(latent, is_cat, logical(1))]
  fam <- if (bugs) "dnorm" else "normal"
  bad_family <- setdiff(latent[vapply(latent, \(v) !identical(peeled[[v]]$dist[[1]], as.name(fam)), logical(1))], cat_latent)
  if (length(bad_family) > 0) {
    stop(sprintf(paste0("jaba_model: cut() needs the latent variable `%s` to be normal() or categorical() for now (its ",
      "structural part is replaced by normal(0, sd) or by free class proportions in the measurement module). Fit the ",
      "two modules yourself and give the estimates in `data`"), bad_family[1]), call. = FALSE)
  }
  taken <- unique(c(all.names(model$expr), names(data)))
  fresh <- function(base) {
    nm <- base
    while (nm %in% taken) nm <- paste0(nm, "_")
    taken <<- c(taken, nm)
    nm
  }
  # 有沒有元素被 fix() 固定（標記變數法定了尺度或位置）
  has_fix <- function(v) "fix" %in% wrap_names[[v]]
  obs_exprs <- c(lapply(obs1, \(v) peeled[[v]]$dist), lapply(keep[!is_stoch[keep]], \(v) rhs_of[[v]]))
  params1 <- setdiff(keep[keep %in% unknown], latent)
  stmts_full <- stmts
  m1 <- list()
  st2 <- list()
  info <- list()
  data1_extra <- list()
  for (v in cat_latent) {
    # 離散潛在變項（Bakk & Kuha 2018 的二步法）：模組 1 把 categorical(logit = 共變量的式子) 換成自由的類別比例
    # categorical(cut_pi_v)，cut_pi_v ~ dirichlet(1, ..., 1)。Y ⟂ Z | X 時第一步對 Y 的邊際是正確設定的，
    # 不需要位置、尺度參數。模組 2 照原式
    n_cls <- cut_n_classes(v, peeled[[v]]$dist, stmts, peeled, obs_exprs, data, model$env)
    pi_name <- fresh(paste0("cut_pi_", v))
    al_name <- fresh(paste0("cut_alpha_", v))
    d0 <- peeled[[v]]$dist
    d1 <- call("categorical", as.name(pi_name))
    if (!is.null(d0$dim)) d1$dim <- d0$dim
    m1[[pi_name]] <- call("~", as.name(pi_name), call("dirichlet", as.name(al_name)))
    m1[[v]] <- call("~", as.name(v), cut_wrap(d1, peeled[[v]]$wraps))
    data1_extra[[al_name]] <- rep(1, n_cls)
    info[[v]] <- list(fix_scale = NA, added = character(), discrete = TRUE, n_classes = n_cls, pi = pi_name)
  }
  for (v in setdiff(latent, cat_latent)) {
    # 乘在 θ 上、所有元素都自由的參數（鑑別度、負荷量）：尺度由它們決定，模組 1 的 SD 固定為 1（doc3 §4.2 第 4 條）
    mult <- unique(unlist(lapply(obs_exprs, paired_names, ops = "*", a = v, b = params1)))
    mult_free <- mult[!vapply(mult, has_fix, logical(1))]
    fix_scale <- length(mult_free) > 0
    # 和 θ 相加減、在 ψ 裡、所有元素都自由的參數（難度、截距）：第二步要補位置參數（第 5 條）
    add <- unique(unlist(lapply(obs_exprs, paired_names, ops = c("+", "-"), a = v, b = psi)))
    add_free <- add[!vapply(add, has_fix, logical(1))]
    need_loc <- length(add_free) > 0
    need_scale <- fix_scale && all(mult_free %in% psi)
    la <- cut_normal_args(peeled[[v]]$dist, v, bugs)
    new_stmts <- list()
    if (fix_scale) {
      d1 <- la$rebuild(0, 1, "sd")
    } else {
      sd_name <- fresh(paste0("cut_sd_", v))
      d1 <- la$rebuild(0, as.name(sd_name), "sd")
      new_stmts[[sd_name]] <- call("~", as.name(sd_name), if (bugs) quote(T(dnorm(0, sd = 1), 0, Inf)) else
        quote(half_normal(1)))
    }
    m1 <- c(m1, new_stmts)
    m1[[v]] <- call("~", as.name(v), cut_wrap(d1, peeled[[v]]$wraps))
    # 第二步：位置與尺度
    mu2 <- la$mu
    s2 <- la$scale
    added <- character()
    if (need_loc) {
      loc <- fresh(paste0("cut_loc_", v))
      mu2 <- call("+", as.name(loc), mu2)
      st2[[loc]] <- call("~", as.name(loc), if (bugs) quote(dnorm(0, sd = 5)) else quote(normal(0, 5)))
      added <- c(added, loc)
    }
    if (need_scale && !uses_any(la$scale, c(unknown, name_of[!is_stoch]))) {
      sc <- fresh(paste0("cut_scale_", v))
      sc2 <- call("*", as.name(sc), as.name(sc))
      s2 <- switch(la$kind, tau = call("/", s2, sc2), var = call("*", s2, sc2), call("*", as.name(sc), s2))
      st2[[sc]] <- call("~", as.name(sc), if (bugs) quote(T(dnorm(0, sd = 1), 0, Inf)) else quote(half_normal(1)))
      added <- c(added, sc)
    }
    d2 <- la$rebuild(mu2, s2, la$kind)
    info[[v]] <- list(fix_scale = fix_scale, added = added)
    stmts[[v]] <- call("~", as.name(v), cut_wrap(d2, peeled[[v]]$wraps))
  }
  for (v in setdiff(keep, latent)) m1[[v]] <- stmts[[v]]
  # cut(from = y[cond])：模組 1 裡 y 的敘述只留選到的列（新的資料名，逐列的資料一起切）
  if (!is.null(from)) {
    from$data1 <- list()
    for (s in from$sources) {
      if (is.null(s$cond)) next
      r <- cut_from_rows(s, stmts[[s$var]], data, model$env, name_of[!is_stoch], fresh)
      m1[[s$var]] <- r$stmt
      from$data1 <- c(from$data1, r$data)
    }
  }
  body1 <- as.call(c(list(as.name("{")), unname(m1)))
  # 第二步：ψ 的敘述拿掉（ψ 在 data 裡），其餘照原模式（潛在變項加位置、尺度）
  body2 <- as.call(c(list(as.name("{")), unname(c(st2, stmts[!name_of %in% psi]))))
  # 交叉 Hessian 用的聯合模式：第二步的模式加回 ψ 的敘述
  body_joint <- as.call(c(list(as.name("{")), unname(c(st2, stmts))))
  # 回饋檢查（F）用的完整模式：原模式拿掉 cut()，不加位置、尺度
  body_full <- as.call(c(list(as.name("{")), unname(stmts_full)))
  mk <- function(b) {
    if (bugs) return(structure(list(expr = bugs_cut_emit(as.list(b)[-1], meta)), class = "jaba_cut_bugs"))
    structure(list(expr = b, env = model$env), class = "jaba_dsl")
  }
  out <- list(m1 = mk(body1), m2 = mk(body2), joint = mk(body_joint), full = mk(body_full), psi = psi,
    se = se, draws = draws, feedback = feedback, seed = seed, mode = mode, latent = info,
    added = unlist(lapply(info, `[[`, "added")))
  # 沒寫 from 時不加欄位（和改前的物件相同）
  if (!is.null(from)) out$from <- from
  if (length(data1_extra) > 0) out$data1_extra <- data1_extra
  out
}

# 模組 1 的資料：寫了 cut(from = y[cond]) 時加上切好的列（沒寫時原樣回傳 data，不經過 c()）
cut_data1 <- function(mods, data) {
  if (!is.null(mods$from)) data <- c(data, mods$from$data1)
  if (!is.null(mods$data1_extra)) data <- c(data, mods$data1_extra)
  data
}

# 離散潛在變項的類別數 K：categorical(p = 名稱) 時看 p 的 dirichlet(alpha) 或 dim；否則看觀測式裡
# X[..., v[...], ...] 的用法，取 X 的 dim 在那個位置的長度
cut_n_classes <- function(v, dist, stmts, peeled, obs_exprs, data, env) {
  ev <- function(e) tryCatch(eval(e, data, env), error = function(err) NULL)
  nms <- names(dist) %||% rep("", length(dist))
  arg_p <- if (!is.null(dist$p)) dist$p else if (length(dist) >= 2 && nms[2] == "") dist[[2]] else NULL
  if (is.name(arg_p) && as.character(arg_p) %in% names(stmts)) {
    d <- peeled[[as.character(arg_p)]]$dist
    if (identical(d[[1]], as.name("dirichlet"))) {
      a <- ev(if (!is.null(d$alpha)) d$alpha else d[[2]])
      if (is.numeric(a) && length(a) >= 2) return(length(a))
    }
    if (!is.null(d$dim)) {
      k <- ev(d$dim)
      if (is.numeric(k) && length(k) == 1) return(as.integer(k))
    }
  }
  found <- integer()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("[")) && is.name(e[[2]]) && as.character(e[[2]]) %in% names(stmts)) {
      for (pos in seq_len(length(e) - 2L)) {
        ix <- e[[pos + 2L]]
        hit <- (is.name(ix) && identical(as.character(ix), v)) ||
          (is.call(ix) && identical(ix[[1]], as.name("[")) && identical(ix[[2]], as.name(v)))
        if (hit) {
          dd <- peeled[[as.character(e[[2]])]]$dist$dim
          dims <- if (is.null(dd)) NULL else ev(dd)
          if (is.numeric(dims) && length(dims) >= pos) found <<- c(found, as.integer(dims[pos]))
        }
      }
    }
    for (a in as.list(e)[-1]) walk(a)
  }
  for (e in obs_exprs) walk(e)
  found <- unique(found)
  if (length(found) == 1) return(found)
  stop(sprintf(paste0("jaba_model: cut() could not tell how many classes `%s` has. Give the class-specific parameters ",
    "a dim (for example `a ~ normal(0, 5, dim = c(J, K))` used as `a[item, %s[person]]`)"), v, v), call. = FALSE)
}

# cut(from =) 的式子 → 來源清單 list(var, cond)：y、y[cond]、c(y1, y2[cond])（list() 也可以）
cut_from_sources <- function(e) {
  bad <- function() {
    stop(sprintf(paste0("jaba_model: cut(from = %s): write from = y, from = y[condition] or from = c(y1, y2[condition]) ",
      "with observed variables y"), deparse1(e)), call. = FALSE)
  }
  one <- function(x) {
    if (is.name(x)) return(list(var = as.character(x), cond = NULL))
    if (is.call(x) && identical(x[[1]], as.name("[")) && length(x) == 3 && is.name(x[[2]])) {
      return(list(var = as.character(x[[2]]), cond = x[[3]]))
    }
    bad()
  }
  if (is.call(e) && (identical(e[[1]], as.name("c")) || identical(e[[1]], as.name("list")))) {
    if (length(e) < 2) bad()
    return(lapply(as.list(e)[-1], one))
  }
  list(one(e))
}

# cut(from =) 的檢查：來源是觀測、用到 ψ，每個 ψ 至少被一個來源用到；選列的條件對 data 求值
cut_from_check <- function(e, psi, name_of, is_stoch, is_obs, rhs_of, data, env) {
  src <- cut_from_sources(e)
  vars <- vapply(src, `[[`, character(1), "var")
  txt <- deparse1(e)
  if (anyDuplicated(vars)) {
    stop(sprintf("jaba_model: cut(from = %s) names `%s` twice", txt, vars[duplicated(vars)][1]), call. = FALSE)
  }
  # ψ 經過決定性式子傳到哪些名稱
  reach <- function(p) {
    out <- p
    repeat {
      hit <- name_of[!is_stoch & vapply(rhs_of, uses_any, logical(1), names = out)]
      new <- setdiff(hit, out)
      if (length(new) == 0) return(out)
      out <- c(out, new)
    }
  }
  tainted <- reach(psi)
  for (v in vars) {
    if (!v %in% names(data)) {
      stop(sprintf("jaba_model: cut(from = %s): `%s` is not in `data`; from names observed variables", txt, v),
        call. = FALSE)
    }
    if (!v %in% name_of[is_obs]) {
      stop(sprintf("jaba_model: cut(from = %s): `%s` is in `data` but the model has no `%s ~ ...` statement, so it is not observed",
        txt, v, v), call. = FALSE)
    }
    if (!uses_any(rhs_of[[v]], tainted)) {
      stop(sprintf("jaba_model: cut(from = %s): `%s` does not use the cut() parameters (%s), so it cannot estimate them",
        txt, v, paste(psi, collapse = ", ")), call. = FALSE)
    }
  }
  for (p in psi) {
    tp <- reach(p)
    if (!any(vapply(vars, \(v) uses_any(rhs_of[[v]], tp), logical(1)))) {
      stop(sprintf(paste0("jaba_model: cut(from = %s): no variable in from uses `%s`, so the measurement module could ",
        "not estimate it"), txt, p), call. = FALSE)
    }
  }
  for (i in seq_along(src)) {
    s <- src[[i]]
    n_y <- length(data[[s$var]])
    src[[i]]$n_all <- n_y
    src[[i]]$n_rows <- n_y
    if (is.null(s$cond)) next
    rows <- tryCatch(eval(s$cond, data, env), error = function(err) {
      stop(sprintf("jaba_model: cut(from = %s): cannot evaluate `%s` in `data`: %s", txt, deparse1(s$cond),
        conditionMessage(err)), call. = FALSE)
    })
    if (!is.logical(rows) || length(rows) != n_y || anyNA(rows) || !any(rows)) {
      stop(sprintf(paste0("jaba_model: cut(from = %s): `%s` must be TRUE or FALSE for each of the %d values of `%s`, ",
        "with no NA and at least one TRUE"), txt, deparse1(s$cond), n_y, s$var), call. = FALSE)
    }
    src[[i]]$rows <- rows
    src[[i]]$n_rows <- sum(rows)
  }
  list(text = txt, sources = src, vars = vars)
}

# 式子裡當成 x[...] 的底的名稱，與其他位置的名稱
cut_name_roles <- function(e) {
  base <- character()
  bare <- character()
  walk <- function(x) {
    if (is.name(x)) {
      bare <<- c(bare, as.character(x))
      return(invisible())
    }
    if (!is.call(x)) return(invisible())
    if (identical(x[[1]], as.name("[")) && is.name(x[[2]])) {
      base <<- c(base, as.character(x[[2]]))
      for (a in as.list(x)[-(1:2)]) walk(a)
      return(invisible())
    }
    for (a in as.list(x)[-1]) walk(a)
  }
  walk(e)
  list(base = unique(base), bare = unique(bare))
}

# 換名稱（不換 x[...] 的底，也不換函數名）
cut_rename <- function(e, map) {
  if (is.name(e)) {
    nm <- as.character(e)
    return(if (nm %in% names(map)) as.name(map[[nm]]) else e)
  }
  if (!is.call(e)) return(e)
  start <- if (identical(e[[1]], as.name("[")) && is.name(e[[2]])) 3 else 2
  if (length(e) >= start) {
    for (i in start:length(e)) if (!is.null(e[[i]])) e[[i]] <- cut_rename(e[[i]], map)
  }
  e
}

# 一個 y[cond] 來源：模組 1 的敘述與切好的資料。逐列的資料 = 右邊出現在 data、長度等於 y、不是索引的底的名稱
cut_from_rows <- function(s, stmt, data, env, determ, fresh) {
  v <- s$var
  y <- data[[v]]
  rhs <- stmt[[3]]
  where <- sprintf("cut(from = %s[%s])", v, deparse1(s$cond))
  if (length(dim(y)) > 1) {
    stop(sprintf("jaba_model: %s: selecting rows needs `%s` to be a vector; it has dimensions %s", where, v,
      paste(dim(y), collapse = " x ")), call. = FALSE)
  }
  if (uses_any(rhs, determ)) {
    stop(sprintf(paste0("jaba_model: %s: the statement of `%s` uses `%s`, a deterministic statement, whose rows ",
      "cannot be selected; write its expression into the statement of `%s`"), where, v,
      intersect(all.vars(rhs), determ)[1], v), call. = FALSE)
  }
  roles <- cut_name_roles(rhs)
  if (v %in% c(roles$base, roles$bare)) {
    stop(sprintf("jaba_model: %s: `%s` is used on the right side of its own statement", where, v), call. = FALSE)
  }
  n_y <- length(y)
  cand <- intersect(roles$bare, names(data))
  per_row <- cand[vapply(cand, \(x) length(data[[x]]) == n_y && length(dim(data[[x]])) <= 1, logical(1))]
  clash <- intersect(per_row, roles$base)
  if (length(clash) > 0) {
    stop(sprintf(paste0("jaba_model: %s: `%s` has one value per row of `%s` but is also indexed (`%s[...]`); ",
      "jaba cannot tell whether to select its rows"), where, clash[1], v, clash[1]), call. = FALSE)
  }
  map <- list()
  out <- list()
  y_new <- fresh(paste0(v, "_from"))
  out[[y_new]] <- y[s$rows]
  for (x in per_row) {
    nm <- fresh(paste0(x, "_from"))
    map[[x]] <- nm
    out[[nm]] <- data[[x]][s$rows]
  }
  list(stmt = call("~", as.name(y_new), cut_rename(rhs, map)), data = out, map = map)
}

# jaba(model_with_cut, data, method = "ml")
jaba_cut <- function(model, data, constants, inits, method, est_args, silent, build = list()) {
  if (is.null(method) || !method %in% c("ml", "bayes")) {
    stop("jaba: a model with cut() is fitted with method = \"ml\" (two-step) or \"bayes\" (cut posterior by ELGM)",
      call. = FALSE)
  }
  all_data <- c(constants, data)
  mods <- cut_modules(model, all_data, build$latent)
  psi <- mods$psi
  # jaba.torch D1（eng_D1 §1.4）：sandwich 與 MD 要逐單位的分數（jaba_casewise()），torch 還沒有（T4）。
  # 在第一步之前就停，不讓使用者等配適完才知道。"auto" 在 20 個單位以上會選它們，所以也停
  if (identical(est_args$control$laplace_engine, "torch") && method == "ml" && mods$se %in% c("auto", "sandwich", "md")) {
    stop(sprintf(paste0("jaba: cut(se = \"%s\")%s with laplace_engine = \"torch\" needs per-unit scores (stacked ",
      "sandwich, Mancl-DeRouen), which torch does not compute yet; write cut(se = \"corrected\") (two-step ",
      "corrected SE) or \"naive\", or use laplace_engine = \"tmb\""), mods$se,
      if (mods$se == "auto") " (the default, which picks the sandwich or MD with 20 or more units)" else ""),
      call. = FALSE)
  }
  # 起始值：使用者給的照用（每一步只取用得到的名稱）；jaba 加的 SD 與尺度從 1、位置從 0 開始
  # （half_normal 先驗的眾數 0 在 SD 的界限上）
  start_of <- function(m) {
    nm <- all.vars(m$expr)
    st <- inits[intersect(names(inits), nm)]
    for (v in grep("^cut_(sd|scale)_", nm, value = TRUE)) st[[v]] <- st[[v]] %||% 1
    for (v in grep("^cut_loc_", nm, value = TRUE)) st[[v]] <- st[[v]] %||% 0
    st
  }
  # 一個模組配適一次：BUGS 碼的 latent = 只留模組裡有的變數；method = NULL（只建模式）時不傳估計設定
  # extra：額外的估計設定（jaba_pbmi() 的 weights）
  run <- function(m, d, inits, method = NULL, extra = list()) {
    ea <- utils::modifyList(est_args, extra)
    do.call(jaba_build_code, c(list(cut_code(m), data = d, constants = constants, inits = inits, silent = silent,
      method = method), cut_build_args(m, build), if (!is.null(method)) ea), quote = TRUE)
  }
  if (method == "bayes") return(cut_bayes(mods, data, start_of, run))
  fit_step <- function(m, d) run(m, d, start_of(m), "ml")
  fit1 <- fit_step(mods$m1, cut_data1(mods, data))
  vals1 <- jaba_values(fit1)
  data2 <- c(data, vals1[psi])
  fit2 <- fit_step(mods$m2, data2)
  cov_naive <- vcov(fit2)
  cov_out <- cov_naive
  auto <- NULL
  if (mods$se == "auto") {
    auto <- cut_se_auto(fit1, fit2, from = !is.null(mods$from))
    mods$se <- auto$se
  }
  cross <- NULL
  cov_corrected <- NULL
  sandwich <- NULL
  if (mods$se != "naive") {
    cr <- cut_corrected_cov(mods, fit1, fit2, data, start_of(mods$joint), run)
    cov_corrected <- cr$cov
    cov_out <- cr$cov
    cross <- cr$cross
  }
  if (mods$se %in% c("sandwich", "md")) {
    sandwich <- cut_sandwich_cov(mods, fit1, fit2, cross)
    cov_out <- sandwich$cov
  }
  if (mods$se == "md") {
    # Mancl–DeRouen 的偏誤修正（doc3 §3.2b）；未修正的三明治留在 sandwich$cov
    sandwich$md <- cut_md_cov(mods, fit1, fit2, cr, sandwich)
    cov_out <- sandwich$md$cov
    # auto：槓桿太大時 MD 修正過頭（V6b），退回兩步修正
    if (!is.null(auto) && !is.null(sandwich$md$leverage) && max(sandwich$md$leverage) > 0.75) {
      auto$se <- "corrected"
      auto$reason <- sprintf("%s; largest unit leverage %.2f is above 0.75, so the corrected SE is used",
        auto$reason, max(sandwich$md$leverage))
      mods$se <- "corrected"
      cov_out <- cov_corrected
    }
  }
  # 修正後的共變異放進 fit$cov：summary()、vcov() 照常讀（同加權配適的三明治共變異）
  if (mods$se != "naive") fit2$cov <- unname(cov_out)
  fit2$modular <- list(method = "two_step", se = mods$se, se_auto = auto, psi = psi, psi_hat = vals1[psi], stage1 = fit1,
    cov_naive = cov_naive, cov_corrected = cov_corrected, sandwich = sandwich, cross_hessian = cross,
    added = mods$added, module1 = mods$m1, module2 = mods$m2,
    refit = list(mods = mods, data = data, run = run, start_of = start_of))
  if (!is.null(mods$from)) {
    fit2$modular$from <- cut_from_info(mods$from)
    fit2$modular$from$empty_units <- cut_empty_units(fit1)
  }
  class(fit2) <- c("jaba_cut", class(fit2))
  fit2
}

# 給 print 與使用者看的 from 摘要：每個來源的列數，與只進第二步的觀測
cut_from_info <- function(from) {
  src <- do.call(rbind, lapply(from$sources, \(s) data.frame(var = s$var,
    rows = if (is.null(s$cond)) "" else deparse1(s$cond), n_rows = s$n_rows, n_all = s$n_all)))
  list(text = from$text, sources = src, stage2_only = from$stage2_only)
}

# 模組 1 裡沒有資料的單位（任務 Y，eng_U1 §2 第 9 點）：逐單位分數全為 0 的單位。
# 回傳 c(沒有資料的, 全部)；算不出逐單位分數（例如 torch 的配適）時回傳 NULL，print 不印這一行
cut_empty_units <- function(fit1) {
  sc <- tryCatch(jaba_casewise(fit1)$scores, error = function(e) NULL)
  if (is.null(sc) || nrow(sc) == 0) return(NULL)
  a <- rowSums(abs(sc))
  c(empty = sum(a <= 1e-10 * max(a)), all = nrow(sc))
}

cut_from_print <- function(info) {
  if (is.null(info)) return(invisible())
  s <- info$sources
  txt <- ifelse(s$rows == "", sprintf("%s (%d values)", s$var, s$n_all),
    sprintf("%s[%s] (%d of %d values)", s$var, s$rows, s$n_rows, s$n_all))
  cat(sprintf("  module 1 uses only: %s\n", paste(txt, collapse = ", ")))
  part <- s$var[s$n_rows < s$n_all]
  later <- c(info$stage2_only, if (length(part)) sprintf("the other values of %s", paste(part, collapse = ", ")))
  if (length(later) > 0) {
    cat(sprintf("  used in stage 2 only (with the cut parameters fixed, not to estimate them): %s\n",
      paste(later, collapse = ", ")))
  }
  eu <- info$empty_units
  if (!is.null(eu) && eu[["empty"]] > 0) {
    cat(sprintf(paste0("  module 1 also integrates %d of its %d units with no data in it (they leave the estimates ",
      "unchanged and only cost time)\n"), eu[["empty"]], eu[["all"]]))
  }
  invisible()
}

# cut(se = "auto")：依獨立單位數選 SE（D15，doc3 §3.2b 與 V3、V6b 的結果）。
#   100 個單位以上：堆疊三明治（同一份資料兩步的交叉項 C 也算進去）；
#   20 到 99：三明治加 Mancl–DeRouen 修正，最大槓桿超過 0.75 時退回兩步修正（在 cut_fit 裡判斷）；
#   不到 20：兩步修正，並建議 jaba_pbmi()（少群集時三明治偏小，MD 修正過頭）。
#   找不到單位（例如沒有潛在變數）時用兩步修正
#   cut(from =)（jaba.torch 任務 Y，研究組 audit_X §3.2）：模組 1 的資料（校準群）的單位在第二步對 β 沒有分數，
#   不能算進單位數。改數「第二步分數不是 0 的單位」，理由裡也寫出全部的單位數
cut_se_auto <- function(fit1, fit2, from = FALSE) {
  um <- tryCatch(cut_unit_map(fit1, fit2), error = function(e) NULL)
  if (is.null(um) || is.null(um$n2) || um$n2 < 1) {
    return(list(se = "corrected", n_unit = NA_integer_,
      reason = "no independent units found, so the two-step corrected SE is used"))
  }
  n <- um$n2
  if (from) {
    sc <- tryCatch(jaba_casewise(fit2)$scores, error = function(e) NULL)
    if (is.null(sc) || nrow(sc) != um$n2) {
      return(list(se = "corrected", n_unit = NA_integer_, n_unit_all = um$n2,
        reason = "with cut(from =), the stage-2 unit scores are not available, so the two-step corrected SE is used"))
    }
    a <- rowSums(abs(sc))
    n <- sum(a > 1e-10 * max(a))
    out <- cut_se_auto_pick(n)
    out$n_unit_all <- um$n2
    out$reason <- sprintf("%s (units with stage-2 information; %d units in all, the others only inform the cut parameters)",
      out$reason, um$n2)
    return(out)
  }
  cut_se_auto_pick(n)
}

cut_se_auto_pick <- function(n) {
  if (n >= 100) {
    return(list(se = "sandwich", n_unit = n, reason = sprintf("%d independent units (100 or more): stacked sandwich", n)))
  }
  if (n >= 20) {
    return(list(se = "md", n_unit = n,
      reason = sprintf("%d independent units (20 to 99): sandwich with the Mancl-DeRouen correction", n)))
  }
  list(se = "corrected", n_unit = n, reason = sprintf(paste0("%d independent units (fewer than 20): two-step ",
    "corrected SE; jaba_pbmi() gives bootstrap intervals that also cover stage-2 uncertainty"), n))
}

# 第一步替潛在變數加了尺度參數時，提示保留 marker 指標單位的寫法（R/dsl.R 的 jaba_model 說明）
cut_marker_note <- function(added) {
  if (!any(startsWith(added, "cut_scale_"))) return(invisible())
  cat(paste0("  structural parameters on these latent variables are in the units stage 1 set; to keep the units ",
    "of a marker indicator, fix its loading before cut(), e.g. `|> fix(c(1, NA, NA)) |> cut()`, ",
    "and give the latent variable a free SD\n"))
  invisible()
}

#' @export
print.jaba_cut <- function(x, ...) {
  md <- x$modular
  se_txt <- switch(md$se, corrected = "two-step corrected SEs",
    sandwich = "stacked sandwich SEs (stage-1 uncertainty and the same data in both steps)",
    md = "stacked sandwich SEs with the Mancl-DeRouen correction for few units",
    "naive SEs (stage-1 uncertainty ignored)")
  cat(sprintf("jaba cut() fit: %s estimated from the measurement module only, then fixed; %s\n",
    paste(md$psi, collapse = ", "), se_txt))
  cut_from_print(md$from)
  if (!is.null(md$se_auto)) cat(sprintf("  se = \"auto\": %s\n", md$se_auto$reason))
  if (length(md$added) > 0) {
    cat(sprintf("  added by jaba for the scale set in stage 1: %s\n", paste(md$added, collapse = ", ")))
    cut_marker_note(md$added)
  }
  if (md$se == "md" && !is.null(md$sandwich$md$leverage)) {
    # 槓桿 h = A⁻¹A_b 的最大特徵值；MD 的修正約 1/(1 - h)。門檻 0.75 是 Fay & Graubard (2001) 修正的上限 b
    # （saws 套件 bound = .75）。V6b：10 校時 h 0.50–0.93，MD 修正過頭（doc3 §3.2b）
    h <- max(md$sandwich$md$leverage)
    if (h > 0.75) {
      cat(sprintf(paste0("  largest unit leverage %.2f (above 0.75): the Mancl-DeRouen correction is about 1 / (1 - h) ",
        "and can be far too large; compare $modular$sandwich$cov and jaba_pbmi()\n"), h))
    }
  }
  if (!is.null(md$sandwich) && md$se == "sandwich") {
    # 群集少時外積估的 B 偏小（多層 Rasch 30 校：三明治 0.066 對修正 0.084，doc3 §6 風險 6）
    sw <- md$sandwich
    cat(sprintf(paste0("  sandwich from %d units for %d parameters in both steps; with few units it tends to be ",
      "too small (compare $modular$cov_corrected, or use jaba_pbmi())\n"), sw$n_unit,
      ncol(sw$scores1) + ncol(sw$scores2)))
  }
  cat("  stage 2 (below): -logLik of the full model with the cut parameters fixed\n")
  NextMethod()
}

# 兩步修正共變異：V₂ + V₂ H₂₁ Σ₁₁ H₁₂ V₂，都在估計尺度（log_par 等）上
cut_corrected_cov <- function(mods, fit1, fit2, data, inits, run) {
  psi <- mods$psi
  joint <- suppressMessages(run(mods$joint, data, inits))
  jn <- names(joint$obj$par)
  n1 <- names(fit1$par)
  n2 <- names(fit2$par)
  par <- numeric(length(jn))
  names(par) <- jn
  for (v in unique(jn)) {
    src <- if (v %in% psi) fit1$par[n1 == v] else fit2$par[n2 == v]
    if (length(src) != sum(jn == v)) {
      stop(sprintf("jaba: cut(): `%s` has %d free elements in the joint model but %d in the module fit", v,
        sum(jn == v), length(src)), call. = FALSE)
    }
    par[jn == v] <- src
  }
  # 估計尺度要一致（例如 ψ 裡的 SD 在兩個模式都用 log）
  for (v in psi) {
    if ((v %in% joint$layers$log_par) != (v %in% fit1$model$layers$log_par)) {
      stop(sprintf("jaba: cut(): `%s` is on different estimation scales in the two modules", v), call. = FALSE)
    }
  }
  obj <- if (!is.null(joint$sr_adaptive)) adaptive_obj(joint, par, joint$sr_adaptive) else joint$obj
  # jaba.torch D1：第二步用 torch 時，H₂₁ 也用 torch 算（研究組 P-M2：一次配適不混用兩個引擎的數字）。
  # outer_hessian() 在 torch 物件上把內層收緊到 1e-12（eng_D1 §3.1）
  if (is_torch_laplace(fit2$model$obj)) {
    tc <- fit2$model$torch_control
    obj <- tryCatch(torch_laplace_obj(joint, par, n_chunk = tc$chunks, n_threads = tc$threads), error = function(e) {
      stop("jaba: cut(): the joint model for the corrected SE cannot use laplace_engine = \"torch\": ",
        sub("^jaba\\.torch: ", "", conditionMessage(e)), call. = FALSE)
    })
  }
  h <- outer_hessian(obj, par)
  i_psi <- which(jn %in% psi)
  i_beta <- which(!jn %in% psi)
  # 聯合模式的 β 順序要和第二步一致
  if (!identical(jn[i_beta], n2)) stop("jaba: cut(): the joint model's parameters do not line up with stage 2", call. = FALSE)
  h21 <- h[i_beta, i_psi, drop = FALSE]
  v2 <- vcov(fit2)
  s11 <- vcov(fit1)[n1 %in% psi, n1 %in% psi, drop = FALSE]
  a <- v2 %*% h21
  extra <- a %*% s11 %*% t(a)
  cov <- v2 + extra
  dimnames(cov) <- dimnames(v2)
  list(cov = cov, cross = h21, joint = joint, joint_par = par)
}

# 模組 1 的單位 → 第二步的單位（doc3 §4.4：兩步要在較粗的單位上對齊）。用潛在元素的名稱對應：
# 模組 1 的 theta[3] 在第二步屬於哪個學校。回傳長度 = 模組 1 單位數的整數向量
cut_unit_map <- function(fit1, fit2) {
  units_of <- function(model) {
    lay <- model$layers
    unit_labels(model$ir, c(lay$random, lay$sr), lay$marginalize, model$idx)
  }
  u1 <- units_of(fit1$model)
  u2 <- units_of(fit2$model)
  pos <- match(u1$unit_nodes, u2$unit_nodes)
  if (anyNA(pos)) {
    stop(sprintf("jaba: cut(): the measurement module's latent element %s is not in stage 2",
      u1$unit_nodes[which(is.na(pos))[1]]), call. = FALSE)
  }
  to2 <- u2$unit_of_node[pos]
  map <- tapply(to2, u1$unit_of_node, unique)
  if (any(lengths(map) != 1)) stop("jaba: cut(): a measurement-module unit spans several stage-2 units", call. = FALSE)
  list(map = as.integer(unlist(map)), n1 = u1$n_unit, n2 = u2$n_unit)
}

# 堆疊 M 估計量的三明治共變異（Stefanski & Boos 2002）：兩步估計解
#   Σ_b s₁_b(ψ) = 0（模組 1 的 score，含 jaba 加的 SD 等參數）、Σ_b s₂_b(ψ, β) = 0（第二步）。
#   A = [[A₁₁, 0], [A₂₁, A₂₂]]：A₁₁、A₂₂ 是兩步各自的負對數概似 Hessian，A₂₁ 是聯合模式的交叉區塊
#   （cut_corrected_cov() 的 H₂₁，只在 ψ 的欄非 0）；B = Σ_b (s₁_b, s₂_b)(s₁_b, s₂_b)'，b 是第二步的單位，
#   模組 1 的逐單位 score 先加總到第二步的單位（cut_unit_map()）。V = A⁻¹ B A⁻ᵀ，取 β 的區塊。
# B 的交叉項 Σ s₂ s₁' 就是 doc3 §3.2 的 R_I（同一份資料時不為 0）；它為 0、而且 B = A（資訊等式）時，
# V 的 β 區塊退化成 cut(se = "corrected") 的 V₂ + V₂ H₂₁ Σ₁₁ H₁₂ V₂。
# 用堆疊的形式而不照抄 Pompe et al. 式 11–12，正負號不必另外核對（doc3 §6 風險 2）
cut_sandwich_cov <- function(mods, fit1, fit2, h21) {
  um <- cut_unit_map(fit1, fit2)
  cw1 <- jaba_casewise(fit1)
  cw2 <- jaba_casewise(fit2)
  if (nrow(cw1$scores) != um$n1 || nrow(cw2$scores) != um$n2) {
    stop("jaba: cut(): the unit scores do not line up with the unit labels", call. = FALSE)
  }
  s1 <- rowsum(cw1$scores, um$map, reorder = TRUE)
  s1_full <- matrix(0, um$n2, ncol(s1))
  s1_full[as.integer(rownames(s1)), ] <- s1
  s2 <- cw2$scores
  p1 <- ncol(s1_full)
  p2 <- ncol(s2)
  n1 <- names(fit1$par)
  a11 <- solve(fit_cov(fit1)$cov)
  a22 <- solve(fit_cov(fit2)$cov)
  a21 <- matrix(0, p2, p1)
  a21[, n1 %in% mods$psi] <- h21
  cov <- stacked_sandwich(a11, a21, a22, crossprod(cbind(s1_full, s2)))
  dimnames(cov) <- list(names(fit2$par), names(fit2$par))
  list(cov = cov, r_i = crossprod(s2, s1_full), n_unit = um$n2, scores1 = s1_full, scores2 = s2)
}

# Mancl & DeRouen (2001) 偏誤修正的三明治，寫成參數空間的形式（doc3 §3.2）。
# GEE 的 MD 把殘差換成 (I - H_bb)⁻¹ r_b，H_bb = D_b A⁻¹ D_b' V_b⁻¹。用 push-through 恆等式
#   D' V⁻¹ (I - D A⁻¹ D' V⁻¹)⁻¹ = (I - A_b A⁻¹)⁻¹ D' V⁻¹，A_b = D_b' V_b⁻¹ D_b，
# 等於把分數換成 (I - A_b A⁻¹)⁻¹ ψ_b = A (A - A_b)⁻¹ ψ_b，所以
#   V_MD = A⁻¹ B_MD A⁻ᵀ = Σ_b d_b d_b'，d_b = (A - A_b)⁻¹ ψ_b
# 也就是刪掉單位 b 的一步 jackknife 位移的平方和。對一般 M 估計量只要有逐單位的 A_b：這裡是堆疊的
#   A_b = [[A₁₁_b, 0], [A₂₁_b, A₂₂_b]]，A₁₁_b 是模組 1 在單位 b 內的負對數概似 Hessian（模組 1 的單位先加總到
# 第二步的單位），A₂₁_b、A₂₂_b 取自聯合模式（ψ 也當參數的第二步）的逐單位 Hessian
cut_md_cov <- function(mods, fit1, fit2, cr, sandwich) {
  um <- cut_unit_map(fit1, fit2)
  # 模組 1 的單位先加總到第二步的單位再取 Hessian
  sh1 <- unit_score_hessian(fit1$model, fit1$par, group = um$map)
  jn <- names(cr$joint_par)
  i_psi <- which(jn %in% mods$psi)
  i_beta <- which(!jn %in% mods$psi)
  # 聯合模式只要第二步參數（β）那幾列：A₂₁_b、A₂₂_b
  sh2 <- unit_score_hessian(cr$joint, cr$joint_par, rows = i_beta)
  if (sh1$n_unit > um$n2 || sh2$n_unit != um$n2) {
    stop("jaba: cut(): the unit Hessians do not line up with the unit labels", call. = FALSE)
  }
  n1 <- names(fit1$par)
  p1 <- length(n1)
  i_psi1 <- which(n1 %in% mods$psi)
  p2 <- length(i_beta)
  a1_unit <- array(0, c(p1, p1, um$n2))
  a1_unit[, , seq_len(sh1$n_unit)] <- sh1$hess
  a11 <- solve(fit_cov(fit1)$cov)
  a22 <- solve(fit_cov(fit2)$cov)
  a21 <- matrix(0, p2, p1)
  a21[, i_psi1] <- cr$cross
  a_all <- rbind(cbind(a11, matrix(0, p1, p2)), cbind(a21, a22))
  psi_mat <- cbind(sandwich$scores1, sandwich$scores2)
  v <- matrix(0, p1 + p2, p1 + p2)
  a_sum <- matrix(0, p1 + p2, p1 + p2)
  lev <- numeric(um$n2)
  for (b in seq_len(um$n2)) {
    a21_b <- matrix(0, p2, p1)
    a21_b[, i_psi1] <- sh2$hess[i_beta, i_psi, b]
    a_b <- rbind(cbind(a1_unit[, , b], matrix(0, p1, p2)), cbind(a21_b, sh2$hess[i_beta, i_beta, b]))
    a_sum <- a_sum + a_b
    # 槓桿：A⁻¹ A_b 的最大特徵值（模）。接近 1 時 A - A_b 近奇異，修正爆大
    lev[b] <- max(Mod(eigen(solve(a_all, a_b), only.values = TRUE)$values))
    d_b <- solve(a_all - a_b, psi_mat[b, ])
    v <- v + tcrossprod(d_b)
  }
  i2 <- p1 + seq_len(p2)
  cov <- v[i2, i2, drop = FALSE]
  dimnames(cov) <- list(names(fit2$par), names(fit2$par))
  # 逐單位 Hessian 的總和應接近 A（差的是不屬於任何單位的部分與求積誤差）
  list(cov = cov, a_rel_diff = max(abs(a_sum - a_all)) / max(abs(a_all)), leverage = lev)
}

# 堆疊三明治 A⁻¹ B A⁻ᵀ 的第二步區塊；A = [[A₁₁, 0], [A₂₁, A₂₂]]。
# B = blockdiag(A₁₁, A₂₂)（資訊等式、R_I = 0）時等於 V₂ + V₂ A₂₁ A₁₁⁻¹ A₂₁' V₂（cut(se = "corrected")）
stacked_sandwich <- function(a11, a21, a22, b) {
  p1 <- nrow(a11)
  p2 <- nrow(a22)
  a <- rbind(cbind(a11, matrix(0, p1, p2)), cbind(a21, a22))
  a_inv <- solve(a)
  v <- a_inv %*% b %*% t(a_inv)
  i2 <- p1 + seq_len(p2)
  v[i2, i2, drop = FALSE]
}

#' Posterior bootstrap for a two-step cut() fit
#'
#' Refits both steps of a `cut()` model `n_boot` times with random unit
#' weights `w_b ~ Exp(1)`, the same weights in both steps (Pompe, Holmes and
#' Latuszynski's PBMI, Algorithm 1). Units are those of stage 2 (schools when
#' students are nested in schools), and each measurement-module unit gets the
#' weight of the stage-2 unit it belongs to. The spread of the refitted stage-2
#' estimates is the uncertainty of the two-step estimator, also when the model
#' is misspecified.
#'
#' Each replicate fits two weighted models, so this takes about `n_boot` times
#' two `jaba_ml(weights = )` fits.
#'
#' @param fit A result of `jaba(model, data, method = "ml")` where the model
#'   has `|> cut()`.
#' @param n_boot Number of bootstrap replicates.
#' @param seed Random seed; the global RNG state is restored on exit.
#' @param level Confidence level of the percentile intervals.
#' @return A list with `summary` (stage-2 parameters on the estimation scale:
#'   estimate, bootstrap SD, percentile interval), the replicates (`draws`),
#'   the weights and the number of failed replicates.
#' @export
jaba_pbmi <- function(fit, n_boot = 200, seed = 1, level = 0.95) {
  if (!inherits(fit, "jaba_cut")) stop("jaba_pbmi: needs a cut() fit from jaba(..., method = \"ml\")", call. = FALSE)
  md <- fit$modular
  rf <- md$refit
  fit1 <- md$stage1
  um <- cut_unit_map(fit1, fit)
  local_seed(seed)
  # 起始值：原本兩步的估計值
  start1 <- utils::modifyList(rf$start_of(rf$mods$m1), jaba_values(fit1))
  start2 <- utils::modifyList(rf$start_of(rf$mods$m2), jaba_values(fit))
  draws <- matrix(NA_real_, n_boot, length(fit$par), dimnames = list(NULL, names(fit$par)))
  weights <- matrix(NA_real_, n_boot, um$n2)
  fails <- character()
  for (b in seq_len(n_boot)) {
    w2 <- stats::rexp(um$n2)
    weights[b, ] <- w2
    w1 <- w2[um$map]
    one <- tryCatch({
      f1 <- suppressMessages(rf$run(rf$mods$m1, cut_data1(rf$mods, rf$data), start1, "ml", list(weights = w1)))
      d2 <- c(rf$data, jaba_values(f1)[md$psi])
      f2 <- suppressMessages(rf$run(rf$mods$m2, d2, start2, "ml", list(weights = w2)))
      f2$par
    }, error = function(e) e)
    if (inherits(one, "error")) {
      fails <- c(fails, conditionMessage(one))
      next
    }
    draws[b, ] <- one
  }
  ok <- stats::complete.cases(draws)
  if (sum(ok) < 2) stop("jaba_pbmi: fewer than 2 replicates succeeded: ", fails[1], call. = FALSE)
  if (any(!ok)) {
    warning(sprintf("jaba_pbmi: %d of %d replicates failed and are dropped; first error: %s", sum(!ok), n_boot,
      fails[1]), call. = FALSE)
  }
  dr <- draws[ok, , drop = FALSE]
  a <- (1 - level) / 2
  qs <- apply(dr, 2, stats::quantile, probs = c(a, 1 - a))
  summary <- data.frame(par = outer_labels(fit$model), est = unname(fit$par), boot_sd = apply(dr, 2, stats::sd),
    lower = qs[1, ], upper = qs[2, ], row.names = NULL)
  list(summary = summary, draws = draws, weights = weights, n_failed = sum(!ok), level = level)
}

# method = "bayes"：cut 後驗 p₁(ψ | Y) p(β | Y, ψ)（Plummer 2015 式 2；doc3 §3.3 的 E）
#   1. 模組 1 用 ELGM，抽 ψ⁽ᵐ⁾ ~ p₁(ψ | Y)，m = 1..M（jaba_draws()：k > 1 用 SIR）；
#   2. 每個 ψ⁽ᵐ⁾ 放進 data，第二步的模式用 ELGM，再從 p(β | Y, ψ⁽ᵐ⁾) 抽樣；
#   3. M 組抽樣等權合併，就是 β 的 cut 邊際（Plummer 2015 式 4 的多重插補）。
# 第 2 步對每個 ψ 都是確定性的求積，不需要巢狀 MCMC。
# feedback = TRUE（doc3 §3.3 的 F，2026-12-06 改）：完整模式（不加 cut）也用 ELGM 估一次，和 cut 後驗並排比較
# 每個 β 的平均數差（以完整模式的 SD 為單位）與 SD 比。原本的設計是用重要性權重
# w_m ∝ p(Y | ψ⁽ᵐ⁾) / p₁(Y | ψ⁽ᵐ⁾) 從 cut 抽樣回收完整後驗（Jacob et al. 2017 §5.3 的同資料版），實測不可用：
#   - 分子用原模式：模組 1 用 θ ~ N(0, 1) 定 ψ 的位置與尺度，原模式用結構部分的慣例，兩者的 ψ 差一個位移或倍數，
#     沒有設錯的多層 Rasch 的 ESS 也只有 16.5／50；
#   - 分子用第二步的模式（含 jaba 加的位置、尺度）：ψ 與位置參數一起時，共同平移的方向只受先驗限制，
#     目標分布在這個方向很散，常態玩具例的 ESS 25.3／40、多層 Rasch 24.5／50。
# 兩種情形的 ESS 都混進了「單位慣例」，不只是回饋。jaba 的 ELGM 本來就能直接算完整後驗，所以改成直接比較 β。
cut_bayes <- function(mods, data, start_of, run) {
  if (identical(mods$mode, "deterministic")) {
    return(cut_bayes_deterministic(mods, data, start_of, run))
  }
  t0 <- proc.time()[["elapsed"]]
  psi <- mods$psi
  n_draw <- as.integer(mods$draws)
  fit_b <- function(m, d, inits, extra = list()) run(m, d, inits, "bayes", extra = extra)
  stage2_extra <- list(check_draws = 0)
  fit1 <- fit_b(mods$m1, cut_data1(mods, data), start_of(mods$m1))
  u1 <- jaba_draws(fit1, n = n_draw, seed = mods$seed)
  psi_list <- lapply(seq_len(n_draw), \(m) bayes_values(fit1, u1[m, ])[psi])
  psi_mat <- do.call(rbind, lapply(psi_list, flat_values))
  # 每個條件後驗抽多少：合併後約 4000 個，至少 50
  n_within <- max(50L, ceiling(4000 / n_draw))
  warm2 <- start_of(mods$m2)
  stage2 <- vector("list", n_draw)
  pieces <- vector("list", n_draw)
  cond_mean <- vector("list", n_draw)
  fails <- character()
  for (m in seq_len(n_draw)) {
    d_m <- c(data, psi_list[[m]])
    f2 <- tryCatch(suppressMessages(fit_b(mods$m2, d_m, warm2, extra = stage2_extra)), error = function(e) e)
    if (inherits(f2, "error")) {
      fails <- c(fails, conditionMessage(f2))
      next
    }
    # 下一個 ψ 從這個眾數開始（相鄰的抽樣眾數很近）
    warm2 <- utils::modifyList(warm2, bayes_values(f2, f2$mode))
    dr <- jaba_draws(f2, n = n_within, seed = mods$seed + m)
    pieces[[m]] <- dr
    cond_mean[[m]] <- colMeans(dr)
    stage2[[m]] <- f2[c("summary", "log_ml", "method", "sec", "polish")]
  }
  ok <- !vapply(pieces, is.null, logical(1))
  if (sum(ok) < 2) {
    stop(sprintf("jaba: cut(): stage 2 failed at %d of %d stage-1 draws (%s)", sum(!ok), n_draw, fails[1]),
      call. = FALSE)
  }
  if (any(!ok)) {
    warning(sprintf("jaba: cut(): stage 2 failed at %d of %d stage-1 draws and these are dropped; first error: %s",
      sum(!ok), n_draw, fails[1]), call. = FALSE)
  }
  pooled <- do.call(rbind, pieces[ok])
  # 合併後的變異裡，ψ 的不確定性（條件平均數之間的變異）占多少
  cm <- do.call(rbind, cond_mean[ok])
  share <- apply(cm, 2, stats::var) / apply(pooled, 2, stats::var)
  pooled_summary <- weighted_summary(pooled, rep(1 / nrow(pooled), nrow(pooled)))
  feedback <- NULL
  if (mods$feedback) {
    full <- suppressMessages(fit_b(mods$full, data, start_of(mods$full)))
    feedback <- list(table = cut_compare(pooled_summary, full$summary), full = full)
  }
  out <- list(model = NULL, method = sprintf("cut posterior: stage 1 %s; stage 2 by ELGM at %d stage-1 draws",
      fit1$method, sum(ok)),
    summary = pooled_summary, draws = pooled,
    sec = proc.time()[["elapsed"]] - t0,
    modular = list(method = "cut_elgm", psi = psi, stage1 = fit1, psi_draws = psi_mat, n_draw = sum(ok),
      n_within = n_within, between_share = share, stage2 = stage2[ok], added = mods$added, feedback = feedback,
      module1 = mods$m1, module2 = mods$m2))
  if (!is.null(mods$from)) out$modular$from <- cut_from_info(mods$from)
  class(out) <- c("jaba_cut_bayes", "jaba_bayes")
  out$summary_orig <- orig_scale_summary(out)
  out
}

# 確定性 cut 後驗（Phase 5）：對模組 1 的 ELGM 格點節點與帶號權重逐節點配適模組 2，
# 以 lumos_latent_marginal / lumos_signed_mixture 嚴格解析合成（零 MC 雜訊），並記錄 log_ml_2 供 jaba_smi() 使用
# jaba_smi() 需要的 Stage-2 節點建構器；第一次用到時才編譯
smi_lazy_inputs <- function(m2, data, psi_list, inits2) {
  cache <- NULL
  build_node <- function(psi_vals_g) {
    if (is.null(cache)) {
      cache <<- attr(build_fast_stage2_solver(
        m2_dsl = m2, data_base = data, psi_vals0 = psi_list[[1L]], inits2 = inits2,
        bayes = TRUE, points = NULL, adaptive = TRUE, lower = NULL, upper = NULL,
        control = list(iter.max = 1000L, eval.max = 2000L)
      ), "build_node")
    }
    cache(psi_vals_g)
  }
  list(psi_list = psi_list, build_node = build_node, warm = NULL,
    control = list(iter.max = 1000L, eval.max = 2000L))
}

cut_bayes_deterministic <- function(mods, data, start_of, run) {
  t0 <- proc.time()[["elapsed"]]
  psi <- mods$psi
  fit_b <- function(m, d, inits, extra = list()) run(m, d, inits, "bayes", extra = extra)
  stage2_extra <- list(check_draws = 0)
  if (identical(mods$stage2_elgm %||% TRUE, TRUE)) {
    # 若為 torch 後端且未顯式關閉 elgm，階段 2 預設走較快的 ELGM 樣板（不適用時會自動退回 D1）
    stage2_extra$control <- list(torch = list(elgm = TRUE))
  }
  fit1 <- fit_b(mods$m1, cut_data1(mods, data), start_of(mods$m1))
  nw_info <- elgm_nodes_and_weights(fit1)
  phi_nodes <- nw_info$phi_nodes
  w1 <- nw_info$w
  n_g <- nrow(phi_nodes)
  if (n_g < 2L) {
    stop("jaba: cut(mode = \"deterministic\") requires Stage 1 ELGM quadrature with at least 2 nodes (k >= 2)",
      call. = FALSE)
  }

  psi_list <- lapply(seq_len(n_g), \(g) bayes_values(fit1, phi_nodes[g, ])[psi])
  psi_mat <- do.call(rbind, lapply(psi_list, flat_values))
  warm2 <- start_of(mods$m2)
  stage2 <- vector("list", n_g)
  fails <- character()
  for (g in seq_len(n_g)) {
    d_g <- c(data, psi_list[[g]])
    f2 <- tryCatch(suppressMessages(fit_b(mods$m2, d_g, warm2, extra = stage2_extra)), error = function(e) e)
    if (inherits(f2, "error")) {
      fails <- c(fails, conditionMessage(f2))
      next
    }
    warm2 <- utils::modifyList(warm2, bayes_values(f2, f2$mode))
    stage2[[g]] <- f2[c("summary", "log_ml", "method", "sec", "polish")]
  }

  ok <- !vapply(stage2, is.null, logical(1))
  if (sum(ok) < 2L) {
    stop(sprintf("jaba: cut(mode = \"deterministic\"): stage 2 failed at %d of %d stage-1 nodes (%s)",
      sum(!ok), n_g, fails[1]), call. = FALSE)
  }
  if (any(!ok)) {
    warning(sprintf("jaba: cut(mode = \"deterministic\"): stage 2 failed at %d of %d stage-1 nodes and these are dropped; first error: %s",
      sum(!ok), n_g, fails[1]), call. = FALSE)
  }

  w1_ok <- w1[ok]
  w1_ok <- w1_ok / sum(w1_ok)
  st2_ok <- stage2[ok]
  n_ok <- length(st2_ok)
  par_names <- st2_ok[[1L]]$summary$par
  p2 <- length(par_names)
  cond_mean <- matrix(0, nrow = n_ok, ncol = p2, dimnames = list(NULL, par_names))
  cond_sd <- matrix(0, nrow = n_ok, ncol = p2, dimnames = list(NULL, par_names))
  log_ml_2 <- numeric(n_ok)
  for (g in seq_len(n_ok)) {
    cond_mean[g, ] <- st2_ok[[g]]$summary$mean
    cond_sd[g, ] <- st2_ok[[g]]$summary$sd
    log_ml_2[g] <- st2_ok[[g]]$log_ml
  }

  mix_res <- cut_det_mixture_summary(w1_ok, cond_mean, cond_sd, par_names)
  feedback <- NULL
  if (mods$feedback) {
    full <- suppressMessages(fit_b(mods$full, data, start_of(mods$full)))
    feedback <- list(table = cut_compare(mix_res$summary, full$summary), full = full)
  }

  out <- list(
    model = NULL,
    method = sprintf("cut posterior (deterministic): stage 1 %s; stage 2 at %d quadrature nodes",
      fit1$method, n_ok),
    summary = mix_res$summary,
    draws = NULL,
    sec = proc.time()[["elapsed"]] - t0,
    modular = list(
      method = "cut_elgm_deterministic",
      psi = psi,
      stage1 = fit1,
      psi_draws = psi_mat[ok, , drop = FALSE],
      psi_nodes = phi_nodes[ok, , drop = FALSE],
      w1 = w1_ok,
      cond_mean = cond_mean,
      cond_sd = cond_sd,
      log_ml_2 = log_ml_2,
      par_names = par_names,
      n_nodes = n_ok,
      between_share = mix_res$between_share,
      stage2 = st2_ok,
      added = mods$added,
      feedback = feedback,
      module1 = mods$m1,
      module2 = mods$m2,
      smi_inputs = smi_lazy_inputs(mods$m2, data, psi_list[ok], start_of(mods$m2))
    )
  )
  if (!is.null(mods$from)) out$modular$from <- cut_from_info(mods$from)
  class(out) <- c("jaba_cut_bayes", "jaba_bayes")
  out$summary_orig <- cut_det_orig_summary(mix_res$summary, w1_ok, cond_mean, cond_sd)
  out
}

# 由帶號/正權重與條件常態 (cond_mean, cond_sd) 解析合成邊際摘要與 between_share
cut_det_mixture_summary <- function(w, cond_mean, cond_sd, par_names) {
  p <- length(par_names)
  has_neg <- any(w < 0)
  ctor <- if (has_neg) lumos_signed_mixture else lumos_latent_marginal
  m_out <- numeric(p)
  sd_out <- numeric(p)
  q025 <- numeric(p)
  q500 <- numeric(p)
  q975 <- numeric(p)
  share <- numeric(p)
  names(share) <- par_names
  for (j in seq_len(p)) {
    mix_j <- ctor(weights = w, locs = cond_mean[, j], scales = cond_sd[, j])
    mj <- as.numeric(mix_j$mean$item())
    sj <- as.numeric(mix_j$stddev$item())
    m_out[j] <- mj
    sd_out[j] <- sj
    q025[j] <- as.numeric(mix_j$icdf(0.025)$item())
    q500[j] <- as.numeric(mix_j$icdf(0.5)$item())
    q975[j] <- as.numeric(mix_j$icdf(0.975)$item())
    bvar <- sum(w * (cond_mean[, j] - mj)^2)
    share[j] <- if (sj > 0) max(0, min(1, bvar / (sj^2))) else 0
  }
  sm <- data.frame(
    par = par_names, mean = m_out, sd = sd_out,
    q025 = q025, q500 = q500, q975 = q975,
    row.names = NULL
  )
  list(summary = sm, between_share = share)
}

cut_det_orig_summary <- function(sm, w, cond_mean, cond_sd) {
  is_log <- grepl("^log\\(", sm$par)
  if (!any(is_log)) return(NULL)
  par_orig <- sub("^log\\((.*)\\)$", "\\1", sm$par[is_log])
  idx <- which(is_log)
  m1 <- numeric(length(idx))
  sd1 <- numeric(length(idx))
  for (ii in seq_along(idx)) {
    j <- idx[ii]
    mu_g <- cond_mean[, j]
    s2_g <- cond_sd[, j]^2
    ex_g <- exp(mu_g + 0.5 * s2_g)
    ex2_g <- exp(2 * mu_g + 2 * s2_g)
    m1[ii] <- sum(w * ex_g)
    sd1[ii] <- sqrt(pmax(sum(w * ex2_g) - m1[ii]^2, 0))
  }
  data.frame(
    par = par_orig, mean = m1, sd = sd1,
    q025 = exp(sm$q025[is_log]), q500 = exp(sm$q500[is_log]), q975 = exp(sm$q975[is_log]),
    row.names = NULL
  )
}

# 外層的一個點（obj$par 的尺度）→ 模式裡的值（jaba_values() 的清單）
bayes_values <- function(fit, x) {
  fake <- structure(list(model = fit$model, par = stats::setNames(as.vector(x), names(fit$model$obj$par))),
    class = "jaba_fit")
  jaba_values(fake)
}

# 清單 → 具名向量：b = c(1, 2) → b[1]、b[2]
flat_values <- function(vals) {
  unlist(lapply(names(vals), \(v) {
    x <- as.vector(vals[[v]])
    stats::setNames(x, if (length(x) > 1) sprintf("%s[%d]", v, seq_along(x)) else v)
  }))
}

# 加權抽樣的摘要（欄位同 jaba_elgm() 的 $summary）
weighted_summary <- function(x, w) {
  w <- w / sum(w)
  m <- colSums(w * x)
  s <- sqrt(pmax(colSums(w * x^2) - m^2, 0))
  qs <- apply(x, 2, weighted_quantile, w = w, probs = c(0.025, 0.5, 0.975))
  data.frame(par = colnames(x), mean = unname(m), sd = unname(s), q025 = qs[1, ], q500 = qs[2, ], q975 = qs[3, ],
    row.names = NULL)
}

# cut 後驗與完整模式後驗的比較（兩邊都有的參數）：平均數差以完整模式的 SD 為單位，SD 比 = cut / 完整
cut_compare <- function(cut_sm, full_sm) {
  common <- intersect(cut_sm$par, full_sm$par)
  a <- cut_sm[match(common, cut_sm$par), ]
  b <- full_sm[match(common, full_sm$par), ]
  data.frame(par = common, cut_mean = a$mean, full_mean = b$mean, shift = (a$mean - b$mean) / b$sd,
    cut_sd = a$sd, full_sd = b$sd, sd_ratio = a$sd / b$sd, row.names = NULL)
}

#' @export
print.jaba_cut_bayes <- function(x, digits = 4, ...) {
  md <- x$modular
  cat(sprintf("jaba cut() posterior: %s from the measurement module only (no feedback from the structural part)\n",
    paste(md$psi, collapse = ", ")))
  cut_from_print(md$from)
  if (identical(md$method, "cut_elgm_deterministic")) {
    cat(sprintf("  %d stage-1 quadrature nodes (deterministic, 0 MC noise)\n", md$n_nodes))
  } else {
    cat(sprintf("  %d stage-1 draws x %d stage-2 draws each\n", md$n_draw, md$n_within))
  }
  if (length(md$added) > 0) {
    cat(sprintf("  added by jaba for the scale set in stage 1: %s\n", paste(md$added, collapse = ", ")))
    cut_marker_note(md$added)
  }
  NextMethod()
  sh <- md$between_share
  cat(sprintf("  share of each posterior variance due to the stage-1 uncertainty: %s\n",
    paste(sprintf("%s %.2f", names(sh), sh), collapse = ", ")))
  cat("  stage 1: $modular$stage1\n")
  fb <- md$feedback
  if (!is.null(fb)) {
    cat(paste0("  compared with the full model without cut() (ELGM); shift = (cut mean - full mean) / full SD:\n"))
    print(fb$table, digits = digits, row.names = FALSE)
    sc <- grep("^cut_scale_", md$added, value = TRUE)
    if (length(sc) > 0) {
      cat(sprintf(paste0("  note: jaba added %s, so the structural parameters of %s are in the units the measurement ",
        "module set; their full-model values differ by that scale\n"), paste(sc, collapse = ", "),
        paste(sub("^cut_scale_", "", sc), collapse = ", ")))
    }
  }
  invisible(x)
}
