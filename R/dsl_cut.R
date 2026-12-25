# P4b（2026-12-15）：jaba_model() 的 cut() 拆模組（原本在 R/cut.R 的前半）。jaba_torch_cut()、jaba_smi() 與
# jaba_fit() 用它；cut.R 其餘的 RTMB 部分（jaba_cut、cut_bayes、cut_se_auto 等）封存到 jaba-golden

# cut() 的設定：se（method = "ml"）；draws、feedback、seed、mode（method = "bayes"）
# from：模組 1 只用哪些觀測（jaba.torch 任務 2，TD28 語法 (b)；jaba 沒有。lab/jaba_torch/eng_U1_cut_from.md）
cut_args <- c("se", "draws", "feedback", "seed", "from", "mode")
# 模組 1 的資料：寫了 cut(from = y[cond]) 時加上切好的列（沒寫時原樣回傳 data，不經過 c()）
cut_data1 <- function(mods, data) {
  if (!is.null(mods$from)) data <- c(data, mods$from$data1)
  if (!is.null(mods$data1_extra)) data <- c(data, mods$data1_extra)
  data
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
cut_inside <- function(e) {
  if (!is.call(e)) return(FALSE)
  if (identical(e[[1]], as.name("cut"))) return(TRUE)
  any(vapply(as.list(e)[-1], cut_inside, logical(1)))
}
# 從一份模式碼切出兩步需要的三個模式（doc3 §4.2）。model 是內嵌語法（jaba_dsl）；BUGS 碼的 cut() 已不支援
# （2026-12-20 封存至 jaba.torch-legacy）
cut_modules <- function(model, data, latent_arg = NULL) {
  if (!inherits(model, "jaba_dsl")) {
    stop("jaba_cut: the model must come from jaba_model() (BUGS code with cut() is not supported)", call. = FALSE)
  }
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
  setting <- function(a, default) {
    vals <- unique(lapply(sp[is_cut], \(x) {
      v <- x$cut[[a]]
      if (is.null(v)) NULL else eval(v, model$env)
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
  peeled <- lapply(rhs_of, cut_peel)
  wrap_names <- lapply(peeled, \(p) vapply(p$wraps, \(w) as.character(w[[1]]), character(1)))
  integ <- c("quadrature", "grid", "laplace", "enumerate", "vi", "variational", "integrate")
  is_latent_marked <- vapply(wrap_names, \(w) any(w %in% integ), logical(1))
  # cut() 的變數要有自己的分配敘述（下面按名稱取值）
  no_decl <- setdiff(psi, name_of[vapply(stmts, \(s) identical(s[[1]], as.name("~")), logical(1))])
  if (length(no_decl) > 0) {
    stop(sprintf(paste0("jaba: `%s` is wrapped in cut() but has no distribution of its own; declare one, for ",
      "example `%s ~ dnorm(0, sd = 10)`, so that it can be estimated in the first step"), no_decl[1], no_decl[1]),
      call. = FALSE)
  }
  # 先驗含未知超參數的參數（b ~ normal(0, sb)）在第一步用 Laplace 積掉，可以寫明 laplace()
  stoch_unknown <- name_of[is_stoch & !is_obs]
  hier <- vapply(psi, \(v) {
    up <- all.vars(peeled[[v]]$dist)
    repeat {
      new <- setdiff(unlist(lapply(rhs_of[intersect(up, name_of[!is_stoch])], all.vars)), up)
      if (!length(new)) break
      up <- c(up, new)
    }
    any(setdiff(stoch_unknown, v) %in% up)
  }, logical(1))
  marks <- lapply(wrap_names[psi], intersect, integ)
  is_latent_marked[psi] <- lengths(marks) > 0L & !(hier & vapply(marks, identical, logical(1), "laplace"))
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
  is_cat <- function(v) identical(peeled[[v]]$dist[[1]], as.name("categorical"))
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
  fam <- "normal"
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
    # 有元素被 fix() 固定的潛在變項：固定值定了位置，兩個不同的固定值也定了尺度。模組 1 用平均數與 SD 都自由的常態分配，
    # 模組 2 照原式（題目參數已經在固定值的量尺上，不補位置與尺度）
    if (has_fix(v)) {
      held <- as.numeric(jaba_fixed_values(model, v, data))
      held <- unique(held[!is.na(held)])
      mult <- unique(unlist(lapply(obs_exprs, paired_names, ops = "*", a = v, b = params1)))
      if (length(held) < 2L && length(mult[!vapply(mult, has_fix, logical(1))])) {
        stop(sprintf(paste0("jaba_cut: fix() holds `%s` at one value only, which does not set its scale while `%s` is free. ",
          "Fix two or more different values, or fix an element of `%s` in place of `%s`"), v, mult[1L], mult[1L], v), call. = FALSE)
      }
      la <- cut_normal_args(peeled[[v]]$dist, v)
      loc <- fresh(paste0("cut_loc_", v))
      sd_name <- fresh(paste0("cut_sd_", v))
      m1[[loc]] <- call("~", as.name(loc), quote(normal(0, 5)))
      m1[[sd_name]] <- call("~", as.name(sd_name), quote(half_normal(1)))
      m1[[v]] <- call("~", as.name(v), cut_wrap(la$rebuild(as.name(loc), as.name(sd_name), "sd"), peeled[[v]]$wraps))
      info[[v]] <- list(fix_scale = FALSE, added = character())
      next
    }
    # 乘在 θ 上、所有元素都自由的參數（鑑別度、負荷量）：尺度由它們決定，模組 1 的 SD 固定為 1（doc3 §4.2 第 4 條）
    mult <- unique(unlist(lapply(obs_exprs, paired_names, ops = "*", a = v, b = params1)))
    mult_free <- mult[!vapply(mult, has_fix, logical(1))]
    fix_scale <- length(mult_free) > 0
    # 和 θ 相加減、在 ψ 裡、所有元素都自由的參數（難度、截距）：第二步要補位置參數（第 5 條）
    add <- unique(unlist(lapply(obs_exprs, paired_names, ops = c("+", "-"), a = v, b = psi)))
    add_free <- add[!vapply(add, has_fix, logical(1))]
    need_loc <- length(add_free) > 0
    need_scale <- fix_scale && all(mult_free %in% psi)
    la <- cut_normal_args(peeled[[v]]$dist, v)
    new_stmts <- list()
    if (fix_scale) {
      d1 <- la$rebuild(0, 1, "sd")
    } else {
      sd_name <- fresh(paste0("cut_sd_", v))
      d1 <- la$rebuild(0, as.name(sd_name), "sd")
      new_stmts[[sd_name]] <- call("~", as.name(sd_name), quote(half_normal(1)))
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
      st2[[loc]] <- call("~", as.name(loc), quote(normal(0, 5)))
      added <- c(added, loc)
    }
    if (need_scale && !uses_any(la$scale, c(unknown, name_of[!is_stoch]))) {
      sc <- fresh(paste0("cut_scale_", v))
      sc2 <- call("*", as.name(sc), as.name(sc))
      s2 <- switch(la$kind, tau = call("/", s2, sc2), var = call("*", s2, sc2), call("*", as.name(sc), s2))
      st2[[sc]] <- call("~", as.name(sc), quote(half_normal(1)))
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
  # 只有 ψ 的先驗用到的超參數（b ~ normal(0, sb) |> cut() 的 sb）只屬於第一步：第二步沒有敘述用它，留著會停下
  m2 <- c(st2, stmts[!name_of %in% psi])
  above <- unlist(lapply(rhs_of[psi], all.vars))
  repeat {
    drop <- vapply(names(m2), \(v) v %in% above && (v %in% params1 || v %in% name_of[!is_stoch] && uses_any(rhs_of[[v]], params1)) &&
      !any(vapply(m2[names(m2) != v], \(s) uses_any(s[[3L]], v), logical(1))), logical(1))
    if (!any(drop)) break
    above <- c(above, unlist(lapply(rhs_of[names(m2)[drop]], all.vars)))
    m2 <- m2[!drop]
  }
  body2 <- as.call(c(list(as.name("{")), unname(m2)))
  # 交叉 Hessian 用的聯合模式：第二步的模式加回 ψ 的敘述
  body_joint <- as.call(c(list(as.name("{")), unname(c(st2, stmts))))
  # 回饋檢查（F）用的完整模式：原模式拿掉 cut()，不加位置、尺度
  body_full <- as.call(c(list(as.name("{")), unname(stmts_full)))
  mk <- function(b) {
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
# 常態潛在變項的平均數與尺度，以及換掉它們重建分配的函數（內嵌語法：normal(mu, sigma, ...)）
cut_normal_args <- function(d, v) {
  a <- as.list(d)[-1]
  an <- names(a) %||% rep("", length(a))
  names(a) <- an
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
  list(mu = a$mu, scale = a$sigma, kind = "sigma", rebuild = rebuild)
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
# 一個敘述 → list(stmt = 拿掉 cut() 的敘述, cut = cut() 的引數（沒有 cut 是 NULL）)
cut_split <- function(s) {
  if (!is.call(s) || !identical(s[[1]], as.name("~"))) return(list(stmt = s, cut = NULL))
  rhs <- s[[3]]
  if (!is.call(rhs) || !identical(rhs[[1]], as.name("cut"))) {
    # cut() 只能在最後：b ~ normal() |> cut() |> fix() 不支援
    if (cut_inside(rhs)) {
      stop(sprintf("jaba_model: write cut() last: `%s ~ dist(...) |> cut()`", deparse1(s[[2]])), call. = FALSE)
    }
    return(list(stmt = s, cut = NULL))
  }
  args <- as.list(rhs)[-(1:2)]
  nm <- names(args) %||% rep("", length(args))
  if (length(rhs) < 2 || any(nm == "") || !all(nm %in% cut_args)) {
    stop(sprintf("jaba_model: write `%s ~ dist(...) |> cut()`; cut() takes %s", deparse1(s[[2]]),
      paste(paste(cut_args, "="), collapse = ", ")), call. = FALSE)
  }
  s[[3]] <- rhs[[2]]
  list(stmt = s, cut = args)
}
cut_wrap <- function(dist, wraps) {
  for (w in rev(wraps)) {
    w[[2]] <- dist
    dist <- w
  }
  dist
}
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
# 一個名稱有沒有出現在式子裡
uses_any <- function(e, names) any(all.vars(e) %in% names)
