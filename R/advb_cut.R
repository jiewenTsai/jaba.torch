# exp-advb：切斷（cut）的兩步擬合（2026-12-19）
#
# 拆模組沿用 jaba.torch 的 cut_modules()（和產生器沿用 prog$unpack() 一樣，不重寫）：
#   模組 1：被切斷的參數 ψc 與它的量測部分。模組 2：其餘的參數，ψc 當成資料代入
# 兩個模組各自走 產生器 → lumos_setup() → lumos_fit()，所以引擎、節點、ψ 層都是同一套
#
# 標準誤（se = "corrected"，切斷後驗的標準誤：第二步的後驗變異加上第一步的不確定性。兩步用同一批單位時，它不是
# 估計值在重複抽樣下的標準差，因為沒有兩步分數的共變數；se = "sandwich" 才是）：
#   V = V2 + V2 C V1 Cᵀ V2，C = d(第二步的梯度)/d(ψc)，V1 是 ψc 的共變數，V2 是第二步外層參數的共變數
#   C 用前向差分：ψc 沿著 V1 的每個主軸移 h 個標準誤，在第二步的估計值上算梯度。第二步的模式另外編譯一次、把 ψc 當成
#   參數（ψc ~ flat()，不進最佳化），移動 ψc 只是換一個輸入值，不必每次重建模式
#   只修正第二步的外層參數。第二步 ψ 層的變數照原樣
# se = "sandwich"（兩步堆疊的三明治，不必假設兩步的模式都對）：每個單位的影響函數
#   IF1_i = J V1 s1_i（ψc，自然尺度），IF2_i = V2 (s2_i - C IF1_i)，V = sum_i IF2_i IF2_iᵀ，s 是 jaba_casewise() 的分數
# 被切斷的變數要是第一步的外層參數或 ψ 層變數。其他情形（每個單位的潛在變項）拒絕
cut_fit <- function(model, data, inits = list(), se = c("corrected", "sandwich", "naive"), h = 1e-3, ...) {
  se_given <- !missing(se)
  se <- match.arg(se)
  mods <- cut_modules(model, data, inits)
  psi_c <- mods$psi
  # 模式裡 cut(se = ) 是 naive、corrected 或 sandwich、而且沒有給 se 引數時照模式
  if (!se_given && !is.null(mods$se) && as.character(mods$se) %in% c("corrected", "sandwich", "naive")) se <- as.character(mods$se)
  # 全部固定的參數沒有第一步可以估
  for (v in psi_c) {
    fx <- jaba_fixed_values(mods$m1, v, data)
    if (length(fx) && !anyNA(fx)) {
      stop(sprintf(paste0("jaba_cut: all values of `%s` are fixed by fix(), so there is nothing to estimate in the first stage. Give `%s` in `data`, ",
        "take its statement out of the model, and use jaba_fit()"), v, v), call. = FALSE)
    }
  }
  shared <- cut_shared_units(mods)
  if (se == "sandwich") cut_sandwich_ok(mods, shared)
  if (!is.null(mods$loose)) stop("jaba_cut: ", cut_text_loose(mods$loose), call. = FALSE)
  for (note in mods$notes) message("jaba_cut: ", note)
  # 模式裡 cut() 的設定：這條路（兩步的 ML / MAP）只認 se；draws、feedback 是抽樣用的。不靜默忽略
  if (!is.null(mods$se) && !as.character(mods$se) %in% c("auto", se)) {
    warning(sprintf("cut_fit: the model asks for cut(se = \"%s\"); the two-step fit uses se = \"%s\" (the `se` argument)",
      as.character(mods$se), se), call. = FALSE)
  }
  unused <- c(if (isTRUE(mods$feedback)) "feedback", if (!is.null(mods$draws) && !identical(as.numeric(mods$draws), 50)) "draws")
  if (length(unused)) warning("cut_fit: cut(", paste(unused, collapse = ", "), ") only applies to sampling; ignored here", call. = FALSE)
  # 起始值：使用者給的照用；jaba_cut() 加的 SD 與尺度從 1、位置與平均數從 0 開始
  start_of <- function(m) {
    nm <- all.vars(m$expr)
    st <- inits[intersect(names(inits), nm)]
    own <- mods$starts[intersect(names(mods$starts), setdiff(nm, names(st)))]
    c(st, own[lengths(own) > 0])
  }
  # ... 分流（2026-12-20 審查）：產生器的引數（points、coords、latent、share）給 gen_model()，
  # 節點與 Hessian 的設定（K、nodes、node_scale、hessian、seed……）給 lumos_setup()，其餘（threads、maxit、chunk……）給 lumos_fit()
  dots <- list(...)
  gen_keys <- c("points", "coords", "latent", "share")
  setup_keys <- setdiff(names(formals(lumos_setup)), c("module", "points"))
  fit_keys <- setdiff(names(formals(lumos_fit)), c("spec", "data", "se"))
  bad <- setdiff(names(dots), c(gen_keys, setup_keys, fit_keys))
  if (length(bad)) stop("cut_fit: unknown argument(s): ", paste(bad, collapse = ", "), call. = FALSE)
  gen_args <- dots[intersect(names(dots), gen_keys)]
  setup_args <- dots[intersect(names(dots), setup_keys)]
  fit_args <- dots[intersect(names(dots), fit_keys)]
  if (!is.null(dots$points)) setup_args$points <- dots$points
  build <- function(m, dat, st) {
    g <- do.call(gen_model, c(list(m, dat, inits = st), gen_args))
    if (!gen_ok(g)) {
      # 第一步換上的平均數與 SD 不在使用者的模式裡
      why <- cut_own_names(attr(g, "why"))
      stop("cut_fit: a module could not be turned into a function: ", why, call. = FALSE)
    }
    g
  }
  setup <- function(g, extra = list()) do.call(lumos_setup, c(list(g), utils::modifyList(setup_args, extra)))
  # fixed 分給擁有那個名稱的模組（兩步的參數不同）
  fixed_all <- fit_args$fixed
  if (!is.null(fixed_all)) {
    owners <- c(all.vars(mods$m1$expr), all.vars(mods$m2$expr))
    if (length(setdiff(names(fixed_all), owners))) {
      stop("cut_fit: fixed names that are not parameters of either module: ", paste(setdiff(names(fixed_all), owners), collapse = ", "), call. = FALSE)
    }
  }
  # 模式裡寫的方法沒有照用的（jaba_mark_notes()）：兩步合成一則。第一步停下時，離開之前說
  gens <- list()
  say_marks <- function(sp) {
    h <- jaba_mark_notes(gens, sp, cut = TRUE)
    if (length(h)) message("jaba_cut: ", paste(h, collapse = ". "))
    gens <<- list()
  }
  on.exit(if (length(gens)) say_marks(sp1))
  sp1 <- NULL
  run <- function(m, dat, st, stage, se_fit = TRUE) {
    g <- build(m, dat, st)
    # jaba_cut() 自己固定的（第一步沒有定住的平均數與 SD）不用說；其餘的說明不能有 cut_ 開頭的名稱
    g$held_notes <- cut_own_names(grep("holds [^`]*`cut_(mean|sd|loc|scale)_", g$held_notes, value = TRUE, invert = TRUE))
    for (h in g$held_notes) message("jaba_cut, stage ", stage, ": ", h)
    fa <- fit_args
    fa$fixed <- NULL
    if (!is.null(fixed_all)) {
      fx <- fixed_all[intersect(names(fixed_all), names(g$par))]
      if (length(fx)) fa$fixed <- fx
    }
    sp <- setup(g)
    sp1 <<- sp
    gens[[stage]] <<- g
    if (stage == 2L) say_marks(sp)
    fa <- c(list(spec = sp, se = se_fit), fa)
    # 警告（訊息矩陣不正定）先留著：只因為一個 SD 的估計值是 0 時，下面固定它再算就有標準誤
    not_pd <- NULL
    again <- withCallingHandlers(jaba_class_fit(fa, g, setup, seed = setup_args$seed %||% 1L, caller = "jaba_cut"), warning = \(w) {
      if (!se_fit || !grepl("not positive definite", conditionMessage(w), fixed = TRUE)) return()
      not_pd <<- w
      invokeRestart("muffleWarning")
    })
    f <- again$fit
    g <- again$gm
    flat <- if (se_fit) cut_flat_scales(f)
    if (length(flat) && is.null(f$vcov)) {
      g2 <- g
      g2$par <- f$par
      fa$spec <- setup(g2)
      fa$fixed <- cut_hold(f, flat, fa$fixed)
      f2 <- tryCatch(suppressWarnings(jaba_run_fit(fa, g2)), error = \(e) NULL)
      if (!is.null(f2$vcov) && f2$convergence == 0L) {
        f <- f2
        not_pd <- NULL
      } else {
        flat <- NULL
      }
    }
    f <- jaba_held_fit(f, g)
    if (length(flat)) f <- cut_flat_se(f, flat)
    if (se_fit) f <- jaba_bound_se(f, caller = "jaba_cut")
    # 只因為界限上的參數而不正定時，jaba_bound_se() 已經拿掉它再算
    if (!is.null(not_pd) && is.null(f$vcov)) warning(not_pd)
    f <- jaba_dense_check(f, method = "mml", caller = "jaba_cut")
    jaba_check_df(m, f, caller = "jaba_cut")
    if (length(h <- jaba_mark_notes(list(g), sp, cut = TRUE))) f$records$marks <- h
    f$records$methods <- tryCatch(jaba_method_lines(g, f, "mml"), error = \(e) NULL)
    list(gen = g, fit = f)
  }
  # naive：第一步只要 ψc 的值，不算它的 Hessian 與共變數
  s1 <- run(mods$m1, cut_data1(mods, data), start_of(mods$m1), 1L, se_fit = se != "naive")
  # 第一步：ψc 在自然尺度的值與共變數。統一照 psi_c 順序索引，避免與 nat$var 順序不同造成張冠李戴
  nat <- lumos_natural(s1$fit)
  if (!all(psi_c %in% nat$var)) stop("cut_fit: cut variables must be parameters of the first module: ", paste(setdiff(psi_c, nat$var), collapse = ", "), call. = FALSE)
  pick_idx <- unlist(lapply(psi_c, \(v) which(nat$var == v)), use.names = FALSE)
  to_arr <- function(x, sh) {
    if (length(sh) <= 1L) return(x)
    # 產生器的自然尺度採行優先（column-major），一般 torch 張量採列優先（row-major）
    if (identical(nat$order, "col")) array(x, sh) else aperm(array(x, rev(sh)), rev(seq_along(sh)))
  }
  vals <- lapply(stats::setNames(psi_c, psi_c), \(v) to_arr(nat$est[nat$var == v], nat$shape[[v]]))
  v1 <- if (!is.null(nat$vcov)) nat$vcov[pick_idx, pick_idx, drop = FALSE]
  if (se != "naive" && is.null(v1)) stop("cut_fit: the first module has no covariance (its Hessian is not positive definite); use se = \"naive\"", call. = FALSE)
  # 切斷的參數在第一步沒有標準誤（停在界限上，或估計成 0）：第二步的標準誤把它當成已知。fix() 固定的不用說
  none <- unique(sub("\\[.*", "", c(s1$fit$records$at_bound, s1$fit$records$flat_scales)))
  known <- if (se != "naive") which(diag(v1) == 0 & rep(psi_c, lengths(vals)) %in% none)
  if (length(known)) {
    of <- unlist(lapply(psi_c, \(v) if (length(vals[[v]]) == 1L) v else sprintf("%s[%s]", v, elem_index(vals[[v]]))))[known]
    warning(sprintf(paste0("jaba_cut: %s %s no standard error in stage 1, so the standard errors of stage 2 take %s as known and can be too small"),
      paste(sprintf("`%s`", utils::head(of, 6L)), collapse = ", "), if (length(of) == 1L) "has" else "have", if (length(of) == 1L) "it" else "them"), call. = FALSE)
  }
  s2 <- run(mods$m2, c(data, vals), start_of(mods$m2), 2L)
  f2 <- s2$fit
  th2 <- setdiff(names(f2$par), f2$spec$psi)
  k2 <- length(lumos_pack(f2$par[th2]))
  out <- list(stage1 = s1$fit, stage2 = f2, cut = psi_c, cut_values = vals, vcov_cut = v1, par = f2$par, value = f2$value, vcov_naive = f2$vcov, vcov = f2$vcov, se_kind = "naive", shared_units = shared,
    added = mods$added, mapped = mods$mapped, notes = mods$notes)
  if (se != "naive" && !is.null(f2$vcov)) {
    x1 <- nat$est[pick_idx]
    # 固定沿用第二步實際擬合完的節點數與後端算梯度，不重跑自動加節點迴圈或最佳化器
    k_used <- if (!is.null(f2$records$nodes_auto)) f2$records$nodes_auto$K else f2$spec$K
    # 第二步的節點設定全部照搬（points、K、M、nodes、node_scale、seed），只換代入的 ψc
    sp_f2 <- f2$spec
    node_args <- list(points = if (isTRUE(sp_f2$points_given)) sp_f2$points, K = k_used, M = sp_f2$M, nodes = sp_f2$nodes, node_scale = sp_f2$node_scale,
      seed = sp_f2$seed)
    node_args <- node_args[intersect(names(Filter(Negate(is.null), node_args)), names(formals(lumos_setup)))]
    engine_of <- function(g) {
      suppressWarnings(do.call(lumos_fit, c(list(setup(g, node_args), maxit = 0L), fit_args[setdiff(names(fit_args), "maxit")])))$engine
    }
    # 只編譯一次：第二步的模式加上 ψc ~ flat(dim = )。梯度的元素照第二步外層參數的順序取出
    grad2 <- tryCatch({
      m2c <- mods$m2
      m2c$expr <- as.call(c(as.list(m2c$expr), lapply(psi_c, function(v) {
        d <- dim(vals[[v]]) %||% length(vals[[v]])
        call("~", as.name(v), if (identical(as.integer(d), 1L)) quote(flat()) else bquote(flat(dim = .(as.integer(d)))))
      })))
      gc2 <- build(m2c, data, c(start_of(mods$m2), vals))
      th_c <- setdiff(names(gc2$par), gc2$psi)
      n_c <- vapply(gc2$par[th_c], \(t) t$numel(), numeric(1))
      if (!all(th2 %in% th_c) || !all(psi_c %in% th_c) || any(n_c[psi_c] != lengths(vals[psi_c])) ||
        any(n_c[th2] != vapply(f2$par[th2], \(t) t$numel(), numeric(1)))) stop("layout")
      ends <- cumsum(n_c)
      keep <- unlist(lapply(th2, \(nm) ends[[nm]] - n_c[[nm]] + seq_len(n_c[[nm]])), use.names = FALSE)
      ec <- engine_of(gc2)
      shape_c <- lapply(gc2$par[psi_c], \(t) t$shape)
      function(v) {
        par <- c(f2$par, lapply(stats::setNames(psi_c, psi_c), \(nm) torch_tensor(as.numeric(v[[nm]]), dtype = dt64())$reshape(shape_c[[nm]])))
        ec$eval(par[names(gc2$par)])$g[keep]
      }
    }, error = function(e) NULL)
    single <- !is.null(grad2)
    # 編譯不出來（ψc 不能當成沒有限制的參數）時退回逐次重建
    if (!single) grad2 <- function(v) engine_of(build(mods$m2, c(data, v), start_of(mods$m2)))$eval(f2$par)$g
    g0 <- grad2(vals)
    # 沿著 V1 的主軸差分，V1 = L Lᵀ，每次移 h 個標準誤。一個元素一個元素移時，步長要配合它的單位（收入的係數是 3e-5），
    # 而且截距和年份的係數相關到 0.999999：V1 裡抵消的部分會把 C 的捨入誤差放大一百萬倍
    root <- cut_root(v1)
    CL <- vapply(seq_len(ncol(root$L)), \(i) {
      xi <- x1 + h * root$L[, i]
      at <- 0L
      v <- lapply(stats::setNames(psi_c, psi_c), \(nm) {
        sh <- nat$shape[[nm]]
        n_el <- length(vals[[nm]])
        b <- xi[at + seq_len(n_el)]
        at <<- at + n_el
        to_arr(b, sh)
      })
      (grad2(v) - g0) / h
    }, numeric(k2))
    CL <- matrix(CL, k2)
    V2 <- f2$vcov[seq_len(k2), seq_len(k2), drop = FALSE]
    dV2 <- tcrossprod(V2 %*% CL)
    out$vcov[seq_len(k2), seq_len(k2)] <- V2 + dV2
    if (nrow(out$vcov) > k2) {
      # 第二步含 ψ 層時同步傳遞外層不確定性增量到 (θ, ψ) 與 (ψ, ψ) 區塊，維持聯合共變數正定
      V21 <- f2$vcov[(k2 + 1L):nrow(f2$vcov), seq_len(k2), drop = FALSE]
      # V2 can be singular (fixed elements have zero rows): a pseudo-inverse over the free part
      J2 <- V21 %*% cut_pinv(V2)
      out$vcov[(k2 + 1L):nrow(out$vcov), seq_len(k2)] <- V21 + J2 %*% dV2
      out$vcov[seq_len(k2), (k2 + 1L):nrow(out$vcov)] <- t(out$vcov[(k2 + 1L):nrow(out$vcov), seq_len(k2)])
      out$vcov[(k2 + 1L):nrow(out$vcov), (k2 + 1L):nrow(out$vcov)] <- out$vcov[(k2 + 1L):nrow(out$vcov), (k2 + 1L):nrow(out$vcov)] + J2 %*% dV2 %*% t(J2)
    }
    out$cross_hessian <- CL %*% root$inverse
    out$cross_single_compile <- single
    out$se_kind <- "corrected"
    if (se == "sandwich") {
      c1 <- jaba_casewise(s1$fit)
      c2 <- jaba_casewise(f2)
      if (nrow(c1$scores) != nrow(c2$scores)) {
        stop(sprintf(paste0("cut_fit: se = \"sandwich\" needs the same units in both stages; stage 1 has %d and stage 2 has %d. This happens ",
          "when only one stage joins two latent variables of a person, for example by a regression of one on the other. ",
          "Use se = \"corrected\" (the SE of the cut posterior)"), nrow(c1$scores), nrow(c2$scores)), call. = FALSE)
      }
      both <- cut_scores(c1, c2, mods$from$renamed)
      if1 <- both$s1 %*% s1$fit$vcov %*% t(nat$jacobian[pick_idx, , drop = FALSE])
      if2 <- (both$s2 - if1 %*% t(root$inverse) %*% t(CL)) %*% V2
      out$outside <- both$outside
      out$vcov_cut_posterior <- out$vcov
      out$vcov <- crossprod(if2)
      dimnames(out$vcov) <- dimnames(f2$vcov)
      out$influence <- if2
      out$se_kind <- "sandwich"
    }
  }
  # 第二步的訊息矩陣不正定：沒有標準誤
  if (is.null(out$vcov)) out$se_kind <- "none"
  out$se <- if (is.null(out$vcov)) stats::setNames(rep(NA_real_, k2), rep(th2, vapply(f2$par[th2], \(t) as.integer(t$numel()), 1L))) else sqrt(diag(out$vcov))
  structure(out, class = "cut_fit")
}

# 估計成 0 的 SD（學校的變異是 0）：log 尺度上的目標是平的，曲率接近 0，可以是負的。它沒有標準誤，也不能讓其他參數沒有
# 標準誤。log、logit 尺度的標準誤大於 20 的算（估計值不到標準誤的 1/20）。回傳在外層參數的自由向量裡的位置
cut_flat_scales <- function(fit) {
  psi <- fit$spec$psi %||% character()
  th <- setdiff(names(fit$par), psi)
  n <- vapply(fit$par[th], \(t) as.integer(t$numel()), 1L)
  meta <- fit$spec$module$fixed_meta
  if (!all(th %in% names(meta))) return(integer())
  on_log <- unlist(lapply(th, \(v) {
    kind <- as.character(meta[[v]]$kind)[1L]
    size <- if (kind == "ordered") lengths(meta[[v]]$tr_info$blocks)
    # 有序的切點：每一塊的第一個照原樣，其餘是相差的 log
    if (length(size) && sum(size) == n[[v]]) sequence(size) > 1L else rep(kind %in% c("log", "logit"), n[[v]])
  }))
  free <- !(fit$records$fixed_mask %||% rep(FALSE, sum(n)))
  info <- rep(Inf, sum(n))
  if (!is.null(fit$vcov)) {
    info <- 1 / diag(fit$vcov)[seq_len(sum(n))]
  } else if (is.matrix(fit$hessian) && nrow(fit$hessian) == sum(free)) {
    info[free] <- diag(fit$hessian)
  }
  which(on_log & free & is.finite(info) & info < 1 / 400)
}
# 陣列各元素的編號："1"、"3, 2"
elem_index <- function(x) {
  if (length(dim(x)) < 2L) return(as.character(seq_along(x)))
  apply(arrayInd(seq_along(x), dim(x)), 1L, paste, collapse = ", ")
}
# lumos_fit(fixed = )：元素 at 停在估計值
cut_hold <- function(fit, at, fixed = NULL) {
  th <- setdiff(names(fit$par), fit$spec$psi)
  x <- lapply(fit$par[th], as.numeric)
  of <- rep(th, lengths(x))
  for (v in unique(of[at])) {
    i <- match(at, which(of == v))
    i <- i[!is.na(i)]
    fixed[[v]] <- replace(as.numeric(fixed[[v]] %||% rep(NA_real_, length(x[[v]]))), i, x[[v]][i])
  }
  fixed
}
# 外層元素照自由向量的順序的名稱 nm，與有序切點的前一個切點 before（其他的是 NA）
cut_free_names <- function(fit) {
  th <- setdiff(names(fit$par), fit$spec$psi)
  n <- vapply(fit$par[th], \(t) as.integer(t$numel()), 1L)
  nm <- casewise_labels(fit$spec$module, th, n)
  # 有序的切點：自由向量一塊接一塊（k[1, 1]、k[1, 2]……），元素的名稱是一欄接一欄
  before <- rep(NA_character_, length(nm))
  for (v in th) {
    b <- if (identical(as.character(fit$spec$module$fixed_meta[[v]]$kind)[1L], "ordered")) fit$spec$module$fixed_meta[[v]]$tr_info$blocks
    if (sum(lengths(b)) != n[[v]]) next
    i <- which(rep(th, n) == v)
    nm[i] <- nm[i][unlist(b)]
    before[i] <- unlist(lapply(split(nm[i], rep(seq_along(b), lengths(b))), \(x) c(NA, x[-length(x)])))
  }
  list(nm = nm, before = before)
}
# 其他參數的共變異數以元素 at 為條件（當成已知），at 的列與欄是 0
cut_flat_se <- function(fit, at) {
  V <- fit$vcov
  on <- at[diag(V)[at] > 0]
  if (length(on)) {
    keep <- setdiff(seq_len(nrow(V)), on)
    B <- pd_inverse(V[on, on, drop = FALSE])
    if (is.null(B)) return(fit)
    V2 <- 0 * V
    V2[keep, keep] <- V[keep, keep] - V[keep, on, drop = FALSE] %*% B %*% V[on, keep, drop = FALSE]
    fit$vcov <- V2
    fit$se <- stats::setNames(sqrt(pmax(diag(V2), 0)), names(fit$se))
  }
  lab <- cut_free_names(fit)
  nm <- lab$nm
  before <- lab$before
  fit$records$flat_scales <- nm[at]
  some <- \(x) paste(utils::head(x, 6L), collapse = ", ")
  for (o in at[!is.na(before[at])]) {
    warning(sprintf(paste0("jaba_cut: the estimates of `%s` and `%s` are equal, as they are when nobody chose the category between them. ",
      "The standard errors take the distance of 0 as known"), before[o], nm[o]), call. = FALSE)
  }
  at <- at[is.na(before[at])]
  it <- if (length(at) == 1L) "it" else "them"
  if (length(at)) {
    warning(sprintf(paste0("jaba_cut: the likelihood is flat at the estimate of %s, as it is for an SD that is estimated at 0. There is no standard error ",
      "for %s (shown as 0), and the other standard errors take %s as known"), some(sprintf("`%s`", nm[at])), it, it), call. = FALSE)
  }
  fit
}

# 敘述 v ~ ... |> fix(x) 的 x；沒有 fix() 或算不出來時是 NULL
jaba_fixed_values <- function(model, v, data) {
  for (s in as.list(model$expr)[-1L]) {
    if (!is.call(s) || !identical(s[[1L]], as.name("~")) || !identical(s[[2L]], as.name(v))) next
    for (w in cut_peel(s[[3L]])$wraps) {
      if (!identical(w[[1L]], as.name("fix"))) next
      # fix(values)、fix(values = , as_data = )：不是 as_data 的那一個引數
      a <- as.list(w)[-(1:2)]
      a <- a[!(names(a) %||% rep("", length(a))) %in% "as_data"]
      if (length(a)) return(tryCatch(eval(a[[1L]], data, model$env), error = \(e) NULL))
    }
  }
  NULL
}

# 兩步的分數，一列一個獨立的觀測：先是單位，再來是不屬於任何單位的資料列（z ~ normal(g, 1)）。同一列資料可以進兩步
# （照名稱 z[3] 對齊），只進一步時另一步的分數是 0。MAP：扣掉全部的列的平均（每一列分到一份先驗的梯度）
# renamed：cut(from = y[cond]) 的第一步裡換過名稱的列
cut_scores <- function(c1, c2, renamed = NULL) {
  for (v in names(renamed)) {
    at <- match(rownames(c1$scores_outside), sprintf("%s[%d]", v, seq_along(renamed[[v]])))
    rownames(c1$scores_outside)[!is.na(at)] <- renamed[[v]][at[!is.na(at)]]
  }
  key <- union(rownames(c1$scores_outside), rownames(c2$scores_outside))
  one <- function(x) {
    out <- matrix(0, length(key), ncol(x$scores), dimnames = list(key, NULL))
    if (!is.null(x$scores_outside)) out[rownames(x$scores_outside), ] <- x$scores_outside
    out <- rbind(x$scores, out)
    if (x$bayes) sweep(out, 2, colMeans(out)) else out
  }
  list(s1 = one(c1), s2 = one(c2), outside = unique(sub("\\[[0-9]+\\]$", "", key)))
}

# 兩步共用的單位層潛在變項：同一批人的資料進了兩步
cut_shared_units <- function(mods) {
  lat <- function(m) {
    st <- jaba_statements(m)
    v <- unlist(lapply(st, \(s) if (is.name(s[[2L]]) && jaba_unpipe(s[[3L]])$how %in% c("quadrature", "grid", "laplace", "enumerate", "vi", "variational")) as.character(s[[2L]])))
    as.character(v)
  }
  intersect(lat(mods$m1), lat(mods$m2))
}
# 三明治需要兩步都有每個單位的分數，而且單位相同。做不到時在擬合前就停下
cut_sandwich_ok <- function(mods, shared) {
  other <- 'use se = "corrected" (the SE of the cut posterior)'
  if (!length(shared)) {
    stop("cut_fit: se = \"sandwich\" needs a latent variable of the units (`|> quadrature()`) in both stages, so that their scores can be ",
      "matched unit by unit; this model has none. ", other, call. = FALSE)
  }
  for (m in list(mods$m1, mods$m2)) for (s in jaba_statements(m)) {
    h <- jaba_unpipe(s[[3L]])$how
    if (!is.na(h) && !h %in% c("quadrature", "grid")) {
      stop(sprintf("cut_fit: se = \"sandwich\" needs independent units, and `%s` is integrated by %s(); mark it with `|> quadrature()` if it belongs to the units, or %s",
        deparse1(s[[2L]]), h, other), call. = FALSE)
    }
  }
}

# 第二步加的參數，與結構參數的單位（和 jaba.rtmb 的 cut_note_added() 相同）。mapped：測量式讀換算過的潛在變數
cut_note_added <- function(added, mapped = character(), say = \(...) cat(paste0(...), "\n", sep = "")) {
  if (length(added) == 0) return(invisible())
  say("added by jaba for the origin and the scale set in stage 1: ", paste(added, collapse = ", "))
  if (length(mapped) > 0) {
    say(paste(mapped, collapse = ", "), ": converted inside the measurement part only; structural parameters are in the units of your model")
  }
  own <- setdiff(sub("^cut_scale_", "", grep("^cut_scale_", added, value = TRUE)), mapped)
  if (length(own) > 0) {
    say("structural parameters on ", paste(own, collapse = ", "), " are in the units stage 1 set; to keep the units of a marker indicator, fix its ",
      "loading before cut(), e.g. `|> fix(c(1, NA, NA)) |> cut()`, and give the latent variable a free SD")
  }
  moved <- setdiff(sub("^cut_loc_", "", grep("^cut_loc_", added, value = TRUE)), mapped)
  if (length(moved) > 0) {
    say(paste(moved, collapse = ", "), ": the origin is the one stage 1 set (mean 0 there), not the one of your model; intercepts that are ",
      "not cut are relative to it")
  }
  invisible()
}

#' @export
print.cut_fit <- function(x, digits = 4L, ...) {
  cat(sprintf("cut_fit: two stages, cut parameters %s\n", paste(sprintf("`%s`", x$cut), collapse = ", ")))
  cat(sprintf("  stage 1: obj = %.4f, conv = %d; stage 2: obj = %.4f, conv = %d\n", x$stage1$value, as.integer(x$stage1$convergence),
    x$stage2$value, as.integer(x$stage2$convergence)))
  for (k in 1:2) for (l in x[[paste0("stage", k)]]$records$methods) {
    cat(strwrap(sprintf("stage %d, %s", k, l), width = max(getOption("width"), 60L), indent = 2L, exdent = 4L), sep = "\n")
  }
  say <- function(...) cat(strwrap(paste0(...), width = max(getOption("width"), 60L), exdent = 2L), sep = "\n")
  cut_note_added(x$added, x$mapped, say)
  for (note in x$notes) say("note: ", note)
  tab <- summary(x)
  print(utils::head(tab, 20L), digits = digits, row.names = FALSE)
  if (nrow(tab) > 20L) cat(sprintf("... (%d more parameters; use summary())\n", nrow(tab) - 20L))
  sh <- paste(sprintf("`%s`", x$shared_units), collapse = ", ")
  switch(x$se_kind,
    corrected = {
      say("SE: of the cut posterior (stage-2 variance plus the uncertainty of the cut parameters)")
      if (length(x$shared_units)) {
        say("note: both stages use the same units (", sh, "). This SE leaves out the covariance of the two stages, so it is not the ",
          "sampling SD of the estimates (often larger); se = \"sandwich\" estimates that")
      }
    },
    sandwich = say("SE: stacked sandwich over the units (", sh, ")", if (length(x$outside)) paste0(" and the observations of ",
      paste(sprintf("`%s`", x$outside), collapse = ", "), ", which belong to no unit"), ", the sampling SD of the two-stage estimates, also when a module is misspecified"),
    none = say("SE: none, the information matrix of stage 2 is not positive definite"),
    say("SE: naive, the cut parameters are taken as known"))
  if (x$se_kind %in% c("corrected", "sandwich") && identical(x$stage2$spec$psi_method, "cvi")) {
    say("note: the SEs of ", paste(sprintf("`%s`", x$stage2$spec$psi), collapse = ", "), " are posterior SDs that take the cut parameters as known")
  }
  invisible(x)
}
#' @export
summary.cut_fit <- function(object, ...) {
  nat <- lumos::lumos_natural(object$stage2)
  tab <- as.data.frame(summary(object$stage2))
  se <- if (!is.null(object$vcov) && !is.null(nat$jacobian)) sqrt(pmax(diag(nat$jacobian %*% object$vcov %*% t(nat$jacobian)), 0)) else rep(NA_real_, length(nat$est))
  # psi_method = "cvi"：共用的隨機效果不在 nat 裡，它們的列照 lumos 的後驗平均數與標準差（切斷的參數當成已知）
  k <- seq_along(nat$est)
  tab$estimate[k] <- nat$est
  tab$se[k] <- se
  tab[c("par", "estimate", "se")]
}

# V = L Lᵀ，L 每個主軸一欄，inverse %*% L = I。先縮放成對角線是 1（參數的單位可以差很多）；變異是 0 的列（固定的元素）是 0
cut_root <- function(V) {
  on <- which(diag(V) > 0)
  s <- sqrt(diag(V)[on])
  e <- if (length(on)) eigen(0.5 * (V + t(V))[on, on, drop = FALSE] / outer(s, s), symmetric = TRUE) else list(values = numeric(), vectors = matrix(0, 0, 0))
  keep <- e$values > 1e-13
  size <- rep(sqrt(e$values[keep]), each = length(on))
  L <- matrix(0, nrow(V), sum(keep))
  inverse <- t(L)
  L[on, ] <- s * e$vectors[, keep, drop = FALSE] * size
  inverse[, on] <- t(e$vectors[, keep, drop = FALSE] / size / s)
  list(L = L, inverse = inverse)
}

# generalized inverse of a covariance matrix: rows with variance 0 (fixed elements) stay 0. The matrix is scaled to a unit diagonal first,
# so the variance of a slope on an income, which is very small, is not taken for 0. Eigenvalues below 1e-12 are treated as 0
cut_pinv <- function(V) {
  out <- matrix(0, nrow(V), ncol(V))
  on <- diag(V) > 0
  if (!any(on)) return(out)
  s <- 1 / sqrt(diag(V)[on])
  e <- eigen(0.5 * (V + t(V))[on, on, drop = FALSE] * outer(s, s), symmetric = TRUE)
  keep <- e$values > 1e-12
  B <- s * e$vectors[, keep, drop = FALSE]
  out[on, on] <- B %*% (t(B) / e$values[keep])
  out
}
