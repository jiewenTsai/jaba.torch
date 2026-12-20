# 模式的分層計畫（2026-12-20 由舊 R/frontend.R、R/priors.R、R/torch_shared.R 與 jaba_torch_program() 的活程式碼整理而成）：
#   jaba_model() 的式子 → IR（jaba.ir）→ 自動分層（外層／ψ 層／單位層／列舉）→ 起始值 → 外層參數規格（gen_program()）。
# 產生器 advb_from_jaba() 從這裡拿到 IR 與外層參數，再自己編譯單位的列。

# 有先驗、影響資料、但不是（全部）觀測到的變數。順序照計算順序（拓撲順序）裡第一次出現
unknown_vars <- function(ir, data_names) {
  # 參數順序照宣告在程式裡的位置（同 Stan、PyMC）；jaba 補上的先驗接在程式最後，所以排在最後
  rows <- which(ir$row_stoch & !ir$row_obs)
  rows <- rows[order(ir$row_decl[rows], rows)]
  target_of <- vapply(ir$decls, `[[`, character(1), "target")
  vars <- unique(target_of[ir$row_decl[rows]])
  # downstream：經過其他未知量也算（例如 tau → u → y），超參數才不會漏掉
  affects <- vapply(vars, \(v) length(ir_data_dependents(ir, v)) > 0, logical(1))
  vars <- vars[affects]
  # 部分觀測的變數：只有缺失元素被其他資料依賴時（缺失的共變量、中介變項）才是潛在的。
  # 沒有下游的缺失結果（y[i] 是 NA，沒有別的節點用到它）直接略過，它的密度積分為 1
  partly <- intersect(vars, data_names)
  leaf_only <- vapply(partly, \(v) {
    miss <- ir_latent_rows(ir, v)
    if (length(miss) == 0) return(FALSE)
    below <- ir_dependents(ir, miss, through_stoch = TRUE, self = FALSE)
    # 設限（dinterval）的節點不算：缺失值由 censor_lines() 換成區間機率
    if (length(below) > 0) below <- below[!ir$row_stoch[below] | ir_row_dist(ir, below) != "dinterval"]
    !any(ir$row_obs[below])
  }, logical(1))
  setdiff(vars, partly[leaf_only])
}

# 變數 v 沒有觀測的隨機列用到的分配
latent_dists <- function(ir, v) unique(ir_row_dist(ir, ir_latent_rows(ir, v)))

discrete_latent_dists <- c("dcat", "dbern")

# 自動分層。回傳 fixed、random、sr、marginalize、log_par、pd_par、sr_adaptive 與說明用的 auto
# assigned：使用者自己指定了積分方式的變數（latent = list(...) 或管線），不對它們發「改用 Laplace」的提醒
auto_layers <- function(ir, data_names, latent, bayes, sr_points = 10, assigned = character()) {
  unknown <- unknown_vars(ir, data_names)
  bad <- setdiff(latent, names(ir$vars))
  if (length(bad) > 0) {
    stop(sprintf("jaba: `latent` names %s, which is not a variable of the BUGS code", paste(bad, collapse = ", ")),
      call. = FALSE)
  }
  why <- setNames(rep("you named it in `latent`", length(latent)), latent)
  for (v in setdiff(unknown, latent)) {
    rows <- ir_latent_rows(ir, v)
    dists <- unique(ir_row_dist(ir, rows))
    par_rows <- ir_stoch_parents(ir, rows)
    par_rows <- par_rows[!ir$row_obs[par_rows]]
    par_vars <- unique(vapply(ir$decls[ir$row_decl[par_rows]], `[[`, character(1), "target"))
    # 自己的其他元素（例如 AR(1) 的 v[t - 1]）另外說明
    other_vars <- setdiff(par_vars, v)
    # 部分給成資料的變數：缺的元素直接連到資料（缺失的共變量、幾個人已知的 θ）才積掉。缺的元素的
    # 隨機子節點是其他未知量時（mu_b → b）是超參數，照整個沒給時的規則分層：以前一律積掉，外層的 mu_b
    # 被放到固定格點上求積，模式變了（E78）
    miss_kids <- if (v %in% data_names) ir_dependents(ir, rows, self = FALSE, stoch_only = TRUE) else integer()
    if (length(miss_kids) > 0 && all(ir$row_obs[miss_kids])) {
      why[[v]] <- "its missing values are integrated out"
    } else if (length(other_vars) > 0) {
      why[[v]] <- sprintf("its distribution depends on unknown %s", paste(other_vars, collapse = ", "))
    } else if (length(par_vars) > 0) {
      why[[v]] <- "each element depends on another element of it (a chain)"
    } else if (all(dists %in% discrete_latent_dists)) {
      why[[v]] <- "it is discrete"
    }
  }
  latent <- names(why)
  fixed <- setdiff(unknown, latent)
  dist_of <- function(v) latent_dists(ir, v)
  marginalize <- latent[vapply(latent, \(v) all(dist_of(v) %in% discrete_latent_dists), logical(1))]
  cont <- setdiff(latent, marginalize)
  random <- character()
  sr <- character()
  sr_adaptive <- NULL
  if (length(cont) > 0) {
    idx <- lapply(setNames(cont, cont), \(v) ir_est_elems(ir, v))
    # 同一組變數（依順序，elem_unit 的元素順序跟著變數順序）只算一次 unit_labels：下面的迴圈會反覆問同一組
    # （TE115：型 c 一次擬合 3.2 s，佔 MAP 的 8.6%）
    ul_memo <- new.env(parent = emptyenv())
    ul_of <- function(vars) {
      key <- paste(vars, collapse = "\r")
      if (is.null(ul_memo[[key]])) ul_memo[[key]] <- unit_labels(ir, vars, marginalize, idx[vars])
      ul_memo[[key]]
    }
    unit_dim <- function(vars) {
      ul <- ul_of(vars)
      max(tabulate(ul$elem_unit))
    }
    # 分層規則（RTMB 心計引擎的規則）：每單位資訊少的（每人的 theta）用求積，資訊多的（題目、學校、評分者）
    # 和讓單位連成一大團的交叉、巢狀效果用 Laplace。依「每個元素影響的資料筆數」由少到多，逐一加入求積，
    # 只要加入後獨立單位還是 1–2 維（逐單位求積可行）；其餘交給 Laplace
    info <- vapply(cont, \(v) {
      n_el <- length(idx[[v]])
      n_dat <- length(ir_data_dependents(ir, v))
      n_dat / max(n_el, 1)
    }, numeric(1))
    for (v in cont[order(info)]) {
      if (unit_dim(c(sr, v)) <= 2) sr <- c(sr, v) else random <- c(random, v)
    }
    # Laplace 疊在求積上只適合上一層的效果：學校效果 u[j] 把同一校好幾個學生的 theta[i] 連進同一個單位。
    # random 的變數 v 若連到求積變數 s，卻沒有讓 s 的多個元素落在同一單位，v 和 s 是同一層、同一單位裡的
    # 潛在變數，被拆成兩種方法，求積的重新置中會失敗（Blimp 6.12：梯度 1e11、-logLik 錯）。
    # 這時把 s 也交給 Laplace，重複到沒有變動
    per_unit <- function(vars, s) {
      ul <- ul_of(vars)
      max(tabulate(ul$elem_unit[seq_along(idx[[s]])]))
    }
    n_unit_of <- function(vars) ul_of(vars)$n_unit
    repeat {
      moved <- character()
      for (v in random) {
        for (s in setdiff(sr, moved)) {
          connected <- n_unit_of(c(s, v)) < n_unit_of(s) + n_unit_of(v)
          if (connected && per_unit(c(s, v), s) <= per_unit(s, s)) moved <- c(moved, s)
        }
      }
      if (length(moved) == 0) break
      sr <- setdiff(sr, moved)
      random <- c(random, moved)
    }
    if (length(sr) > 0) sr_adaptive <- sr_points
    # 每單位超過 2 維的變數（例如每人 4 個時間點的 AR(1) 效果）只能用 Laplace：提醒它可能不準
    # 只看小的多維單位（2 < 維度 ≤ 10，例如 AR(1)）；交叉設計連成一大團的變數本來就該用 Laplace
    wide <- setdiff(random, assigned)
    wide <- wide[vapply(wide, \(v) {
      d <- unit_dim(v)
      d > 2 && d <= 10
    }, logical(1))]
    if (length(wide) > 0) {
      message(sprintf(paste0("jaba: %s has %d or more correlated elements per unit, so it is integrated by Laplace, ",
        "which can be inaccurate when each unit has little data (binary responses). Check the fit against ",
        "adaptive quadrature (|> quadrature() in jaba_model(), or latent = list(quadrature = ...)), or reparameterize."),
        paste(wide, collapse = ", "), 3))
    }
  }
  fixed_dist <- lapply(setNames(fixed, fixed), \(v) {
    ks <- unique(ir$row_decl[jaba.ir::ir_var_rows(ir, v)])
    ks <- ks[vapply(ks, \(k) identical(ir$decls[[k]]$type, "stoch"), logical(1))]
    vapply(ks, \(k) if (trunc_zero_inf(ir$decls[[k]])) "trunc0" else ir$decls[[k]]$dist, character(1))
  })
  pd_par <- fixed[vapply(fixed_dist, \(d) length(d) > 0 && all(d %in% c("dwish", "dinvwish")), logical(1))]
  # 正值支撐的外層參數走 log 變換（x = exp(eta)，Jacobian log x）。包括單邊截斷 T(dist, 0, Inf)：half_normal()、
  # half_t()、half_cauchy() 都是這種。以前它們走 identity 加 lower = 1e-8，剖面格點跨過 0、中央差分踏出邊界、
  # Wald 區間下界變負（2026-12-20 審查 P0-3）
  log_par <- fixed[vapply(fixed, \(v) {
    d <- fixed_dist[[v]]
    length(d) > 0 && all(d %in% setdiff(positive_dists, "dhalfflat") | d %in% "trunc0")
  }, logical(1))]
  list(fixed = fixed, random = random, sr = sr, marginalize = marginalize, log_par = log_par, pd_par = pd_par,
    sr_adaptive = sr_adaptive, why = why)
}

# 敘述是單邊截斷在 [0, Inf) 的分配嗎（T(dnorm(0, s), 0, Inf)、T(dt(...), 0, )、T(dcauchy(...), 0, Inf)）
trunc_zero_inf <- function(d) {
  if (!isTRUE(d$truncated)) return(FALSE)
  rl <- as.list(d$rhs)
  lo <- rl[["lower_"]]
  hi <- rl[["upper_"]]
  empty <- function(z) is.null(z) || (is.symbol(z) && !nzchar(as.character(z)))
  lo_ok <- is.numeric(lo) && length(lo) == 1L && isTRUE(lo == 0)
  hi_ok <- empty(hi) || (is.numeric(hi) && length(hi) == 1L && isTRUE(is.infinite(hi) && hi > 0)) ||
    identical(hi, quote(Inf))
  lo_ok && hi_ok
}

# quadrature() 沒給點數時每維的點數：1–2 維的單位 10 點（同自動分層）。3 維以上取 10、7、4 中每單位
# 點數 q^d 不超過 5,000 的最大者（d = 3：10，1,000 點；d = 4：7，2,401；d = 5、6：4，1,024、4,096），
# 都高於 Laplace 的速率類（Bilodeau, Stringer & Tang 2026：floor((q + 2) / 3)，q = 4 是第 2 類）；
# 7 維以上仍是 4（每單位 16,384 點起），記憶體由 adaptive_ml() 的檢查把關
default_quad_points <- function(d) {
  if (!is.finite(d) || d <= 2) return(10)
  # 3 維每維 7 點（343 點）：探測 D 格 d = 3 擬合後 nll 和 mirt（21 點）差 9.989e-03，q 對 2q 差 −0.0099，
  # 時間從 10 點的 162 秒降到 42 秒（2026-12-13，第四輪 eng/notes.md）。6 點差 −0.0123，超過 0.01
  if (d == 3) return(7)
  ok <- c(10, 7, 4)[c(10, 7, 4)^d <= 5000]
  if (length(ok) > 0) ok[1] else 4
}

# 在乘積裡當一個因子的變數（例如 a[j] * (theta[p] - b[j])）：起始值 0 會讓整項和梯度都是 0（2PL 卡在 a = 0）。
# 只算另一個因子也含未知量的乘積：乘上資料的係數（beta * dose）照樣從 0 開始，從 1 開始會讓大尺度的共變量溢位
product_factors <- function(code, given = character()) {
  out <- character()
  factor_name <- function(a) {
    if (is.call(a) && identical(a[[1]], as.name("("))) a <- a[[2]]
    if (is.name(a)) return(as.character(a))
    if (is.call(a) && identical(a[[1]], as.name("[")) && is.name(a[[2]])) return(as.character(a[[2]]))
    NA_character_
  }
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("*")) && length(e) == 3) {
      unknown_in <- function(x) length(setdiff(all.vars(x), c(given, loop_idx))) > 0
      if (unknown_in(e[[3]])) out <<- c(out, factor_name(e[[2]]))
      if (unknown_in(e[[2]])) out <<- c(out, factor_name(e[[3]]))
      out <<- stats::na.omit(out)
    }
    for (a in call_args(e)) walk(a)
  }
  loop_idx <- loop_index_names(code)
  walk(code)
  unique(out)
}

# for 迴圈的索引變數（i、j、k）
loop_index_names <- function(code) {
  out <- character()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("for"))) out <<- c(out, as.character(e[[2]]))
    for (a in call_args(e)) walk(a)
  }
  walk(code)
  unique(out)
}

# fixed 變數缺起始值的元素：依先驗挑一個在支撐內的值；乘積因子（mult）中心在 0 的改從 1 開始。
# 標準差與精準度（roles，見 prior_roles()）從資料的尺度 U 開始（scale）：先驗的中點或 1 常離資料很遠
# （dunif(0, 100) 的 50、資料 SD 是 100 時的 1），起點的目標函數就溢位或卡住
# 回傳補好值的 IR（ir$values）
fill_inits <- function(ir, fixed, mult = character(), roles = character(), scale = list()) {
  for (v in fixed) {
    role <- if (v %in% names(roles)) roles[[v]] else "coef"
    u <- if (is.null(scale[[v]])) 1 else scale[[v]]
    was_na <- is.na(ir$values[[v]])
    for (g in ir_latent_rows(ir, v)) {
      el <- ir_row_elems(ir, g)
      cur <- ir$values[[v]][el]
      if (!anyNA(cur)) next
      dist <- ir_row_dist(ir, g)
      n <- length(cur)
      if (dist %in% c("dwish", "dinvwish")) cur <- matrix(cur, round(sqrt(n)))
      param <- function(name) ir_row_param(ir, g, name)
      lo <- param("min")
      hi <- param("max")
      val <- switch(dist,
        dunif = {
          if (!is.finite(lo) || !is.finite(hi)) {
            0.5
          } else if (lo >= 0 && hi > 10 * u) {
            # 正的、範圍很寬（例如 SD 的 dunif(0, 100)）：從資料尺度開始
            min(max(u, lo + 0.01 * (hi - lo)), hi)
          } else {
            (lo + hi) / 2
          }
        },
        dbeta = 0.5,
        ddirch = rep(1 / n, n),
        dwish = ,
        dinvwish = diag(nrow(as.matrix(cur))),
        dnorm = ,
        dt = ,
        dlogis = {
          mu <- param(if (dist == "dnorm") "mean" else if (dist == "dt") "mu" else "location")
          if (!is.finite(mu)) mu <- 0
          if (mu == 0 && v %in% mult) 1 else mu
        },
        if (dist %in% positive_dists) 1 else 0)
      # 標準差、精準度、變異數：在支撐內時改從資料尺度開始
      start_scale <- switch(role, sd = u, prec = 1 / u^2, var = u^2, NA_real_)
      in_support <- is.finite(start_scale) && start_scale > 0 &&
        (dist != "dunif" || (is.finite(lo) && is.finite(hi) && start_scale > lo && start_scale < hi))
      if (in_support && length(val) == 1 && dist %in% c(positive_dists, "dunif", "dt", "dnorm", "dlogis")) {
        val <- start_scale
      }
      # 截斷先驗（如 half_normal -> T(dnorm, 0, Inf)）：確保預設起點嚴格落在截斷區間內
      dd_g <- ir$decls[[ir$row_decl[g]]]
      if (isTRUE(dd_g$truncated) && length(val) == 1L) {
        rhs_g <- as.list(dd_g$rhs)
        lo_t <- if (is.numeric(rhs_g[["lower_"]]) && length(rhs_g[["lower_"]]) == 1L && !is.na(rhs_g[["lower_"]])) as.numeric(rhs_g[["lower_"]]) else -Inf
        hi_t <- if (is.numeric(rhs_g[["upper_"]]) && length(rhs_g[["upper_"]]) == 1L && !is.na(rhs_g[["upper_"]])) as.numeric(rhs_g[["upper_"]]) else Inf
        if (val <= lo_t || val >= hi_t) {
          val <- if (is.finite(lo_t) && is.finite(hi_t)) {
            0.5 * (lo_t + hi_t)
          } else if (is.finite(lo_t)) {
            lo_t + if (is.finite(u) && u > 0) u else 1
          } else if (is.finite(hi_t)) {
            hi_t - if (is.finite(u) && u > 0) u else 1
          } else {
            val
          }
        }
      }
      if (is.matrix(cur) && !is.matrix(val)) val <- matrix(val, nrow(cur), ncol(cur))
      if (length(val) == 1 && n > 1 && !is.matrix(cur)) val <- rep(val, n)
      cur[is.na(cur)] <- if (is.matrix(val)) val[is.na(cur)] else rep_len(val, n)[is.na(cur)]
      ir$values[[v]][el] <- as.vector(cur)
    }
    # 切點（序位、部分給分）：全部從 0 開始時相鄰類別的機率是 0，改成每列由小到大排開
    if (role == "cut" && any(was_na)) {
      vals <- ir$values[[v]]
      k <- if (is.matrix(vals)) ncol(vals) else length(vals)
      spread <- if (k == 1) 0 else seq(-1, 1, length.out = k)
      start <- if (is.matrix(vals)) matrix(spread, nrow(vals), k, byrow = TRUE) else spread
      vals[was_na] <- start[was_na]
      ir$values[[v]] <- vals
    }
  }
  ir
}

# 將使用者針對 |> tie() 原宣告名稱提供的 inits[[v]] 驗證並轉寫為 inits[[free_var]]
normalize_tie_inits <- function(inits, tr, caller = "jaba_check") {
  ties <- tr$tie %||% list()
  mapped_free <- character(0)
  alias_of <- list()
  if (length(ties) == 0L || length(inits) == 0L) {
    return(list(inits = inits, mapped_free = mapped_free, alias_of = alias_of))
  }
  for (v in intersect(names(ties), names(inits))) {
    ti <- ties[[v]]
    iv <- inits[[v]]
    if (!is.numeric(iv)) {
      stop(sprintf("%s: `inits$%s` must be numeric", caller, v), call. = FALSE)
    }
    if (any(is.nan(iv) | is.infinite(iv))) {
      stop(sprintf("%s: `inits$%s` contains NaN or Inf", caller, v), call. = FALSE)
    }
    if (length(iv) != length(ti$map)) {
      stop(sprintf("%s: `inits$%s` has length %d, expected %d", caller, v, length(iv), length(ti$map)), call. = FALSE)
    }
    iv_num <- as.numeric(iv)
    if (!is.null(ti$fixed)) {
      fx <- as.numeric(ti$fixed)
      chk_fx <- !is.na(fx) & !is.na(iv_num)
      if (any(abs(iv_num[chk_fx] - fx[chk_fx]) > 1e-8)) {
        stop(sprintf("%s: `inits$%s` conflicts with fixed values in fix()/tie()", caller, v), call. = FALSE)
      }
    }
    if (is.null(inits[[ti$free_var]]) && ti$n_free > 0L) {
      fv_init <- numeric(ti$n_free)
      for (g in seq_len(ti$n_free)) {
        idx_g <- which(!is.na(ti$map) & ti$map == g)
        vg <- iv_num[idx_g]
        vg_fin <- vg[!is.na(vg)]
        if (length(vg_fin) > 1L && max(abs(vg_fin - vg_fin[1L])) > 1e-8) {
          stop(sprintf("%s: `inits$%s` assigns different starting values to tied elements", caller, v), call. = FALSE)
        }
        fv_init[g] <- if (length(vg_fin) > 0L) vg_fin[1L] else NA_real_
      }
      inits[[ti$free_var]] <- fv_init
      mapped_free <- c(mapped_free, ti$free_var)
      alias_of[[ti$free_var]] <- v
    }
    inits[[v]] <- NULL
  }
  list(inits = inits, mapped_free = mapped_free, alias_of = alias_of)
}

# ---- 預設先驗的角色與尺度（原 R/priors.R）----
# 未知數出現在分配的哪個位置：sd、精準度、變異數、機率、類別比例，或其他（係數）
prior_roles <- function(code, vars) {
  roles <- setNames(rep("coef", length(vars)), vars)
  positional <- list(dnorm = c("mean", "tau"), dlnorm = c("meanlog", "taulog"), dt = c("mu", "tau", "df"),
    dlogis = c("location", "tau"), dbern = "prob", dbin = c("prob", "size"), dcat = "prob",
    dordlogit = c("eta", "cut"),
    dordprobit = c("eta", "cut"), dpcm = c("eta", "cut", "disc"),
    dtppcm = c("eta", "cut", "disc"), dcatlogit = "z", dshash = c("mu", "sigma", "nu", "tau"),
    dald = c("mu", "sigma", "tau"))
  bare <- function(a) {
    if (is.name(a)) return(as.character(a))
    if (is.call(a) && identical(a[[1]], as.name("[")) && is.name(a[[2]])) return(as.character(a[[2]]))
    # 序位分配的 scale：cut[1:K] / s[g[i]]
    if (is.call(a) && identical(a[[1]], as.name("/"))) return(bare(a[[2]]))
    NA_character_
  }
  rank <- c(coef = 0, prob = 1, simplex = 1, cut = 1, var = 2, prec = 2, sd = 3)
  set_role <- function(v, r) {
    if (rank[[r]] > rank[[roles[[v]]]]) roles[[v]] <<- r
  }
  arg_role <- function(dist, nm) {
    if (nm %in% c("sd", "sdlog", "sigma", "scale")) return("sd")
    if (dist %in% c("dshash", "dald") && nm == "tau") return("coef")
    if (nm %in% c("tau", "taulog")) return("prec")
    if (nm == "var") return("var")
    if (dist == "dcat" && nm == "prob") return("simplex")
    if (dist %in% c("dordlogit", "dordprobit", "dpcm", "dtppcm") && nm == "cut") return("cut")
    if (nm == "prob") return("prob")
    "coef"
  }
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("~"))) {
      rhs <- e[[3]]
      if (is.call(rhs) && identical(rhs[[1]], as.name("T"))) rhs <- rhs[[2]]
      if (!is.call(rhs)) return(invisible())
      dist <- as.character(rhs[[1]])
      args <- as.list(rhs)[-1]
      nms <- names(args)
      if (is.null(nms)) nms <- rep("", length(args))
      pos <- positional[[dist]]
      n_pos <- 0
      for (k in seq_along(args)) {
        nm <- nms[k]
        if (nm == "") {
          n_pos <- n_pos + 1
          nm <- if (n_pos <= length(pos)) pos[n_pos] else ""
        }
        v <- bare(args[[k]])
        if (is.na(v) || !v %in% vars) next
        set_role(v, arg_role(dist, nm))
      }
      return(invisible())
    }
    for (a in call_args(e)) walk(a)
  }
  walk(code)
  roles
}

# 參數 v 影響到的資料是常態時，用資料的 SD 當尺度 U，否則 `link`（連結函數的尺度，例如 logit）
# 先驗用 link = 3：P(SD > 1) = 0.01 在 logit 尺度上太強（150 群的 logistic 模式實測，tau 的後驗中位數
# 1.73，ML 1.93，half-normal(0, 5) 1.99）。起始值仍用 1
prior_scale <- function(ir, v, data, link = 1) {
  if (is.null(ir$vars[[v]])) return(link)
  deps <- ir_data_dependents(ir, v)
  if (length(deps) == 0) return(link)
  dists <- unique(ir_row_dist(ir, deps))
  if (!all(dists %in% c("dnorm", "dt"))) return(link)
  dvars <- unique(vapply(ir$decls[unique(ir$row_decl[deps])], `[[`, character(1), "target"))
  vals <- unlist(lapply(data[intersect(dvars, names(data))], as.numeric))
  s <- stats::sd(vals, na.rm = TRUE)
  if (is.finite(s) && s > 0) signif(s, 3) else link
}

# ---- IR 的小工具（原 R/torch_shared.R）----
# 支撐為正的分配（預設下界、sr 格點的支撐檢查）
positive_dists <- c("dgamma", "dexp", "dlnorm", "dinvgamma", "dweib", "dchisq", "dpar", "dhalfflat", "dpc_sd", "dpc_prec")

# 呼叫的引數，去掉空的（例如 T(dnorm(0, 1), 0, ) 留空的上界）；空引數不能當成值傳遞
call_args <- function(e) {
  args <- as.list(e)[-1]
  if (length(args) == 0) return(args)
  args[as.character(args) != ""]
}

# 單位標記：潛在節點經由確定性節點與資料連起來的群組（union-find）。
# 從潛在節點沿邊往下傳；資料或外層參數這類隨機節點不往下傳（它們的值是常數）
unit_labels <- function(ir, latent, marginalize, idx) {
  n_g <- ir_n_rows(ir)
  # 每個潛在變數估計的元素（依參數向量的順序）所在的列；沒有隨機宣告的元素是 NA
  elem_gid <- integer(0)
  elem_name <- character(0)
  for (v in latent) {
    el <- idx[[v]]
    g <- ir$def[[v]][el] %||% rep(NA_integer_, length(el))
    g[!is.na(g) & !ir$row_stoch[g]] <- NA_integer_
    elem_gid <- c(elem_gid, g)
    elem_name <- c(elem_name, ir_elem_names(ir, v, el))
  }
  z_gid <- if (length(marginalize) > 0) ir_var_rows(ir, marginalize) else integer(0)
  seeds <- unique(c(elem_gid[!is.na(elem_gid)], z_gid))
  # 標記會傳到的列：潛在列往下，經過決定性列；資料或外層參數這類隨機列收到標記但不往下傳
  labeled <- logical(n_g)
  labeled[ir_dependents(ir, seeds)] <- TRUE
  passes <- labeled & (!ir$row_stoch | seq_len(n_g) %in% seeds)
  e <- ir$edges[passes[ir$edges$from], , drop = FALSE]
  # union-find：沿這些邊連起來的列是同一個單位
  parent <- seq_len(n_g)
  find <- function(x) {
    while (parent[x] != x) x <- parent[x]
    x
  }
  for (j in seq_len(nrow(e))) {
    ra <- find(e$from[j])
    rb <- find(e$to[j])
    if (ra != rb) parent[rb] <- ra
  }
  root <- rep(NA_real_, n_g)
  lab_rows <- which(labeled)
  root[lab_rows] <- vapply(lab_rows, \(g) as.numeric(find(g)), numeric(1))
  # 單位編號依潛在元素出現的順序（每人一個 theta 時，單位 i 就是第 i 人）
  unit_root <- unique(root[c(elem_gid, z_gid)])
  unit_gid <- match(root, unit_root)
  z_names <- if (length(marginalize) > 0) {
    unlist(lapply(z_gid, \(g) ir_row_name(ir, g)))
  } else {
    character(0)
  }
  seed_name <- c(elem_name, z_names)
  seed_gid <- c(elem_gid, z_gid)
  list(unit_gid = unit_gid, n_unit = length(unit_root), elem_unit = unit_gid[elem_gid], elem_name = elem_name,
    elem_gid = elem_gid, unit_nodes = seed_name, unit_of_node = unit_gid[seed_gid], node_gid = seed_gid)
}

# 把索引變數換成向量常數，二維以上的索引改成 cbind 矩陣索引
# 常數範圍的加總展開成逐項：sum(X[p, i, 1:4]) → X[p, i, 1] + ... + X[p, i, 4]，
# .lse(X[p, i, 1:4]) → .lse_n(X[p, i, 1], ..., X[p, i, 4])，prod(pow(a[i, 1:K], Q[j, 1:K])) → 逐項相乘，
# inprod(a[1:K], b[1:K]) → 逐項乘積的和。展開後就能向量化（每項是一個 cbind 索引）。
# 引數裡的範圍都要能在常數環境 env 算出（例如 1:4、1:K），而且長度相同；含迴圈索引（1:K[i]）的不展開
expand_ranges <- function(e, env) {
  if (!is.call(e)) return(e)
  for (i in seq_along(e)[-1]) {
    if (!is.null(e[[i]]) && !identical(e[[i]], quote(expr = ))) e[[i]] <- expand_ranges(e[[i]], env)
  }
  fn <- as.character(e[[1]])[1]
  if (fn == "inprod" && length(e) == 3) {
    e <- call("sum", call("*", e[[2]], e[[3]]))
    fn <- "sum"
  }
  if (!fn %in% c("sum", "prod", ".lse") || length(e) != 2) return(e)
  arg <- e[[2]]
  ranges <- list()
  multi_range <- FALSE
  is_range <- function(x) is.call(x) && identical(x[[1]], as.name(":"))
  collect <- function(x) {
    if (!is.call(x)) return(invisible())
    if (is_range(x)) {
      ranges[[length(ranges) + 1]] <<- x
      return(invisible())
    }
    # 同一個索引裡有兩個範圍（W[1:2, 1:2]）是外積，不是逐項配對：不展開，交給逐列迴圈
    if (identical(x[[1]], as.name("[")) && sum(vapply(as.list(x)[-(1:2)], is_range, logical(1))) > 1) {
      multi_range <<- TRUE
    }
    for (a in call_args(x)) collect(a)
  }
  collect(arg)
  if (length(ranges) == 0 || multi_range) return(e)
  # 不同的範圍式子（a[1:K] * b[1:J]）也不展開
  if (length(unique(vapply(ranges, \(r) paste(deparse(r), collapse = ""), character(1)))) > 1) return(e)
  vals <- lapply(ranges, \(r) tryCatch(eval(r, env), error = function(err) NULL))
  ok <- all(vapply(vals, \(v) is.numeric(v) && length(v) > 0 && length(v) <= 200, logical(1)))
  if (!ok || !all(vapply(vals, \(v) identical(as.numeric(v), as.numeric(vals[[1]])), logical(1)))) return(e)
  replace_range <- function(x, v) {
    if (!is.call(x)) return(x)
    if (identical(x[[1]], as.name(":"))) return(as.integer(v))
    as.call(c(list(x[[1]]), lapply(as.list(x)[-1], replace_range, v = v)))
  }
  terms <- lapply(vals[[1]], \(v) replace_range(arg, v))
  if (fn == ".lse") return(as.call(c(list(as.name(".lse_n")), terms)))
  op <- if (fn == "sum") "+" else "*"
  Reduce(\(acc, t) call(op, acc, t), terms[-1], terms[[1]])
}

# jaba_model() 的物件與資料 → 分好層、補好起始值的 IR，與外層參數規格（gen_program()）
gen_plan <- function(dsl, data, inits = list(), bayes = FALSE, compiled = NULL,
                     coords = NULL, inference = NULL) {
  if (!inherits(dsl, "jaba_dsl")) {
    stop("jaba.torch: the model must come from jaba_model()", call. = FALSE)
  }
  user_init_vars <- if (!is.null(compiled)) (compiled$user_init_vars %||% names(inits)) else names(inits)
  if (!is.null(compiled)) {
    tr <- compiled$tr
    ir <- compiled$ir
    data_used <- compiled$data_used
    dat_all <- compiled$dat_all
  } else {
    tr <- jaba.ir::dsl_translate(dsl, data, coords = coords, inference = inference)
    tie_norm <- normalize_tie_inits(inits, tr, caller = "jaba_fit")
    inits <- tie_norm$inits
    user_init_vars <- unique(c(user_init_vars, tie_norm$mapped_free))
    constants <- tr$constants %||% list()
    for (v in names(tr$data)) {
      if (!is.null(constants[[v]])) constants[[v]] <- tr$data[[v]] else data[[v]] <- tr$data[[v]]
    }
    used <- all.names(tr$code)
    data_used <- data[names(data) %in% used]
    const_used <- constants[names(constants) %in% used]
    for (v in names(tr$fix)) {
      fv <- tr$fix[[v]]
      x <- inits[[v]] %||% fv
      x[!is.na(fv)] <- fv[!is.na(fv)]
      inits[[v]] <- x
    }
    dat_all <- c(data_used, const_used)
    ir <- jaba.ir::ir_compile(tr$code, dat_all, inits = inits)
  }

  # 使用既有 auto_layers() 依 IR 自動分層與設定 log_par / pd_par，並補齊起始值
  latent_vars <- unlist(tr$latent, use.names = FALSE) %||% character()
  auto_lat <- tr$latent$auto %||% character()
  explicit_lat <- setdiff(latent_vars, auto_lat)
  auto <- auto_layers(ir, names(data_used), latent = latent_vars, bayes = bayes, assigned = explicit_lat)
  fixed <- auto$fixed
  ordered_par <- tr$ordered %||% list()
  ord_names <- names(ordered_par) %||% character()
  log_par <- auto$log_par %||% character()
  pd_par <- setdiff(auto$pd_par, ord_names)

  roles <- prior_roles(tr$code, fixed)
  scale <- lapply(stats::setNames(fixed, fixed), \(v) {
    if (roles[[v]] %in% c("sd", "prec", "var")) prior_scale(ir, v, data_used)
  })
  ir <- fill_inits(ir, fixed, mult = product_factors(tr$code, names(dat_all)), roles = roles, scale = scale)

  # 為 ordered() 參數自動填入嚴格遞增起始值（若先驗為正值支撐域，則使用正數遞增起點）
  pos_dists_ord <- c("dgamma", "dexp", "dlnorm", "dinvgamma", "dweib", "dchisq", "dpar",
    "dhalfflat", "dpc_sd", "dpc_prec")
  for (v in intersect(ord_names, fixed)) {
    entry <- ordered_par[[v]]
    dims_v <- ir$vars[[v]]$dims
    blks <- if (is.list(entry) && !is.null(entry$blocks)) {
      entry$blocks
    } else {
      jaba.ir::ordered_blocks(dims_v, axis = if (is.list(entry)) entry$axis else NULL)
    }
    is_pos_ord <- FALSE
    for (rr in jaba.ir::ir_var_rows(ir, v)) {
      dd_o <- ir$decls[[ir$row_decl[rr]]]
      if (identical(dd_o$type, "stoch")) {
        if (dd_o$dist %in% pos_dists_ord) { is_pos_ord <- TRUE; break }
        if (isTRUE(dd_o$truncated)) {
          lo_e <- as.list(dd_o$rhs)[["lower_"]]
          if (is.numeric(lo_e) && length(lo_e) == 1L && is.finite(lo_e) && lo_e >= 0) {
            is_pos_ord <- TRUE; break
          }
        }
      }
    }
    x_v <- as.numeric(ir$values[[v]])
    if ((v %in% user_init_vars) && !anyNA(x_v)) next
    need_fill <- FALSE
    for (blk in blks) {
      vals_b <- x_v[blk]
      bad_pos <- is_pos_ord && any(!is.na(vals_b) & vals_b <= 0)
      if (anyNA(vals_b) || bad_pos || (length(vals_b) > 1L && any(diff(vals_b) <= 0))) {
        x_v[blk] <- if (is_pos_ord) {
          seq(0.5, by = 0.5, length.out = length(blk))
        } else {
          seq(-1, 1, length.out = length(blk))
        }
        need_fill <- TRUE
      }
    }
    if (need_fill) {
      ir$values[[v]] <- if (length(dims_v) > 1L) array(x_v, dim = dims_v) else x_v
    }
  }

  has_explicit <- length(explicit_lat) > 0L || length(auto_lat) > 0L
  rnd_vars <- if (has_explicit) {
    unique(c(tr$latent$random, tr$latent$laplace, intersect(auto$random, auto_lat)))
  } else {
    auto$random %||% character()
  }
  sr_vars <- if (has_explicit) {
    unique(c(tr$latent$sr, tr$latent$quadrature, tr$latent$grid, intersect(auto$sr, auto_lat)))
  } else {
    auto$sr %||% character()
  }
  mz_vars <- if (has_explicit) {
    unique(c(tr$latent$marginalize, tr$latent$sum, intersect(auto$marginalize, auto_lat)))
  } else {
    auto$marginalize %||% character()
  }
  ir <- jaba.ir::ir_layer(ir, data_used,
    fixed = fixed,
    random = rnd_vars %||% character(),
    sr = sr_vars %||% character(),
    marginalize = mz_vars %||% character(),
    log_par = log_par,
    pd_par = pd_par,
    ordered_par = ordered_par,
    bayes = bayes
  )
  jaba.ir::ir_validate(ir)
  prog <- gen_program(ir, map = tr$map %||% list())
  prog$meta$tr <- tr
  prog$meta$data_used <- data_used
  prog$meta$sr_adaptive <- tr$sr_adaptive
  prog$meta$sr_grid <- tr$sr_grid
  prog$meta$vi <- tr$vi
  prog
}

# ---- 單位與外層的列（原 R/torch_program.R）----
# 每個潛在變數宣告列所屬的單位（支援 N x K 矩陣）
ir_lat_row_units <- function(ir, lat_vars, ul) {
  elem_to_unit <- list()
  off <- 0L
  for (v in lat_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    u_map <- rep(NA_integer_, length(ir$values[[v]]))
    if (length(idx_v) > 0L) u_map[idx_v] <- ul$elem_unit[off + seq_along(idx_v)]
    elem_to_unit[[v]] <- u_map
    off <- off + length(idx_v)
  }
  lat_rows <- ir_var_rows(ir, lat_vars)
  row_unit <- rep(NA_integer_, ir_n_rows(ir))
  for (r in lat_rows) {
    u_r <- unique(stats::na.omit(elem_to_unit[[ir$decls[[ir$row_decl[r]]]$target]][ir_row_elems(ir, r)]))
    if (length(u_r) >= 1L) row_unit[r] <- u_r[1L]
  }
  list(lat_rows = lat_rows, row_unit = row_unit)
}

# 有潛在變數的宣告 d 裡，哪些列算進單位的聯合密度。資料變數只算有觀測的列，加上缺失元素自己的先驗那一列
# （部分缺失的共變量：缺失元素是潛在變數，lat_rows 是它們的列，不是觀測列）
unit_obj_rows <- function(ir, d, in_lat, lat_rows) {
  if (identical(d$type, "stoch") && isTRUE(ir$vars[[d$target]]$data) && !identical(d$dist, "dinterval")) {
    in_lat & (ir$row_obs | seq_along(in_lat) %in% lat_rows)
  } else {
    in_lat
  }
}

# 不屬於任何單位的敘述與它們要算的列：list(k = 宣告, keep = 列的遮罩)，照計算順序。宣告整個不碰潛在變數的照舊；
# 宣告只有部分列碰潛在變數時（例如共變量有觀測到的人），其餘的列也算外層的。block_k：有潛在變數的宣告
outer_plan <- function(ir, block_k, in_lat, skip = integer(0)) {
  obj <- ir$layer$row_in_obj
  for (k in seq_along(ir$decls)) {
    if (identical(ir$decls[[k]]$dist, "dinterval")) {
      rr <- ir_decl_rows(ir, k)
      obj[rr] <- obj[rr] | ir$row_obs[rr]
    }
  }
  rest <- obj & !in_lat & ir$row_stoch
  has_rest <- any(rest[unlist(lapply(block_k, \(k) ir_decl_rows(ir, k)), use.names = FALSE)])
  ks <- setdiff(if (has_rest) ir$order else ir$order[!ir$order %in% block_k], skip)
  lapply(ks, function(k) {
    stoch <- identical(ir$decls[[k]]$type, "stoch")
    list(k = k, keep = if (k %in% block_k) {
      if (stoch) rest else ir$layer$need_det & !in_lat
    } else if (stoch) obj else ir$layer$need_det)
  })
}
