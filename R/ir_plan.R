# 模式的分層計畫（對齊 jaba.ir 0.6.0 統一靜態計算圖與規劃原語）：
#   jaba_model() 的式子 → IR（jaba.ir）→ 自動分層（外層／ψ 層／單位層／列舉／VI）→ 起始值 → 外層參數規格 + ir_graph_plan。
# 純 IR 工具已上收到 jaba.ir 0.6.0（ir_unknown_vars、ir_auto_layers、ir_unit_labels、ir_fill_inits、ir_expand_ranges、
# ir_prior_roles、ir_prior_scale、ir_product_factors、ir_graph_plan），此處僅保留極薄的委派與 torch 專屬提醒。

positive_dists <- jaba.ir::ir_positive_dists

unit_labels <- function(ir, latent, marginalize = character(), idx = NULL) {
  jaba.ir::ir_unit_labels(ir, latent, marginalize, idx)
}

expand_ranges <- function(e, env = emptyenv()) {
  jaba.ir::ir_expand_ranges(e, env)
}

# 自動分層：委派 jaba.ir::ir_auto_layers()，並保留 jaba.torch 對 3–10 維小單位退回 Laplace 的提示訊息
auto_layers <- function(ir, data_names, latent, bayes, sr_points = 10, assigned = character()) {
  bad <- setdiff(latent, names(ir$vars))
  if (length(bad) > 0L) {
    stop(sprintf("jaba: `latent` names %s, which is not a variable of the BUGS code", paste(bad, collapse = ", ")),
      call. = FALSE)
  }
  out <- jaba.ir::ir_auto_layers(ir, data_names = data_names, latent = latent,
    bayes = bayes, sr_points = sr_points, assigned = assigned)
  wide <- setdiff(out$random, assigned)
  if (length(wide) > 0L) {
    wide <- wide[vapply(wide, \(v) {
      ul <- jaba.ir::ir_unit_labels(ir, v, out$marginalize, list(jaba.ir::ir_est_elems(ir, v)) |> stats::setNames(v))
      d <- if (length(ul$elem_unit) == 0L) 0L else max(tabulate(ul$elem_unit))
      d > 2L && d <= 10L
    }, logical(1))]
    if (length(wide) > 0L) {
      message(sprintf(paste0("jaba: %s has %d or more correlated elements per unit, so it is integrated by Laplace, ",
        "which can be inaccurate when each unit has little data (binary responses). Check the fit against ",
        "adaptive quadrature (|> quadrature() in jaba_model(), or latent = list(quadrature = ...)), or reparameterize."),
        paste(wide, collapse = ", "), 3))
    }
  }
  out
}

# quadrature() 沒給點數時每維的點數：1–2 維的單位 10 點（同自動分層）；3 維每維 7 點（343 點）；
# 4 維以上取 10、7、4 中每單位點數 q^d 不超過 5,000 的最大者
default_quad_points <- function(d) {
  if (!is.finite(d) || d <= 2) return(10)
  if (d == 3) return(7)
  ok <- c(10, 7, 4)[c(10, 7, 4)^d <= 5000]
  if (length(ok) > 0) ok[1] else 4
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

# 目標函數只留讀到未知數的列。只讀到 fix() 固定值的觀測列（能力固定的人在難度固定的題目上的答案）是常數，
# 但是屬於概似：留下來，logLik() 與 AIC 才不會少算。as_data = TRUE 時固定值自己的列也是
gen_held_rows <- function(ir, held) {
  at <- unlist(lapply(names(ir$held), \(v) ir$def[[v]][ir$held[[v]]]), use.names = FALSE)
  below <- jaba.ir::ir_dependents(ir, at[!is.na(at)], through_stoch = FALSE)
  own <- vapply(ir$decls, \(d) d$target %in% unlist(lapply(held, `[[`, "data_var")), logical(1))[ir$row_decl]
  add <- which(ir$row_stoch & ir$row_obs & !ir$layer$row_in_obj & (own | seq_along(ir$row_obs) %in% below))
  if (!length(add)) return(ir)
  l <- ir$layer
  l$keep_row[add] <- TRUE
  l$row_in_obj[add] <- TRUE
  l$row_layer[add] <- "data"
  det <- setdiff(jaba.ir::ir_ancestors(ir, add), which(ir$row_stoch | l$need_det))
  l$need_det[det] <- TRUE
  l$row_in_obj[det] <- TRUE
  l$row_layer[det] <- "determ"
  ir$layer <- l
  ir
}

# jaba_model() 的物件與資料 → 分好層、補好起始值的 IR、靜態計算圖計畫（ir_graph_plan）與外層參數規格（gen_program()）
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
    dat_all <- c(data_used, const_used)
    ir <- jaba.ir::ir_compile(tr$code, dat_all, inits = inits)
  }
  # fix()：固定的元素在 IR 裡是常數（位置在 ir$held），哪些固定、算不算先驗的資料在 tr$held（jaba.ir 0.7.0）
  held <- tr$held %||% list()
  for (v in intersect(names(held), names(ir$values))) {
    x <- as.numeric(held[[v]]$values)
    ir$values[[v]][!is.na(x)] <- x[!is.na(x)]
  }
  held_dist <- gen_held_dist(dsl, held)
  gen_fix_classes(held, held_dist)
  gen_fix_at_end(held, held_dist)

  # 逐變數推論規則表（jaba.ir 0.6.0）：
  # - 純單位層 |> vi()（或 bifactor 一般因素 |> vi() + 特定因素 |> quadrature()）走單位層變分嵌入（u）。
  # - 當模式同時有單位層 |> quadrature()（例如每人 theta）與跨單位共用潛在變項 |> vi()（例如評分者／隨機題目），
  #   把共用 |> vi() 路由進 ψ 層並預設啟用 CVI（psi_method = "cvi"），零新增語法關鍵字。
  rules <- tr$rules %||% list()
  vi_vars <- names(Filter(\(r) identical(r$rule, "vi"), rules))
  latent_vars <- unique(c(unlist(tr$latent, use.names = FALSE), vi_vars)) %||% character()
  auto_lat <- tr$latent$auto %||% character()
  explicit_lat <- setdiff(latent_vars, auto_lat)
  auto <- auto_layers(ir, names(data_used), latent = latent_vars, bayes = bayes, assigned = explicit_lat)
  # fix() 不能和 quadrature()、laplace() 寫在一起，所以有固定元素的變數一律自動分層，其他變數有標記時也是。
  # 自動分到單位層的，和寫了 quadrature() 的一樣算
  held_free <- unlist(lapply(held, `[[`, "free_var"), use.names = FALSE)
  quad_explicit <- unique(c(tr$latent$sr, tr$latent$quadrature, tr$latent$grid, intersect(held_free, auto$sr)))
  cvi_psi_vars <- character()
  if (length(vi_vars) > 0L && length(quad_explicit) > 0L) {
    # 檢查是否為 bifactor 星狀樹（例如 g |> vi() + s |> quadrature()）：若是則維持單位層折疊 + 學的 VI
    bf_cand <- if (length(unique(c(quad_explicit, vi_vars))) == 2L) {
      jaba.ir::ir_detect_bifactor(ir, unique(c(quad_explicit, vi_vars)), jaba.ir::ir_unknown_vars(ir, names(data_used)))
    }
    is_bf_unit_vi <- !is.null(bf_cand) && (bf_cand$gen %in% vi_vars)
    if (!is_bf_unit_vi) {
      cvi_psi_vars <- vi_vars
      vi_vars <- character()
    }
  }
  has_explicit <- length(explicit_lat) > 0L || length(auto_lat) > 0L
  auto_lat <- union(auto_lat, setdiff(intersect(held_free, c(auto$random, auto$sr)), explicit_lat))
  fixed <- auto$fixed
  ordered_par <- tr$ordered %||% list()
  ord_names <- names(ordered_par) %||% character()
  log_par <- auto$log_par %||% character()
  pd_par <- setdiff(auto$pd_par, ord_names)

  roles <- jaba.ir::ir_prior_roles(ir, fixed)
  scale <- lapply(stats::setNames(fixed, fixed), \(v) {
    if (roles[[v]] %in% c("sd", "prec", "var")) jaba.ir::ir_prior_scale(ir, v, data_used)
  })
  ir <- jaba.ir::ir_fill_inits(ir,
    vars = fixed,
    mult = jaba.ir::ir_product_factors(tr$code, names(dat_all)),
    roles = roles,
    scale = scale,
    ordered = ordered_par,
    user_init_vars = user_init_vars
  )

  rnd_vars <- if (has_explicit) {
    setdiff(unique(c(tr$latent$random, tr$latent$laplace, cvi_psi_vars, intersect(auto$random, auto_lat))), vi_vars)
  } else {
    auto$random %||% character()
  }
  sr_vars <- if (has_explicit) {
    unique(c(tr$latent$sr, tr$latent$quadrature, tr$latent$grid, vi_vars, intersect(auto$sr, auto_lat)))
  } else {
    auto$sr %||% character()
  }
  mz_vars <- if (has_explicit) {
    unique(c(tr$latent$marginalize, tr$latent$sum, intersect(auto$marginalize, auto_lat)))
  } else {
    auto$marginalize %||% character()
  }

  eff_rules <- rules
  for (v in setdiff(sr_vars, c(vi_vars, names(eff_rules)))) eff_rules[[v]] <- list(rule = "quadrature")
  for (v in setdiff(rnd_vars, c(cvi_psi_vars, names(eff_rules)))) eff_rules[[v]] <- list(rule = "laplace")
  for (v in setdiff(mz_vars, names(eff_rules))) eff_rules[[v]] <- list(rule = "enumerate")

  ir <- tryCatch(jaba.ir::ir_layer(ir, data_used,
    fixed = fixed,
    random = rnd_vars %||% character(),
    sr = sr_vars %||% character(),
    marginalize = mz_vars %||% character(),
    log_par = log_par,
    pd_par = pd_par,
    ordered_par = ordered_par,
    bayes = bayes
  ), jaba_no_layer = function(e) {
    # 有一個潛在變項標了規則之後，其餘的不再自動分配。沒標的那個會落到「不在任何層」：用 DSL 的詞講原因
    marked <- names(rules)
    if (!has_explicit || length(marked) == 0L) stop(e)
    how <- vapply(marked, \(v) sprintf("%s |> %s()", v, if (identical(rules[[v]]$rule, "vi")) "variational" else rules[[v]]$rule), "")
    loose <- paste(e$vars, collapse = ", ")
    stop(sprintf(paste0("%s has no inference rule. Once one latent variable is marked (%s), the others are not ",
      "assigned automatically: add `|> quadrature()` (integrated for each unit), `|> laplace()` or `|> variational()` to %s.%s"),
      loose, paste(how, collapse = ", "), loose,
      if (any(vapply(rules, \(r) identical(r$rule, "vi"), logical(1)))) {
        paste0(" For crossed designs (persons by raters), `|> quadrature()` on the variable of each unit with ",
          "`|> variational()` on the shared one gives collapsed variational inference")
      } else ""), call. = FALSE)
  })
  if (length(held)) ir <- gen_held_rows(ir, held)
  jaba.ir::ir_validate(ir)
  gp <- jaba.ir::ir_graph_plan(ir,
    rules = eff_rules,
    ordered = ordered_par,
    prior = if (bayes) "map" else "ml"
  )
  prog <- gen_program(ir)
  prog$meta$tr <- tr
  prog$meta$held <- held
  prog$meta$held_dist <- held_dist
  # 固定值不算資料、又沒有自由元素時，先驗的未知數沒有資料，不估計：說出來，不要無聲消失
  free_stoch <- unique(vapply(ir$decls[ir$row_decl[ir$row_stoch & !ir$row_obs]], `[[`, character(1), "target"))
  prog$meta$held_lost <- setdiff(intersect(unlist(lapply(held, `[[`, "unknown")), free_stoch), c(fixed, rnd_vars, sr_vars, mz_vars))
  prog$meta$data_used <- data_used
  prog$meta$user_init_vars <- user_init_vars
  prog$meta$cut <- names(jaba_cut_vars(dsl))
  prog$meta$sr_adaptive <- tr$sr_adaptive
  prog$meta$sr_grid <- tr$sr_grid
  prog$meta$vi <- tr$vi
  prog$meta$vi_vars <- vi_vars
  prog$meta$cvi_psi_vars <- cvi_psi_vars
  prog$meta$psi_method <- if (length(cvi_psi_vars) > 0L) "cvi" else "laplace"
  prog$meta$marks <- jaba_marks(dsl, rules)
  prog$meta$rules <- eff_rules
  prog$meta$graph_plan <- gp
  prog$meta$nz_pattern <- gp$nz_pattern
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
