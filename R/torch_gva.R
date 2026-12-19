# 純 torch 高斯變分逼近引擎（GVA：箭頭形聯合 Newton + Schur 補數 SE，另保留 EM 備援）
# 支援任意潛在維度 D >= 1（含 3D+ MIRT 等 Gauss-Hermite 求積無法負荷之高維度模式）。
# 支援全共變異數矩陣 (cov = "full", log-Cholesky) 與對角 (cov = "diag")，
# 以及 1D/2D Gauss-Hermite 或高維對偶蒙地卡羅（Antithetic MC / CRN）ELBO 求積。

# 下三角（column-major lower.tri 順序）對應到 row-major K x K 扁平張量的 1-based 位置（O(K^2)，避免 O(K^4) 稠密矩陣）
gva_lower_idx <- function(K) {
  pos <- which(lower.tri(diag(K)), arr.ind = TRUE)
  as.integer((pos[, 1L] - 1L) * K + pos[, 2L])
}

# ---- GVAQ（逐項 1D 投影 Gauss-Hermite + 精確 2d Sigma-Points 常態先驗）編譯期分析 ----

gvaq_expr_uses <- function(e, syms) {
  if (length(syms) == 0L) return(FALSE)
  if (is.name(e)) return(as.character(e) %in% syms)
  if (!is.call(e)) return(FALSE)
  any(vapply(as.list(e)[-1L], gvaq_expr_uses, logical(1), syms = syms))
}

gvaq_expr_is_affine <- function(e, lat_syms, determ_map, seen = character(0)) {
  if (!is.call(e) && !is.name(e)) return(TRUE)
  if (is.name(e)) {
    nm <- as.character(e)
    if (nm %in% names(determ_map)) {
      if (nm %in% seen) return(FALSE)
      return(gvaq_expr_is_affine(determ_map[[nm]], lat_syms, determ_map, c(seen, nm)))
    }
    return(TRUE)
  }
  all_lat <- union(lat_syms, names(determ_map))
  if (!gvaq_expr_uses(e, all_lat)) return(TRUE)
  op <- as.character(e[[1L]])
  args <- as.list(e)[-1L]
  if (op %in% c("(", "+", "-", "sum", "c", "jtp_rowvec")) {
    return(all(vapply(args, gvaq_expr_is_affine, logical(1),
      lat_syms = lat_syms, determ_map = determ_map, seen = seen)))
  }
  if (op == "[") {
    arr_ok <- gvaq_expr_is_affine(args[[1L]], lat_syms, determ_map, seen)
    idx_uses <- any(vapply(args[-1L], gvaq_expr_uses, logical(1), syms = all_lat))
    return(arr_ok && !idx_uses)
  }
  if (op == "jtp_slice") {
    arr_ok <- gvaq_expr_is_affine(args[[1L]], lat_syms, determ_map, seen)
    idx_uses <- gvaq_expr_uses(args[[2L]], all_lat)
    return(arr_ok && !idx_uses)
  }
  if (op %in% c("*", "%*%")) {
    u1 <- gvaq_expr_uses(args[[1L]], all_lat)
    u2 <- gvaq_expr_uses(args[[2L]], all_lat)
    if (u1 && u2) return(FALSE)
    return(gvaq_expr_is_affine(args[[1L]], lat_syms, determ_map, seen) &&
      gvaq_expr_is_affine(args[[2L]], lat_syms, determ_map, seen))
  }
  if (op == "/") {
    if (gvaq_expr_uses(args[[2L]], all_lat)) return(FALSE)
    return(gvaq_expr_is_affine(args[[1L]], lat_syms, determ_map, seen))
  }
  FALSE
}

gvaq_build_plan <- function(ir, lat_vars, lat_rows, ul, perm, d_u, block_k, block_steps, in_lat) {
  # 1. 建立 (變數, 元素索引) -> 單位內座標 (1..d_u) 映射，並向下傳播至所有相依列
  n_ir <- length(ir$row_decl)
  row_coords <- vector("list", n_ir)
  inv_perm <- order(perm)
  elem_to_coord_flat <- ((inv_perm - 1L) %% d_u) + 1L
  elem_to_coord <- list()
  off <- 0L
  for (v in lat_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    n_v <- length(idx_v)
    c_map <- rep(NA_integer_, length(ir$values[[v]]))
    if (n_v > 0L) c_map[idx_v] <- elem_to_coord_flat[off + seq_len(n_v)]
    elem_to_coord[[v]] <- c_map
    off <- off + n_v
  }
  for (r in lat_rows) {
    v_r <- ir$decls[[ir$row_decl[r]]]$target
    el_r <- jaba.ir::ir_row_elems(ir, r)
    cs <- sort(unique(as.integer(stats::na.omit(elem_to_coord[[v_r]][el_r]))))
    if (length(cs) > 0L) row_coords[[r]] <- cs
  }
  child <- jaba.ir::ir_adjacency(ir, "down")
  frontier <- unique(lat_rows)
  while (length(frontier) > 0L) {
    nxt <- integer(0)
    for (r in frontier) {
      rc <- row_coords[[r]]
      if (length(rc) == 0L) next
      for (to in child[[r]]) {
        old <- row_coords[[to]]
        merged <- sort(unique(c(old, rc)))
        if (!identical(old, merged)) {
          row_coords[[to]] <- merged
          nxt <- c(nxt, to)
        }
      }
    }
    frontier <- unique(nxt)
  }
  row_nc <- lengths(row_coords)

  # 2. 蒐集區塊內的決定性中間變數與編譯後步驟的對應
  determ_map <- list()
  determ_steps <- list()
  step_rules <- list()
  step_idx <- 0L
  for (k in block_k) {
    dk <- ir$decls[[k]]
    in_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) && !identical(dk$dist, "dinterval")) {
      in_lat & ir$row_obs
    } else {
      in_lat
    }
    if (!any(in_k[ir_decl_rows(ir, k)])) next
    step_idx <- step_idx + 1L
    if (step_idx > length(block_steps)) return(NULL)
    sp <- block_steps[[step_idx]]
    if (identical(sp$type, "determ")) {
      if (isTRUE(sp$recursive)) return(NULL)
      determ_map[[sp$target]] <- sp$rhs
      determ_steps[[length(determ_steps) + 1L]] <- sp
      next
    }
    rk <- ir_decl_rows(ir, k)
    ak <- rk[in_k[rk]]
    max_nc <- if (length(ak) > 0L) max(row_nc[ak]) else 0L
    all_lat_syms <- union(lat_vars, names(determ_map))

    if (identical(sp$type, "censor")) {
      if (max_nc <= 1L) {
        step_rules[[length(step_rules) + 1L]] <- list(kind = "gh1d_coord", step = sp)
        next
      }
      return(NULL)
    }

    # Rule 1: 常態 / 多變量常態先驗（參數不含潛在變數）-> 精確 2*d_u sigma points
    args_use_lat <- vapply(sp$args, gvaq_expr_uses, logical(1), syms = all_lat_syms)
    if (sp$target %in% lat_vars && sp$dist %in% c("dnorm", "dmnorm", "dmnorm_rows") &&
        is.null(sp$trunc) && !any(args_use_lat)) {
      step_rules[[length(step_rules) + 1L]] <- list(kind = "sigma2d", step = sp)
      next
    }

    # Rule 2: 單一潛在座標（每列最多依賴 1 個潛在維度）-> 1D 邊際 GHQ
    if (max_nc <= 1L) {
      step_rules[[length(step_rules) + 1L]] <- list(kind = "gh1d_coord", step = sp)
      next
    }

    # Rule 3: 多潛在座標但僅透過單一仿射線性預測子進入觀測概似 -> 1D 仿射投影 GHQ
    mv_unsupported <- c("dmnorm", "dmnorm_rows", "ddirch", "dwish", "dinvwish")
    lhs_uses_lat <- gvaq_expr_uses(sp$lhs, all_lat_syms)
    if (!(sp$target %in% lat_vars) && is.null(sp$trunc) && !(sp$dist %in% mv_unsupported) &&
        !lhs_uses_lat && sum(args_use_lat) == 1L) {
      arg_nm <- names(sp$args)[which(args_use_lat)[1L]]
      if (gvaq_expr_is_affine(sp$args[[arg_nm]], lat_vars, determ_map)) {
        step_rules[[length(step_rules) + 1L]] <- list(
          kind = "gh1d_affine", step = sp, arg_nm = arg_nm
        )
        next
      }
    }

    return(NULL)
  }

  if (length(step_rules) == 0L) return(NULL)
  kinds <- vapply(step_rules, `[[`, character(1), "kind")
  list(
    determ_steps = determ_steps,
    sigma_steps = lapply(step_rules[kinds == "sigma2d"], `[[`, "step"),
    coord_steps = lapply(step_rules[kinds == "gh1d_coord"], `[[`, "step"),
    affine_entries = step_rules[kinds == "gh1d_affine"],
    rule_summary = table(kinds)
  )
}

#' Fit a jaba model using Gaussian Variational Approximation (GVA) in pure torch
#'
#' @param model A model from [jaba()] or [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param inits Optional named list of starting values.
#' @param bayes Logical; include priors and parameter transform Jacobians? Default `FALSE`.
#' @param cov Variational covariance per unit: `"full"` (default) or `"diag"`.
#' @param rule Integration rule for `E[log p(y, u | psi)]`: `"auto"` (prefers per-term `"gvaq"` when eligible, else `"gh"` for D <= 2, `"mc"` for D > 2), `"gvaq"` (per-term 1D projected Gauss-Hermite + exact 2D sigma-point normal prior), `"gh"`, or `"mc"`.
#' @param optimizer Optimization algorithm: `"newton"` (default, arrowhead joint Newton with Levenberg damping & Schur SE) or `"em"` (alternating Adam VE-step + `nlminb` VM-step).
#' @param se Standard-error estimator: `"schur"` (default, LRVB profile information), `"sandwich"` (envelope-theorem clustered sandwich), or `"conditional"` (fixed variational parameters).
#' @param n_mc Number of antithetic Monte Carlo samples when `rule = "mc"` (or for post-fit IS diagnostics under `"gvaq"`). Default `16L`.
#' @param gh_points Quadrature points per dimension when `rule = "gh"` or `"gvaq"`. Defaults to `9L` (`"gvaq"`), `5L` (`"gh"` 1D), or `3L` (`"gh"` 2D).
#' @param max_iter Maximum iterations. Default `80L`.
#' @param e_steps Adam gradient steps per VE-step (`optimizer = "em"` only). Default `15L`.
#' @param m_steps Maximum `nlminb` iterations per VM-step (`optimizer = "em"` only). Default `20L`.
#' @param lr Adam learning rate (`optimizer = "em"` only). Default `0.1`.
#' @param tol Convergence tolerance (`max |grad|` for `"newton"`, relative ELBO for `"em"`). Default `1e-6`.
#' @param seed Random seed for Monte Carlo draws (`rule = "mc"`). Default `1L`.
#' @param lower,upper Optional box bounds on outer parameters.
#' @param coords Optional named list of coordinate vectors (DSL v2).
#' @param inference Optional named list overriding latent-variable inference strategies (DSL v2).
#' @return An object of class `jaba_torch_fit` with `$elbo`, `$elbo_trace`, `$max_grad`, `$vcov` (Schur-complement), and `$variational`.
#' @export
jaba_gva <- function(model, data, inits = list(), bayes = FALSE,
                     cov = c("full", "diag"), rule = c("auto", "gvaq", "gh", "mc"),
                     optimizer = c("newton", "em"),
                     se = c("schur", "sandwich", "conditional"),
                     n_mc = 16L, gh_points = NULL, max_iter = 80L,
                     e_steps = 15L, m_steps = 20L, lr = 0.1, tol = 1e-6,
                     seed = 1L, lower = NULL, upper = NULL,
                     coords = NULL, inference = NULL) {
  cov <- match.arg(cov)
  rule <- match.arg(rule)
  optimizer <- match.arg(optimizer)
  se_req <- match.arg(se)
  t0 <- proc.time()[["elapsed"]]

  chk <- jaba_check(model, data, inits = inits, coords = coords, inference = inference)
  compiled <- chk$compiled
  if (length(chk$symmetry_inits) > 0L) {
    for (nm in names(chk$symmetry_inits)) {
      if (is.null(inits[[nm]])) {
        inits[[nm]] <- chk$symmetry_inits[[nm]]
        if (!any(compiled$ir$row_obs[jaba.ir::ir_var_rows(compiled$ir, nm)])) {
          compiled$ir$values[[nm]] <- as.numeric(inits[[nm]])
        } else {
          compiled <- NULL
        }
      }
    }
  }
  prog <- jaba_torch_program(model, data, inits = inits, bayes = bayes, compiled = compiled,
    coords = coords, inference = inference)
  ir <- prog$meta$ir

  lat_vars <- c(ir$layer$vars$sr, ir$layer$vars$random)
  if (length(lat_vars) == 0L) {
    stop("jaba_gva: the model has no continuous latent variables (|> integrate() or |> laplace())",
      call. = FALSE)
  }
  if (length(ir$layer$vars$marginalize) > 0L) {
    stop("jaba_gva: combined discrete |> enumerate() with GVA is not supported yet",
      call. = FALSE)
  }

  # 整理所有潛在變數的扁平化配置與散射資訊
  lat_specs <- list()
  off <- 0L
  for (v in lat_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    n_v <- length(idx_v)
    val0 <- as.numeric(ir$values[[v]])
    n_tot <- length(val0)
    sl_pos <- off + seq_len(n_v)
    rem <- setdiff(seq_len(n_tot), idx_v)
    lat_specs[[v]] <- list(
      n_v = n_v,
      n_tot = n_tot,
      idx_v = idx_v,
      sl_pos_t = tl(sl_pos),
      full = (n_v == n_tot && identical(idx_v, seq_len(n_tot))),
      rem = rem,
      rem_t = if (length(rem) > 0L) tt(val0[rem]) else NULL,
      ord_t = if (length(rem) > 0L) tl(order(c(idx_v, rem))) else NULL
    )
    off <- off + n_v
  }
  K <- off

  split_u <- function(u_flat) {
    out <- vector("list", length(lat_vars))
    names(out) <- lat_vars
    for (v in lat_vars) {
      sp <- lat_specs[[v]]
      u_v <- if (length(lat_vars) == 1L && sp$full) u_flat else u_flat$index_select(1L, sp$sl_pos_t)
      if (!sp$full) {
        if (length(sp$rem) > 0L) {
          u_v <- torch::torch_cat(list(u_v, sp$rem_t), dim = 1L)$index_select(1L, sp$ord_t)
        } else {
          u_v <- u_v$index_select(1L, tl(order(sp$idx_v)))
        }
      }
      out[[v]] <- u_v
    }
    out
  }

  # 依 unit_labels 偵測獨立單位 (n_unit x d_u)
  ul <- unit_labels(ir, lat_vars, character(), ir$layer$idx[lat_vars])
  counts <- tabulate(ul$elem_unit, nbins = ul$n_unit)
  is_grouped <- ul$n_unit > 1L && length(unique(counts)) == 1L && !anyNA(ul$elem_unit)

  if (is_grouped) {
    n_unit <- ul$n_unit
    d_u <- as.integer(counts[1L])
    perm <- order(ul$elem_unit)
    inv_perm_t <- tl(order(perm))
    eval_joint <- function(p_t, u_mat) {
      u_flat <- u_mat$reshape(c(-1L))
      if (!identical(perm, seq_len(K))) {
        u_flat <- u_flat$index_select(1L, inv_perm_t)
      }
      prog$eval_total(p_t, split_u(u_flat))
    }
  } else {
    n_unit <- 1L
    d_u <- K
    eval_joint <- function(p_t, u_mat) {
      prog$eval_total(p_t, split_u(u_mat$reshape(c(-1L))))
    }
  }

  # 預先切分外層宣告與潛在區塊宣告，供 GVAQ 編譯期分析與 S-batch 張量化加速
  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env
  static_parent <- prog$meta$static_parent %||% list2env(static_env, parent = prog$meta$math_env %||% torch_prog_math_env())
  dists <- prog$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))

  ru_init <- ir_lat_row_units(ir, lat_vars, ul)
  lat_rows <- ru_init$lat_rows
  row_unit <- ru_init$row_unit
  child <- ir_adjacency(ir, "down")
  frontier <- lat_rows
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
  in_lat <- !is.na(row_unit)
  need_det_lat <- need_det | in_lat
  lat_decls <- unique(ir$row_decl[in_lat])
  outer_k <- ir$order[!ir$order %in% lat_decls]
  block_k <- ir$order[ir$order %in% lat_decls]

  outer_steps <- Filter(Negate(is.null), lapply(outer_k, \(k) {
    torch_prog_compile_decl(ir$decls[[k]], ir, k, row_in_obj, need_det)
  }))
  block_steps <- Filter(Negate(is.null), lapply(block_k, \(k) {
    dk <- ir$decls[[k]]
    in_k <- if (identical(dk$type, "stoch") && isTRUE(ir$vars[[dk$target]]$data) && !identical(dk$dist, "dinterval")) {
      in_lat & ir$row_obs
    } else {
      in_lat
    }
    sp <- torch_prog_compile_decl(dk, ir, k, in_k, need_det_lat)
    if (is.null(sp)) return(NULL)
    if (sp$type %in% c("stoch", "censor")) {
      rk <- ir_decl_rows(ir, k)
      ak <- which(in_k[rk])
      sp$u_idx_t <- tl(row_unit[rk[ak]])
    }
    sp
  }))

  # GVAQ 編譯期資格分析（支援任意維度 d_u 的常態先驗 2d sigma points + 1D 座標/仿射投影 GHQ）
  gvaq_plan <- if (is_grouped && rule %in% c("auto", "gvaq")) {
    gvaq_build_plan(ir, lat_vars, lat_rows, ul, perm, d_u, block_k, block_steps, in_lat)
  } else {
    NULL
  }

  # 選擇期望計算規則（GVAQ、Gauss-Hermite 或 對偶 Monte Carlo）
  rule_used <- if (rule == "auto") {
    if (!is.null(gvaq_plan)) {
      "gvaq"
    } else if (d_u <= 2L) {
      "gh"
    } else {
      "mc"
    }
  } else {
    rule
  }
  if (rule_used == "gvaq" && is.null(gvaq_plan)) {
    stop("jaba_gva: `rule = \"gvaq\"` requires grouped independent units whose stochastic terms are normal priors, single-coordinate likelihoods, or affine linear-predictor likelihoods; use `rule = \"mc\"` or `rule = \"gh\"`",
      call. = FALSE)
  }

  gh1d_gvaq <- if (rule_used == "gvaq") {
    gh_rule(gh_points %||% 9L)
  } else {
    NULL
  }
  gh1d_nodes_t <- if (!is.null(gh1d_gvaq)) tt(gh1d_gvaq$nodes) else NULL
  gh1d_weights_t <- if (!is.null(gh1d_gvaq)) tt(gh1d_gvaq$weights) else NULL

  if (rule_used == "gh") {
    if (d_u > 2L) {
      stop("jaba_gva: Gauss-Hermite rule (`rule = \"gh\"`) only supports d_u <= 2; use `rule = \"gvaq\"` or `rule = \"mc\"`",
        call. = FALSE)
    }
    pts <- gh_points %||% if (d_u == 1L) 5L else 3L
    gh <- gh_rule(pts)
    if (d_u == 1L) {
      Z <- matrix(gh$nodes, ncol = 1L)
      w_vec <- gh$weights
    } else {
      g_idx <- expand.grid(q1 = seq_along(gh$nodes), q2 = seq_along(gh$nodes))
      Z <- cbind(gh$nodes[g_idx$q1], gh$nodes[g_idx$q2])
      w_vec <- gh$weights[g_idx$q1] * gh$weights[g_idx$q2]
    }
    S <- nrow(Z)
    eps_list <- lapply(seq_len(S), \(s) tt(as.numeric(Z[s, ]))$view(c(1L, d_u)))
    w_list <- lapply(seq_len(S), \(s) tt(w_vec[s]))
  } else {
    n_half <- max(1L, as.integer(ceiling(n_mc / 2L)))
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    } else {
      NULL
    }
    on.exit({
      if (is.null(old_seed)) {
        if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
          rm(".Random.seed", envir = .GlobalEnv)
        }
      } else {
        assign(".Random.seed", old_seed, envir = .GlobalEnv)
      }
    }, add = TRUE)
    set.seed(seed)
    eps_list <- vector("list", 2L * n_half)
    for (h in seq_len(n_half)) {
      z_raw <- matrix(stats::rnorm(n_unit * d_u), nrow = n_unit, ncol = d_u)
      z_t <- tt(as.numeric(t(z_raw)))$view(c(n_unit, d_u))
      eps_list[[2L * h - 1L]] <- z_t
      eps_list[[2L * h]] <- -z_t
    }
    S <- length(eps_list)
    w_list <- rep(list(tt(1 / S)), S)
  }

  # 編譯期偵測：單一分組潛在變數時，將 S 個求積／MC 樣本張量化成 (S_c * n_unit, d_u)（含 S-chunking）
  build_gva_s_batch <- function(S_chunk) {
    if (!is_grouped || length(lat_vars) != 1L || S_chunk <= 1L || length(block_steps) == 0L) return(NULL)
    lat_v <- lat_vars[1L]
    if (!isTRUE(lat_specs[[lat_v]]$full)) return(NULL)
    if (any(vapply(block_steps, \(sp) identical(sp$type, "censor"), logical(1)))) return(NULL)
    grids <- lapply(block_k, \(k) ir$decls[[k]]$grid)
    if (any(vapply(grids, ncol, integer(1)) != 1L)) return(NULL)
    n_rows_k <- vapply(block_k, \(k) ir$decls[[k]]$n_rows, integer(1))
    for (k in block_k) {
      if (sum(in_lat[ir_decl_rows(ir, k)]) != ir$decls[[k]]$n_rows) return(NULL)
    }
    other_n <- setdiff(unique(n_rows_k), n_unit)
    if (length(other_n) > 1L) return(NULL)
    n_obs <- if (length(other_n) == 1L) other_n[1L] else n_unit

    collect_syms <- function(e) {
      if (is.symbol(e)) return(as.character(e))
      if (!is.call(e)) return(character(0))
      unlist(lapply(as.list(e)[-1L], collect_syms), use.names = FALSE)
    }
    find_lat_row_idx_syms <- function(e, target) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L && identical(e[[2L]], as.name(target))) {
        out <- c(out, collect_syms(e[[3L]]))
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_lat_row_idx_syms(a, target))
      out
    }
    find_any_idx_syms <- function(e) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L) {
        for (a in as.list(e)[-(1:2)]) out <- c(out, collect_syms(a))
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_any_idx_syms(a))
      out
    }

    determ_targets <- vapply(block_k, \(k) {
      d <- ir$decls[[k]]
      if (identical(d$type, "determ")) d$target else NA_character_
    }, character(1))
    determ_targets <- determ_targets[!is.na(determ_targets)]
    grid_cols <- unique(vapply(grids, \(g) colnames(g)[1L], character(1)))

    all_syms <- unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, collect_syms), use.names = FALSE)
    }), use.names = FALSE))
    ext_syms <- setdiff(all_syms, c(grid_cols, lat_v, determ_targets))

    lat_row_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else ir_dist_args(d)
      unlist(lapply(exprs, \(ex) find_lat_row_idx_syms(ex, lat_v)), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    any_idx_syms <- setdiff(unique(unlist(lapply(block_k, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, find_any_idx_syms), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    s_overrides <- list()
    for (nm in ext_syms) {
      is_param <- nm %in% names(ir$vars) && !isTRUE(ir$vars[[nm]]$data)
      if (is_param) {
        dm <- ir$vars[[nm]]$dims %||% length(ir$values[[nm]])
        if (length(ir$values[[nm]]) != 1L && (dm[1L] %in% c(n_unit, n_obs))) return(NULL)
        next
      }
      val <- if (nm %in% names(ir$inputs)) ir$inputs[[nm]] else if (nm %in% names(ir$vars)) ir$values[[nm]] else NULL
      if (is.null(val)) next
      if (!is.null(dim(val))) {
        if (dim(val)[1L] %in% c(n_unit, n_obs) && n_unit != 1L) return(NULL)
        next
      }
      len_v <- length(val)
      if (!len_v %in% c(n_unit, n_obs)) next
      if (nm %in% lat_row_idx_syms && len_v == n_obs) {
        shifted <- rep(as.integer(val), times = S_chunk) + rep((seq_len(S_chunk) - 1L) * n_unit, each = n_obs)
        s_overrides[[nm]] <- jtp_arr(tt(as.numeric(shifted)), S_chunk * n_obs, t_long = tl(shifted))
      } else if (nm %in% any_idx_syms) {
        rep_i <- rep(as.integer(val), times = S_chunk)
        s_overrides[[nm]] <- jtp_arr(tt(as.numeric(rep_i)), S_chunk * len_v, t_long = tl(rep_i))
      } else {
        s_overrides[[nm]] <- jtp_arr(tt(rep(as.numeric(val), times = S_chunk)), S_chunk * len_v)
      }
    }

    const_env <- list2env(ir$inputs, parent = baseenv())
    s_steps <- list()
    for (k in block_k) {
      d <- ir$decls[[k]]
      n_s_rows <- S_chunk * d$n_rows
      sub_s <- stats::setNames(list(seq_len(n_s_rows)), colnames(d$grid)[1L])
      vec_s <- function(e, is_lhs = FALSE) {
        if (is.name(e)) {
          nm <- as.character(e)
          if (nm %in% names(sub_s)) return(sub_s[[nm]])
          if (!is_lhs && n_s_rows > 1L && nm %in% names(ir$vars)) {
            vd <- ir$vars[[nm]]$dims
            if (length(vd) == 1L && vd[1L] > 1L && nm != lat_v) return(call("jtp_rowvec", e, n_s_rows))
          }
          return(e)
        }
        if (!is.call(e)) return(e)
        if (identical(e[[1L]], as.name("["))) {
          var <- e[[2L]]
          raw_idx <- as.list(e)[-(1:2)]
          loop_axes <- vapply(raw_idx, \(ix) {
            !(is.symbol(ix) && !nzchar(as.character(ix))) && any(all.vars(ix) %in% names(sub_s))
          }, logical(1))
          has_loop <- any(loop_axes)
          idx <- lapply(raw_idx, \(ix) if (is.symbol(ix) && !nzchar(as.character(ix))) NULL else vec_s(ix, is_lhs = TRUE))
          if (!has_loop) {
            idx_c <- lapply(raw_idx, \(ix) if (is.symbol(ix) && !nzchar(as.character(ix))) quote(expr = ) else vec_s(ix, is_lhs = TRUE))
            br_call <- as.call(c(list(as.name("["), var), idx_c))
            if (!is_lhs && n_s_rows > 1L && length(raw_idx) == 1L) return(call("jtp_rowvec", br_call, n_s_rows))
            return(br_call)
          }
          if (length(idx) == 1L) return(as.call(list(as.name("["), var, idx[[1L]])))
          return(call("jtp_slice", var, as.call(c(list(as.name("list")), idx)), loop_axes, n_s_rows))
        }
        as.call(c(list(e[[1L]]), lapply(as.list(e)[-1L], vec_s, is_lhs = is_lhs)))
      }
      prep_s <- function(e, is_lhs = FALSE) vec_s(expand_ranges(e, const_env), is_lhs = is_lhs)
      if (d$type == "determ") {
        if (d$target %in% all.vars(d$rhs)) return(NULL)
        s_steps[[length(s_steps) + 1L]] <- list(
          type = "determ", target = d$target, recursive = FALSE, full = TRUE,
          rhs = prep_s(d$rhs), n_tot = n_s_rows
        )
      } else {
        rows_k <- ir_decl_rows(ir, k)
        active_k <- which(in_lat[rows_k])
        ru <- row_unit[rows_k[active_k]]
        u_s <- rep(ru, times = S_chunk) + rep((seq_len(S_chunk) - 1L) * n_unit, each = length(ru))
        args_v <- lapply(ir_dist_args(d), prep_s)
        dist_name <- d$dist
        if (identical(dist_name, "dbern") && is.call(args_v$prob)) {
          fn_nm <- as.character(args_v$prob[[1L]])
          if (fn_nm %in% c("ilogit", "expit")) {
            dist_name <- "dbern_logit"
            args_v <- list(eta = args_v$prob[[2L]])
          } else if (fn_nm %in% c("iprobit", "phi")) {
            dist_name <- "dbern_probit"
            args_v <- list(eta = args_v$prob[[2L]])
          } else if (identical(fn_nm, "icloglog")) {
            dist_name <- "dbern_cloglog"
            args_v <- list(eta = args_v$prob[[2L]])
          }
        } else if (identical(dist_name, "dbin") && is.call(args_v$prob)) {
          fn_nm <- as.character(args_v$prob[[1L]])
          if (fn_nm %in% c("ilogit", "expit")) {
            dist_name <- "dbin_logit"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          } else if (fn_nm %in% c("iprobit", "phi")) {
            dist_name <- "dbin_probit"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          } else if (identical(fn_nm, "icloglog")) {
            dist_name <- "dbin_cloglog"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          }
        } else if (identical(dist_name, "dpois") && is.call(args_v$lambda) &&
                   identical(args_v$lambda[[1L]], as.name("exp"))) {
          dist_name <- "dpois_log"
          args_v <- list(log_lambda = args_v$lambda[[2L]])
        }
        trunc_spec <- NULL
        if (isTRUE(d$truncated)) {
          rhs_list <- as.list(d$rhs)
          lo_raw <- rhs_list[["lower_"]]
          hi_raw <- rhs_list[["upper_"]]
          is_empty_sym <- function(z) is.null(z) || (is.symbol(z) && !nzchar(as.character(z)))
          trunc_spec <- list(
            lo = if (is_empty_sym(lo_raw)) -Inf else prep_s(lo_raw),
            hi = if (is_empty_sym(hi_raw)) Inf else prep_s(hi_raw)
          )
        }
        s_steps[[length(s_steps) + 1L]] <- list(
          type = "stoch", target = d$target, dist = dist_name,
          lhs = prep_s(d$lhs, is_lhs = TRUE), args = args_v,
          trunc = trunc_spec, trunc_add = 0,
          n_rows = d$n_rows, n_active = n_s_rows,
          u_idx_s_t = tl(u_s)
        )
      }
    }

    list(
      S_chunk = S_chunk,
      lat_v = lat_v,
      lat_dims_s = if (d_u == 1L) S_chunk * n_unit else c(S_chunk * n_unit, d_u),
      s_static_parent = list2env(s_overrides, parent = static_parent),
      steps = s_steps
    )
  }

  n_rows_max_s <- if (length(block_k) > 0L) max(vapply(block_k, \(k) ir$decls[[k]]$n_rows, integer(1))) else 1L
  s_chunk_sz <- max(1L, min(S, as.integer(floor(500000L / max(1L, n_rows_max_s)))))
  s_chunks <- split(seq_len(S), ceiling(seq_len(S) / s_chunk_sz))
  s_batch_map <- list()
  can_s_batch <- TRUE
  for (sc_len in unique(lengths(s_chunks))) {
    sb_c <- if (sc_len > 1L) build_gva_s_batch(sc_len) else NULL
    if (is.null(sb_c)) {
      can_s_batch <- FALSE
      break
    }
    s_batch_map[[as.character(sc_len)]] <- sb_c
  }
  if (!can_s_batch) s_batch_map <- NULL

  # GVAQ 專用 S-batch（將 Q 個 1D GHQ 節點或 2*d_u 個 sigma points 展開成單次 libtorch 批次前向傳播）
  gvaq_coord_batch <- if (identical(rule_used, "gvaq") && length(gvaq_plan$coord_steps) > 0L &&
                          length(gh1d_gvaq$nodes) > 1L) {
    sb_q <- build_gva_s_batch(length(gh1d_gvaq$nodes))
    if (!is.null(sb_q)) {
      coord_tgts <- vapply(gvaq_plan$coord_steps, `[[`, character(1), "target")
      sb_q$steps <- Filter(\(st) identical(st$type, "determ") || (st$target %in% coord_tgts), sb_q$steps)
      sb_q
    } else {
      NULL
    }
  } else {
    NULL
  }
  gvaq_sigma_batch <- if (identical(rule_used, "gvaq") && length(gvaq_plan$sigma_steps) > 0L) {
    sb_sig <- build_gva_s_batch(2L * d_u)
    if (!is.null(sb_sig)) {
      sig_tgts <- vapply(gvaq_plan$sigma_steps, `[[`, character(1), "target")
      sb_sig$steps <- Filter(\(st) identical(st$type, "stoch") && (st$target %in% sig_tgts), sb_sig$steps)
      sb_sig
    } else {
      NULL
    }
  } else {
    NULL
  }

  # 預先堆疊全部 S 個樣本張量 (S, n_unit, d_u) 與權重 (S)
  if (rule_used == "gh") {
    eps_all_t <- tt(as.numeric(t(Z)))$view(c(S, 1L, d_u))$expand(c(S, n_unit, d_u))$contiguous()
    w_all_t <- tt(w_vec)
  } else {
    eps_all_t <- torch::torch_stack(eps_list, dim = 1L)
    w_all_t <- tt(rep(1 / S, S))
  }

  # 緊湊變分參數矩陣 Phi: (n_unit, n_phi)
  #   1..d_u: m; (d_u+1)..(2*d_u): log_d; (2*d_u+1)..n_phi: lower-tri L (cov == "full" & d_u > 1)
  use_full <- (cov == "full" && d_u > 1L)
  if (use_full && !is_grouped && d_u > 50L) {
    warning(sprintf("jaba_gva: ungrouped latent dimension d_u = %d > 50 with cov = \"full\" requires %d variational params; switching to cov = \"diag\"",
      d_u, as.integer(2L * d_u + d_u * (d_u - 1L) / 2L)), call. = FALSE)
    use_full <- FALSE
  }
  n_low <- if (use_full) as.integer(d_u * (d_u - 1L) / 2L) else 0L
  n_phi <- as.integer(2L * d_u + n_low)
  low_idx_exp_t <- if (use_full) tl(gva_lower_idx(d_u))$unsqueeze(1L)$expand(c(n_unit, n_low)) else NULL
  ent_const_u <- ts(0.5 * d_u * (1 + log(2 * pi)))
  ent_const <- ts(0.5 * n_unit * d_u * (1 + log(2 * pi)))

  unpack_phi <- function(Phi_t) {
    m <- Phi_t[, seq_len(d_u), drop = FALSE]
    # 僅保留寬鬆 float64 防溢位保護 [-15, 15]，不再硬夾 [-6, 3] 造成梯度歸零與假收斂
    log_d <- torch::torch_clamp(Phi_t[, d_u + seq_len(d_u), drop = FALSE], min = -15, max = 15)
    if (use_full) {
      low <- Phi_t[, (2L * d_u + 1L):n_phi, drop = FALSE]
      L_off <- torch::torch_zeros(c(n_unit, d_u * d_u), dtype = dt64())$
        scatter(2L, low_idx_exp_t, low)$view(c(n_unit, d_u, d_u))
      L <- torch::torch_diag_embed(torch::torch_exp(log_d)) + L_off
      list(m = m, log_d = log_d, L = L, sd = NULL)
    } else {
      list(m = m, log_d = log_d, L = NULL, sd = torch::torch_exp(log_d))
    }
  }

  sample_u <- function(up_phi, eps_s) {
    if (use_full) {
      e_exp <- if (eps_s$shape[1L] == 1L) eps_s$expand(c(n_unit, d_u)) else eps_s
      up_phi$m + torch::torch_matmul(up_phi$L, e_exp$unsqueeze(3L))$squeeze(3L)
    } else {
      up_phi$m + up_phi$sd * eps_s
    }
  }

  sample_u_all <- function(up_phi) {
    if (use_full) {
      up_phi$m$unsqueeze(1L) +
        torch::torch_matmul(up_phi$L$unsqueeze(1L), eps_all_t$unsqueeze(4L))$squeeze(4L)
    } else {
      up_phi$m$unsqueeze(1L) + up_phi$sd$unsqueeze(1L) * eps_all_t
    }
  }

  # 回傳 (S, n_unit) 逐樣本逐單位對數聯合機率矩陣（同時供整體 ELBO、逐單位 ELBO_i 與 IS 邊際概似共用）
  eval_s_unit_mat <- function(base_env, up_phi) {
    u_all_3d <- sample_u_all(up_phi)
    if (!is.null(s_batch_map)) {
      parts <- vector("list", length(s_chunks))
      for (ci in seq_along(s_chunks)) {
        s_idx <- s_chunks[[ci]]
        Sc <- length(s_idx)
        sb <- s_batch_map[[as.character(Sc)]]
        u_2d <- u_all_3d[s_idx, , , drop = FALSE]$reshape(c(Sc * n_unit, d_u))
        u_flat <- if (d_u == 1L) u_2d$reshape(c(-1L)) else u_2d$t()$contiguous()$reshape(c(-1L))
        s_env <- new.env(parent = sb$s_static_parent)
        for (nm in ls(base_env, all.names = TRUE)) s_env[[nm]] <- base_env[[nm]]
        s_env[[sb$lat_v]] <- jtp_arr(u_flat, sb$lat_dims_s)
        lp_su <- torch::torch_zeros(Sc * n_unit, dtype = dt64())
        for (sp in sb$steps) {
          lp_rows <- torch_prog_eval_step(sp, s_env, dists, ir)
          if (!is.null(lp_rows)) {
            lp_su <- lp_su$index_add(1L, sp$u_idx_s_t, lp_rows)
          }
        }
        parts[[ci]] <- lp_su$view(c(Sc, n_unit))
      }
      return(if (length(parts) == 1L) parts[[1L]] else torch::torch_cat(parts, dim = 1L))
    }

    # 一般備援路徑（支援多潛在變數或設限）：逐 s 計算每單位對數機率 (S, n_unit)
    rows_s <- vector("list", S)
    for (s in seq_len(S)) {
      u_mat_s <- u_all_3d[s, , , drop = FALSE]$squeeze(1L)
      if (d_u == 1L && u_mat_s$ndim == 0L) u_mat_s <- u_mat_s$unsqueeze(1L)
      u_flat <- u_mat_s$reshape(c(-1L))
      if (is_grouped && !identical(perm, seq_len(K))) u_flat <- u_flat$index_select(1L, inv_perm_t)
      u_list <- split_u(u_flat)
      s_env <- new.env(parent = base_env)
      for (v in names(u_list)) s_env[[v]] <- jtp_arr(u_list[[v]], ir$vars[[v]]$dims %||% length(ir$values[[v]]))
      lp_u <- torch::torch_zeros(n_unit, dtype = dt64())
      for (sp in block_steps) {
        lp_rows <- torch_prog_eval_step(sp, s_env, dists, ir)
        if (!is.null(lp_rows)) lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_rows)
      }
    rows_s[[s]] <- lp_u
    }
    torch::torch_stack(rows_s, dim = 1L)
  }

  # GVAQ 逐單位期望對數聯合機率 E_{q_i}[log p(y_i, u_i | psi)]（零 MC 雜訊、支援任意 d_u）
  eval_gvaq_unit_vec <- function(base_env, up_phi) {
    make_u_env <- function(u_mat_t) {
      u_flat <- u_mat_t$reshape(c(-1L))
      if (is_grouped && !identical(perm, seq_len(K))) u_flat <- u_flat$index_select(1L, inv_perm_t)
      u_list <- split_u(u_flat)
      u_env <- new.env(parent = base_env)
      for (v in names(u_list)) {
        u_env[[v]] <- jtp_arr(u_list[[v]], ir$vars[[v]]$dims %||% length(ir$values[[v]]))
      }
      u_env
    }
    col_L <- function(k) {
      if (use_full) {
        up_phi$L[, , k]
      } else {
        out_k <- torch::torch_zeros_like(up_phi$m)
        out_k[, k] <- up_phi$sd[, k]
        out_k
      }
    }

    lp_u <- torch::torch_zeros(n_unit, dtype = dt64())

    # 輔助：將 (S_b, n_unit, d_u) 張量透過預編譯 s_batch 一次求值並回傳 (S_b, n_unit)
    run_gvaq_batch <- function(sb, u_3d) {
      Sb <- sb$S_chunk
      u_2d <- u_3d$reshape(c(Sb * n_unit, d_u))
      u_flat <- if (d_u == 1L) u_2d$reshape(c(-1L)) else u_2d$t()$contiguous()$reshape(c(-1L))
      s_env <- new.env(parent = sb$s_static_parent)
      for (nm in ls(base_env, all.names = TRUE)) s_env[[nm]] <- base_env[[nm]]
      s_env[[sb$lat_v]] <- jtp_arr(u_flat, sb$lat_dims_s)
      lp_su <- torch::torch_zeros(Sb * n_unit, dtype = dt64())
      for (sp in sb$steps) {
        lp_rows <- torch_prog_eval_step(sp, s_env, dists, ir)
        if (!is.null(lp_rows)) lp_su <- lp_su$index_add(1L, sp$u_idx_s_t, lp_rows)
      }
      lp_su$view(c(Sb, n_unit))
    }

    # 1. 常態 / 多變量常態先驗：精確 2 * d_u sigma points（權重 1 / (2 * d_u)）
    if (length(gvaq_plan$sigma_steps) > 0L) {
      sc_sig <- ts(sqrt(as.numeric(d_u)))
      w_sig <- ts(0.5 / as.numeric(d_u))
      if (!is.null(gvaq_sigma_batch)) {
        u_sig_list <- vector("list", 2L * d_u)
        for (k in seq_len(d_u)) {
          Lk_sc <- col_L(k) * sc_sig
          u_sig_list[[2L * k - 1L]] <- up_phi$m + Lk_sc
          u_sig_list[[2L * k]] <- up_phi$m - Lk_sc
        }
        lp_sig <- run_gvaq_batch(gvaq_sigma_batch, torch::torch_stack(u_sig_list, dim = 1L))
        lp_u <- lp_u + torch::torch_sum(lp_sig, dim = 1L) * w_sig
      } else {
        for (k in seq_len(d_u)) {
          Lk_sc <- col_L(k) * sc_sig
          for (sgn in c(1, -1)) {
            u_env <- make_u_env(up_phi$m + Lk_sc * ts(sgn))
            for (sp in gvaq_plan$sigma_steps) {
              lp_rows <- torch_prog_eval_step(sp, u_env, dists, ir)
              if (!is.null(lp_rows)) lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_rows * w_sig)
            }
          }
        }
      }
    }

    # 2. 單座標概似（每列最多依賴 1 個潛在維度）：共享 Q 個 1D 邊際 GHQ 節點（批次張量化）
    if (length(gvaq_plan$coord_steps) > 0L) {
      sd_marg <- if (use_full) {
        torch::torch_sqrt(torch::torch_clamp(torch::torch_sum(up_phi$L * up_phi$L, dim = 3L), min = 1e-30))
      } else {
        up_phi$sd
      }
      if (!is.null(gvaq_coord_batch)) {
        u_q_3d <- up_phi$m$unsqueeze(1L) + sd_marg$unsqueeze(1L) * gh1d_nodes_t$view(c(length(gh1d_gvaq$nodes), 1L, 1L))
        lp_q_mat <- run_gvaq_batch(gvaq_coord_batch, u_q_3d)
        lp_u <- lp_u + torch::torch_sum(gh1d_weights_t$unsqueeze(2L) * lp_q_mat, dim = 1L)
      } else {
        q_nodes <- gh1d_gvaq$nodes
        q_weights <- gh1d_gvaq$weights
        for (q in seq_along(q_nodes)) {
          u_env <- make_u_env(up_phi$m + sd_marg * ts(q_nodes[q]))
          for (dsp in gvaq_plan$determ_steps) torch_prog_eval_step(dsp, u_env, dists, ir)
          wq_t <- ts(q_weights[q])
          for (sp in gvaq_plan$coord_steps) {
            lp_rows <- torch_prog_eval_step(sp, u_env, dists, ir)
            if (!is.null(lp_rows)) lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_rows * wq_t)
          }
        }
      }
    }

    # 3. 多座標仿射線性預測子概似：m 與 m + L e_k 精確投影至 1D (mu_eta, sd_eta)，單次 (Q * N) 批次求值
    if (length(gvaq_plan$affine_entries) > 0L) {
      env_m <- make_u_env(up_phi$m)
      for (dsp in gvaq_plan$determ_steps) torch_prog_eval_step(dsp, env_m, dists, ir)
      env_ks <- vector("list", d_u)
      for (k in seq_len(d_u)) {
        ek <- make_u_env(up_phi$m + col_L(k))
        for (dsp in gvaq_plan$determ_steps) torch_prog_eval_step(dsp, ek, dists, ir)
        env_ks[[k]] <- ek
      }
      q_nodes <- gh1d_gvaq$nodes
      q_weights <- gh1d_gvaq$weights
      Q_gvaq <- length(q_nodes)
      expand_q_tensor <- function(tens, Q, n_r) {
        if (tens$ndim == 0L || tens$numel() == 1L) return(tens)
        if (tens$ndim == 1L && as.integer(tens$numel()) == n_r) {
          return(tens$unsqueeze(1L)$expand(c(Q, n_r))$reshape(c(Q * n_r)))
        }
        if (tens$ndim == 2L && as.integer(tens$shape[1L]) == n_r) {
          nc <- as.integer(tens$shape[2L])
          return(tens$unsqueeze(1L)$expand(c(Q, n_r, nc))$reshape(c(Q * n_r, nc)))
        }
        NULL
      }
      for (ent_a in gvaq_plan$affine_entries) {
        sp <- ent_a$step
        arg_nm <- ent_a$arg_nm
        fn_dist <- dists[[sp$dist]]
        x_val <- as_jtp_t(eval(sp$lhs, env_m))
        arg_vals_base <- lapply(sp$args, \(ae) as_jtp_t(eval(ae, env_m)))
        mu_eta <- arg_vals_base[[arg_nm]]
        var_eta <- torch::torch_zeros_like(mu_eta)
        for (k in seq_len(d_u)) {
          eta_k <- as_jtp_t(eval(sp$args[[arg_nm]], env_ks[[k]]))
          dk <- eta_k - mu_eta
          var_eta <- var_eta + dk * dk
        }
        sd_eta <- torch::torch_where(
          var_eta > ts(1e-28),
          torch::torch_sqrt(torch::torch_clamp(var_eta, min = 1e-28)),
          torch::torch_zeros_like(var_eta)
        )
        # 嘗試將全部 Q 個節點一次展成 (Q * n_r) 單次 libtorch 呼叫
        n_r <- as.integer(mu_eta$numel())
        can_batch_q <- (mu_eta$ndim == 1L && Q_gvaq > 1L)
        x_all <- if (can_batch_q) expand_q_tensor(x_val, Q_gvaq, n_r) else NULL
        if (is.null(x_all)) can_batch_q <- FALSE
        args_all <- NULL
        if (can_batch_q) {
          args_all <- vector("list", length(arg_vals_base))
          names(args_all) <- names(arg_vals_base)
          for (anm in names(arg_vals_base)) {
            if (identical(anm, arg_nm)) {
              args_all[[anm]] <- (mu_eta$unsqueeze(1L) + sd_eta$unsqueeze(1L) * gh1d_nodes_t$unsqueeze(2L))$
                reshape(c(Q_gvaq * n_r))
            } else {
              ex <- expand_q_tensor(arg_vals_base[[anm]], Q_gvaq, n_r)
              if (is.null(ex)) {
                can_batch_q <- FALSE
                break
              }
              args_all[[anm]] <- ex
            }
          }
        }
        if (can_batch_q) {
          lp_all <- do.call(fn_dist, c(list(x_all), args_all))$view(c(Q_gvaq, n_r))
          e_lp_rows <- torch::torch_sum(gh1d_weights_t$unsqueeze(2L) * lp_all, dim = 1L)
          lp_u <- lp_u$index_add(1L, sp$u_idx_t, e_lp_rows)
        } else {
          for (q in seq_along(q_nodes)) {
            args_q <- arg_vals_base
            args_q[[arg_nm]] <- mu_eta + sd_eta * ts(q_nodes[q])
            lp_q <- do.call(fn_dist, c(list(x_val), args_q))
            lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_q * ts(q_weights[q]))
          }
        }
      }
    }

    lp_u
  }

  eval_e_lp_units <- function(base_env, up_phi) {
    if (identical(rule_used, "gvaq")) {
      return(eval_gvaq_unit_vec(base_env, up_phi))
    }
    lp_su <- eval_s_unit_mat(base_env, up_phi)
    torch::torch_sum(w_all_t$unsqueeze(2L) * lp_su, dim = 1L)
  }

  eval_outer_env <- function(p_t) {
    up <- prog$unpack(p_t)
    base_env <- new.env(parent = static_parent)
    for (v in names(up$ph)) {
      dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
      base_env[[v]] <- jtp_arr(up$ph[[v]], dims)
    }
    outer_ll <- tt(0)
    for (sp in outer_steps) {
      lp <- torch_prog_eval_step(sp, base_env, dists, ir)
      if (!is.null(lp)) outer_ll <- outer_ll + torch::torch_sum(lp)
    }
    if (!is.null(up$jac_t)) outer_ll <- outer_ll + up$jac_t
    list(base_env = base_env, outer_ll = outer_ll)
  }

  # 逐單位 ELBO_i(p_t, Phi_t)（不含外層參數先驗項）：包絡定理下對 p_t 求導即得精確剖面分數 s_i！
  unit_elbo_fn <- function(p_t, Phi_t) {
    up_phi <- unpack_phi(Phi_t)
    oe <- eval_outer_env(p_t)
    e_lp_u <- eval_e_lp_units(oe$base_env, up_phi)
    ent_u <- torch::torch_sum(up_phi$log_d, dim = 2L) + ent_const_u
    e_lp_u + ent_u
  }

  neg_elbo <- function(p_t, Phi_t) {
    up_phi <- unpack_phi(Phi_t)
    ent <- torch::torch_sum(up_phi$log_d) + ent_const
    if (is_grouped) {
      oe <- eval_outer_env(p_t)
      e_ll <- torch::torch_sum(eval_e_lp_units(oe$base_env, up_phi))
      return(-(e_ll + oe$outer_ll + ent))
    }
    e_nll <- tt(0)
    for (s in seq_len(S)) {
      e_nll <- e_nll + w_list[[s]] * eval_joint(p_t, sample_u(up_phi, eps_list[[s]]))
    }
    e_nll - ent
  }

  # 外層參數盒狀界限（結合 prog$lower/upper 自然支撐界限與轉換參數 [-15, 15] 防溢位界限）
  d <- length(prog$par)
  if (is.null(lower) || is.null(upper)) {
    tr_plan <- ir$layer$transform %||% list()
    par_nms <- names(prog$par)
    is_tr <- vapply(par_nms, \(nm) {
      k_tr <- tr_plan[[nm]]$kind %||% "identity"
      k_tr != "identity"
    }, logical(1))
    def_lo <- prog$lower %||% rep(-Inf, d)
    def_hi <- prog$upper %||% rep(Inf, d)
    if (is.null(lower)) lower <- ifelse(is_tr, -15, def_lo)
    if (is.null(upper)) upper <- ifelse(is_tr, 15, def_hi)
  }

  # 箭頭形導數與單次 Cholesky 線性求解（全程保留在 libtorch 張量上，消除 CPU↔libtorch 乒乓與重複 LU 分解）
  eye_phi_t <- torch::torch_eye(n_phi, dtype = dt64())$unsqueeze(1L)
  eye_psi_t <- torch::torch_eye(d, dtype = dt64())

  arrow_derivs <- function(psi_r, Phi_r, hessian = TRUE) {
    psi_t <- tt(psi_r)$requires_grad_(TRUE)
    Phi_t <- tt(Phi_r)$requires_grad_(TRUE)
    f <- neg_elbo(psi_t, Phi_t)
    g <- torch::autograd_grad(f, list(psi_t, Phi_t), create_graph = hessian, allow_unused = TRUE)
    g1 <- if (is.null(g[[1L]]) || torch::is_undefined_tensor(g[[1L]])) torch::torch_zeros_like(psi_t) else g[[1L]]
    g2 <- if (is.null(g[[2L]]) || torch::is_undefined_tensor(g[[2L]])) torch::torch_zeros_like(Phi_t) else g[[2L]]
    g1_det <- g1$detach()
    g2_det <- g2$detach()
    out <- list(
      f = as.numeric(f$detach()$item()),
      g_psi_t = g1_det,
      g_Phi_t = g2_det,
      g_psi = as.numeric(g1_det$to(device = "cpu")),
      g_Phi = as.matrix(g2_det$to(device = "cpu"))
    )
    if (!hessian) return(out)

    A_rows <- vector("list", d)
    C_cols <- vector("list", d)
    z_psi <- torch::torch_zeros(d, dtype = dt64())
    z_Phi <- torch::torch_zeros(c(n_unit, n_phi), dtype = dt64())
    for (k in seq_len(d)) {
      hk <- torch::autograd_grad(g1[k], list(psi_t, Phi_t), retain_graph = TRUE, allow_unused = TRUE)
      A_rows[[k]] <- if (!is.null(hk[[1L]]) && !torch::is_undefined_tensor(hk[[1L]])) hk[[1L]]$detach() else z_psi
      C_cols[[k]] <- if (!is.null(hk[[2L]]) && !torch::is_undefined_tensor(hk[[2L]])) hk[[2L]]$detach() else z_Phi
    }
    A_t <- torch::torch_stack(A_rows, dim = 1L)
    C_t <- torch::torch_stack(C_cols, dim = 3L)

    D_cols <- vector("list", n_phi)
    for (cc in seq_len(n_phi)) {
      hc <- torch::autograd_grad(g2[, cc]$sum(), Phi_t, retain_graph = (cc < n_phi), allow_unused = TRUE)
      D_cols[[cc]] <- if (!is.null(hc[[1L]]) && !torch::is_undefined_tensor(hc[[1L]])) hc[[1L]]$detach() else z_Phi
    }
    D_t <- torch::torch_stack(D_cols, dim = 2L)
    D_t <- (D_t + D_t$transpose(2L, 3L)) * ts(0.5)
    c(out, list(A_t = A_t, C_t = C_t, D_t = D_t))
  }

  arrow_solve <- function(dr, lam) {
    D_d <- if (lam == 0) dr$D_t else dr$D_t + eye_phi_t * ts(lam)
    chol_D <- torch::linalg_cholesky_ex(D_d)
    if (max(as.integer(chol_D$info$to(device = "cpu"))) > 0L) return(NULL)
    # 一次批次 Cholesky 回代同時解出 D^{-1} C 與 D^{-1} g_Phi（免除兩次 LU linalg_solve）
    g_Phi_col <- dr$g_Phi_t$unsqueeze(3L)
    cg_rhs <- torch::torch_cat(list(dr$C_t, g_Phi_col), dim = 3L)
    cg_sol <- torch::torch_cholesky_solve(cg_rhs, chol_D$L)
    D_inv_C <- cg_sol[, , seq_len(d), drop = FALSE]
    D_inv_g <- cg_sol[, , d + 1L, drop = FALSE]

    Ct <- dr$C_t$transpose(2L, 3L)
    A_d <- if (lam == 0) dr$A_t else dr$A_t + eye_psi_t * ts(lam)
    schur <- A_d - torch::torch_matmul(Ct, D_inv_C)$sum(1L)
    schur_sym <- (schur + schur$t()) * ts(0.5)
    chol_s <- torch::linalg_cholesky_ex(schur_sym)
    if (as.integer(chol_s$info$to(device = "cpu")) > 0L) return(NULL)
    rhs <- dr$g_psi_t - torch::torch_matmul(Ct, D_inv_g)$sum(1L)$squeeze(2L)
    step_psi <- torch::torch_cholesky_solve(rhs$unsqueeze(2L), chol_s$L)$squeeze(2L)
    step_Phi <- (D_inv_g - torch::torch_matmul(D_inv_C, step_psi$view(c(-1L, 1L))))$squeeze(3L)
    list(
      psi = as.numeric(step_psi$to(device = "cpu")),
      Phi = as.matrix(step_Phi$to(device = "cpu")),
      schur = as.matrix(schur_sym$to(device = "cpu")),
      A = as.matrix(dr$A_t$to(device = "cpu"))
    )
  }

  # 初始值
  par_cur <- unname(as.numeric(prog$par))
  Phi_cur <- matrix(0, nrow = n_unit, ncol = n_phi)
  Phi_cur[, d_u + seq_len(d_u)] <- log(0.6)

  if (optimizer == "newton" && !is_grouped) {
    warning("jaba_gva: latent variables are not grouped into equal-sized independent units; switching `optimizer` from \"newton\" to \"em\"",
      call. = FALSE)
  }
  opt_used <- if (optimizer == "newton" && is_grouped) "newton" else "em"
  elbo_trace <- numeric(0)
  conv <- 1L
  gmax <- NA_real_
  dr_last <- NULL

  if (opt_used == "newton") {
    # 先對固定初始外層參數跑幾步快速 VE-step 熱啟動 Phi，打破 m_i = 0 的鞍點對稱
    Phi_warm <- tt(Phi_cur)$requires_grad_(TRUE)
    opt_warm <- torch::optim_adam(list(Phi_warm), lr = lr)
    p_det0 <- tt(par_cur)
    for (ws in seq_len(max(10L, as.integer(e_steps)))) {
      opt_warm$zero_grad()
      loss_w <- neg_elbo(p_det0, Phi_warm)
      loss_w$backward()
      opt_warm$step()
    }
    Phi_cur <- as.matrix(Phi_warm$detach()$to(device = "cpu"))

    for (it in seq_len(max_iter)) {
      dr <- arrow_derivs(par_cur, Phi_cur, hessian = TRUE)
      dr_last <- dr
      gmax <- max(abs(c(dr$g_psi, dr$g_Phi)))
      elbo_trace <- c(elbo_trace, -dr$f)
      if (is.finite(gmax) && gmax < tol) {
        conv <- 0L
        break
      }
      lam <- 0
      st <- NULL
      repeat {
        st <- arrow_solve(dr, lam)
        if (!is.null(st) && is.finite(sum(st$psi * dr$g_psi) + sum(st$Phi * dr$g_Phi)) &&
            (sum(st$psi * dr$g_psi) + sum(st$Phi * dr$g_Phi)) > 0) {
          break
        }
        lam <- max(2 * lam, 1e-3)
        if (lam > 1e8) {
          st <- NULL
          break
        }
      }
      if (is.null(st)) break

      max_dpsi <- max(abs(st$psi))
      t_step <- if (is.finite(max_dpsi) && max_dpsi > 3) 3 / max_dpsi else 1
      accepted <- FALSE
      repeat {
        psi_try <- pmin(pmax(par_cur - t_step * st$psi, lower), upper)
        Phi_try <- Phi_cur - t_step * st$Phi
        f_new <- tryCatch(
          torch::with_no_grad(as.numeric(neg_elbo(tt(psi_try), tt(Phi_try))$item())),
          error = function(e) Inf
        )
        if (is.finite(f_new) && f_new <= dr$f) {
          par_cur <- psi_try
          Phi_cur <- Phi_try
          accepted <- TRUE
          break
        }
        if (t_step < 1e-8) break
        t_step <- t_step / 2
      }
      if (!accepted) break
    }
    if (conv != 0L) {
      dr_last <- arrow_derivs(par_cur, Phi_cur, hessian = TRUE)
      gmax <- max(abs(c(dr_last$g_psi, dr_last$g_Phi)))
      elbo_trace <- c(elbo_trace, -dr_last$f)
      if (is.finite(gmax) && gmax < tol) conv <- 0L
    }
  } else {
    Phi_t <- tt(Phi_cur)$requires_grad_(TRUE)
    opt_ve <- torch::optim_adam(list(Phi_t), lr = lr)
    elbo_prev <- -Inf
    for (it in seq_len(max_iter)) {
      p_det <- tt(par_cur)
      if (!is.null(s_batch_map) && !identical(rule_used, "gvaq")) {
        up_ve <- prog$unpack(p_det)
        base_env_ve <- new.env(parent = static_parent)
        for (v in names(up_ve$ph)) {
          dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
          base_env_ve[[v]] <- jtp_arr(up_ve$ph[[v]]$detach(), dims)
        }
        torch::with_no_grad({
          for (sp in outer_steps) {
            if (identical(sp$type, "determ")) {
              torch_prog_eval_step(sp, base_env_ve, dists, ir)
            }
          }
        })
        for (es in seq_len(e_steps)) {
          opt_ve$zero_grad()
          up_phi <- unpack_phi(Phi_t)
          lp_su <- eval_s_unit_mat(base_env_ve, up_phi)
          e_ll <- torch::torch_sum(w_all_t * torch::torch_sum(lp_su, dim = 2L))
          loss_ve <- -(e_ll + torch::torch_sum(up_phi$log_d) + ent_const)
          loss_ve$backward()
          opt_ve$step()
        }
      } else {
        for (es in seq_len(e_steps)) {
          opt_ve$zero_grad()
          loss_ve <- neg_elbo(p_det, Phi_t)
          loss_ve$backward()
          opt_ve$step()
        }
      }

      Phi_det <- Phi_t$detach()
      fn_m <- function(p) {
        torch::with_no_grad({
          as.numeric(neg_elbo(tt(unname(as.numeric(p))), Phi_det)$item())
        })
      }
      gr_m <- function(p) {
        p_t <- tt(unname(as.numeric(p)))$requires_grad_(TRUE)
        val <- neg_elbo(p_t, Phi_det)
        as.numeric(torch::autograd_grad(val, p_t)[[1L]]$to(device = "cpu"))
      }
      opt_m <- stats::nlminb(par_cur, fn_m, gr_m, lower = lower, upper = upper,
        control = list(iter.max = m_steps, eval.max = 2L * m_steps))
      par_new <- unname(as.numeric(opt_m$par))
      elbo_new <- -opt_m$objective
      elbo_trace <- c(elbo_trace, elbo_new)

      if (it >= 3L &&
          is.finite(elbo_prev) &&
          abs(elbo_new - elbo_prev) / (1 + abs(elbo_prev)) < max(tol, 1e-5) &&
          max(abs(par_new - par_cur)) < 1e-4) {
        par_cur <- par_new
        conv <- 0L
        break
      }
      par_cur <- par_new
      elbo_prev <- elbo_new
    }
    Phi_cur <- as.matrix(Phi_t$detach()$to(device = "cpu"))
  }

  if (conv != 0L) {
    warning(sprintf("jaba_gva: %s optimizer did not converge within %d iterations (max_grad = %.3g)",
      opt_used, max_iter, gmax), call. = FALSE)
  }

  # Schur 補數 SE（LRVB = 剖面資訊 P = A - sum_i C_i^T D_i^{-1} C_i）與包絡定理三明治 SE（對齊 book_va 第 12 章）
  par_hat <- stats::setNames(par_cur, names(prog$par))
  Phi_hat_t <- tt(Phi_cur)
  vcov_mat <- matrix(NA_real_, d, d)
  missing_info_max <- NA_real_
  se_type <- "conditional"
  cached_unit_scores <- NULL
  compute_env_scores <- function(p_num = par_cur) {
    p_t_sc <- tt(unname(as.numeric(p_num)))$requires_grad_(TRUE)
    elbo_u <- unit_elbo_fn(p_t_sc, Phi_hat_t)
    nu_sc <- as.integer(elbo_u$numel())
    S_u <- matrix(0, nrow = nu_sc, ncol = d)
    for (ii in seq_len(nu_sc)) {
      gi <- torch::autograd_grad(elbo_u[ii], p_t_sc, retain_graph = (ii < nu_sc), allow_unused = TRUE)[[1L]]
      if (!is.null(gi) && !torch::is_undefined_tensor(gi)) {
        S_u[ii, ] <- as.numeric(gi$detach()$to(device = "cpu"))
      }
    }
    colnames(S_u) <- make.unique(names(par_hat), sep = "_")
    S_u
  }
  if (is_grouped && se_req != "conditional") {
    if (is.null(dr_last)) {
      dr_last <- arrow_derivs(par_cur, Phi_cur, hessian = TRUE)
      gmax <- max(abs(c(dr_last$g_psi, dr_last$g_Phi)))
    }
    st0 <- arrow_solve(dr_last, 0)
    if (!is.null(st0)) {
      P <- 0.5 * (st0$schur + t(st0$schur))
      ev <- eigen(P, symmetric = TRUE, only.values = TRUE)$values
      if (all(is.finite(ev)) && min(ev) > 1e-8 * max(ev)) {
        P_inv <- tryCatch(solve(P), error = function(e) NULL)
        if (!is.null(P_inv)) {
          Hpp <- 0.5 * (st0$A + t(st0$A))
          mf <- tryCatch(
            max(Re(eigen(solve(Hpp, Hpp - P), only.values = TRUE)$values)),
            error = function(e) NA_real_
          )
          if (is.finite(mf)) missing_info_max <- mf
          if (identical(se_req, "sandwich")) {
            cached_unit_scores <- compute_env_scores(par_cur)
            meat <- crossprod(cached_unit_scores)
            vcov_mat <- P_inv %*% meat %*% P_inv
            vcov_mat <- 0.5 * (vcov_mat + t(vcov_mat))
            se_type <- "sandwich"
          } else {
            vcov_mat <- P_inv
            se_type <- "schur"
          }
        }
      }
    }
  }
  if (all(is.na(vcov_mat))) {
    if (!identical(se_req, "conditional")) {
      warning("jaba_gva: Schur-complement profile information is unavailable or not positive definite; falling back to conditional SEs (Phi fixed), which underestimate parameter uncertainty",
        call. = FALSE)
    }
    Phi_det <- tt(Phi_cur)
    gr_m_final <- function(p) {
      p_t <- tt(unname(as.numeric(p)))$requires_grad_(TRUE)
      val <- neg_elbo(p_t, Phi_det)
      as.numeric(torch::autograd_grad(val, p_t)[[1L]]$to(device = "cpu"))
    }
    H <- lumos_fd_hessian_central(gr_m_final, par_hat)
    H_sym <- 0.5 * (H + t(H))
    vcov_mat <- tryCatch(solve(H_sym), error = function(e) matrix(NA_real_, d, d))
  }
  dimnames(vcov_mat) <- list(names(par_hat), names(par_hat))
  dv <- diag(vcov_mat)
  if (any(!is.na(dv) & dv <= 0)) {
    warning("jaba_gva: non-positive diagonal entries in `vcov`; setting corresponding SEs to NA", call. = FALSE)
  }
  se <- ifelse(!is.na(dv) & dv > 0, sqrt(dv), NA_real_)

  summary_tab <- data.frame(
    par = names(par_hat),
    mean = as.numeric(par_hat),
    sd = se,
    q025 = as.numeric(par_hat) - stats::qnorm(0.975) * se,
    q500 = as.numeric(par_hat),
    q975 = as.numeric(par_hat) + stats::qnorm(0.975) * se,
    stringsAsFactors = FALSE
  )

  up_end <- torch::with_no_grad(unpack_phi(Phi_hat_t))
  mu_mat <- as.matrix(up_end$m$to(device = "cpu"))
  if (!use_full) {
    sd_mat <- as.matrix(up_end$sd$to(device = "cpu"))
    cov_arr <- NULL
  } else {
    Sigma_det <- torch::torch_matmul(up_end$L, up_end$L$transpose(2L, 3L))
    cov_arr <- as.array(Sigma_det$to(device = "cpu"))
    sd_mat <- sqrt(as.matrix(torch::torch_diagonal(Sigma_det, dim1 = 2L, dim2 = 3L)$to(device = "cpu")))
  }

  # 附加包絡定理逐單位剖面分數評估器 unit_score_fn 與變分重要性抽樣（IS）邊際對數概似 unit_ll_t
  # 解決 (1) |> laplace() 宣告在 GVA 下誤落入 torch_outer_obj 的 bug，與 (2) d_u > 2 時 7^d_u 格點爆炸問題！
  unit_score_fn <- if (is_grouped) {
    function(p_t) unit_elbo_fn(p_t, Phi_hat_t)
  } else {
    NULL
  }
  # 對 u^{(s)} = m_i + L_i eps_s，log q(u^{(s)}) = -0.5 * ||eps_s||^2 - sum(log d_ik) - 0.5 * d_u * log(2*pi)
  log_q_su <- -(torch::torch_sum(eps_all_t * eps_all_t, dim = 3L) * ts(0.5)) -
    torch::torch_sum(up_end$log_d, dim = 2L)$unsqueeze(1L) -
    ts(0.5 * d_u * log(2 * pi))
  log_w_su <- torch::torch_log(w_all_t)$unsqueeze(2L)
  unit_ll_is_fn <- if (is_grouped) {
    function(p_t) {
      oe <- eval_outer_env(p_t)
      lp_su <- eval_s_unit_mat(oe$base_env, up_end)
      # rule == "gh" 時 w_all_t 已含標準常態密度 phi(eps_s)，故 log p(y_i, u^{(s)}) - log q = lp_su - (-sum(log_d) + log phi(eps_s))
      # 統一公式：log_ratio_su = lp_su - log_q_su，對 "mc" 用 log(1/S) + log_ratio_su，對 "gh" 用 log(w_gh) - log phi(eps_s) + lp_su + sum(log_d)
      if (rule_used == "gh") {
        log_phi_s <- -(torch::torch_sum(eps_all_t * eps_all_t, dim = 3L) * ts(0.5)) - ts(0.5 * d_u * log(2 * pi))
        terms <- log_w_su - log_phi_s + lp_su + torch::torch_sum(up_end$log_d, dim = 2L)$unsqueeze(1L)
        torch::torch_logsumexp(terms, dim = 1L)
      } else {
        torch::torch_logsumexp(log_w_su + lp_su - log_q_su, dim = 1L)
      }
    }
  } else {
    NULL
  }

  is_gap <- if (is_grouped) {
    torch::with_no_grad({
      ll_is_hat <- as.numeric(torch::torch_sum(unit_ll_is_fn(tt(par_cur)))$item())
      oe_hat <- as.numeric(eval_outer_env(tt(par_cur))$outer_ll$item())
      (ll_is_hat + oe_hat) - utils::tail(elbo_trace, 1L)
    })
  } else {
    NA_real_
  }

  elbo_final <- utils::tail(elbo_trace, 1L)
  elapsed <- proc.time()[["elapsed"]] - t0

  structure(list(
    method = "gva",
    par = par_hat,
    nll = -elbo_final,
    elbo = elbo_final,
    elbo_trace = elbo_trace,
    max_grad = gmax,
    convergence = conv,
    summary = summary_tab,
    vcov = vcov_mat,
    quad = NULL,
    log_normconst = NA_real_,
    variational = list(
      mean = mu_mat,
      sd = sd_mat,
      cov = cov_arr,
      cov_type = if (use_full) "full" else "diag",
      rule = rule_used,
      optimizer = opt_used,
      se_type = se_type,
      missing_info_max = missing_info_max,
      elbo_is_gap = is_gap,
      n_samples = if (identical(rule_used, "gvaq")) length(gh1d_gvaq$nodes) else S,
      gvaq_rules = if (identical(rule_used, "gvaq")) as.list(gvaq_plan$rule_summary) else NULL
    ),
    report = c(prog$par_list(par_hat), list(latent_mean = mu_mat, latent_sd = sd_mat)),
    objective = if (is_grouped) {
      list(
        par = par_hat,
        scores = function(p = par_hat) {
          if (!is.null(cached_unit_scores) && max(abs(as.numeric(p) - par_cur)) < 1e-12) {
            return(cached_unit_scores)
          }
          compute_env_scores(p)
        },
        env = list(program = prog, unit_ll_t = unit_ll_is_fn)
      )
    } else {
      NULL
    },
    unit_ll_t = unit_ll_is_fn,
    unit_score_fn = unit_score_fn,
    program = prog,
    elapsed = elapsed
  ), class = "jaba_torch_fit")
}

#' @rdname jaba_gva
#' @export
jaba_gvem <- jaba_gva
