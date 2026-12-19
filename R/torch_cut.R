# 純 torch 兩階段模組化推論（|> cut()：兩階段 ML/MAP + 修正/三明治/Mancl-DeRouen SE、確定性 ELGM Cut、回饋檢驗與 SMI 橋接）
# 重用 cut_modules() 與 cut_data1() 拆分模組，階段一／二／聯合 Hessian 全程使用純 torch（無 RTMB）。

# 建立單次預編譯的階段二快速求解器：避免在確定性節點或蒙地卡羅抽樣迴圈中重複執行 jaba_check / dsl_translate / ir_compile！
build_fast_stage2_solver <- function(m2_dsl, data_base, psi_vals0, inits2, bayes, points, adaptive, lower, upper, control,
                                     coords = NULL, inference = NULL) {
  nlminb_known <- c("eval.max", "iter.max", "trace", "abs.tol", "rel.tol", "x.tol", "xf.tol", "step.min",
    "step.max", "sing.tol", "scale.init", "diff.g")
  control <- (control %||% list())[intersect(names(control %||% list()), nlminb_known)]
  chk2 <- jaba_check(m2_dsl, c(data_base, psi_vals0), inits = inits2, coords = coords, inference = inference)
  comp_base <- chk2$compiled
  psi_nms <- names(psi_vals0)

  fallback_told <- FALSE # 每個 stage-2 求解器只說一次退回
  build_node <- function(psi_vals_g) {
    comp_g <- comp_base
    comp_g$ir$inputs[psi_nms] <- psi_vals_g[psi_nms]
    for (vn in psi_nms) {
      if (vn %in% names(comp_g$ir$values)) {
        comp_g$ir$values[[vn]][] <- as.numeric(psi_vals_g[[vn]])
      }
      if (vn %in% names(comp_g$data_used)) {
        comp_g$data_used[[vn]] <- psi_vals_g[[vn]]
      }
      if (vn %in% names(comp_g$dat_all)) {
        comp_g$dat_all[[vn]] <- psi_vals_g[[vn]]
      }
    }
    prog_g <- jaba_torch_program(m2_dsl, c(data_base, psi_vals_g), inits = inits2, bayes = bayes, compiled = comp_g,
      coords = coords, inference = inference)
    lay_g <- prog_g$meta$ir$layer$vars
    obj_g <- if (length(lay_g$random) > 0L && length(lay_g$sr) > 0L) {
      q_in <- torch_quad_obj(prog_g, points = points, adaptive = adaptive, he_mode = "none", allow_random = TRUE)
      torch_laplace_prog_obj(prog_g, he_mode = "none", eval_joint_fn = q_in$eval_joint_fn, refresh_inner_fn = q_in$refresh_centers)
    } else if (length(lay_g$sr) > 0L) {
      torch_quad_obj(prog_g, points = points, adaptive = adaptive, he_mode = "auto")
    } else if (length(lay_g$marginalize) > 0L) {
      torch_enum_obj(prog_g, he_mode = "auto")
    } else if (length(lay_g$random) > 0L) {
      fast_l <- torch_fast_laplace_obj(prog_g)
      if (!is.null(fast_l)) fast_l else {
        if (!isTRUE(fallback_told)) fast_fallback_notice(prog_g)
        fallback_told <<- TRUE
        torch_laplace_prog_obj(prog_g, he_mode = "none")
      }
    } else {
      torch_outer_obj(prog_g, he_mode = "auto")
    }

    d2 <- length(obj_g$par)
    tr_plan2 <- prog_g$meta$ir$layer$transform %||% list()
    is_tr2 <- vapply(names(obj_g$par), \(nm) (tr_plan2[[nm]]$kind %||% "identity") != "identity", logical(1))
    lo2 <- if (is.null(lower)) ifelse(is_tr2, -15, obj_g$lower %||% rep(-Inf, d2)) else lower
    hi2 <- if (is.null(upper)) ifelse(is_tr2, 15, obj_g$upper %||% rep(Inf, d2)) else upper
    list(prog = prog_g, obj = obj_g, lower = lo2, upper = hi2,
      has_latent = length(lay_g$random) > 0L || length(lay_g$sr) > 0L || length(lay_g$marginalize) > 0L)
  }

  solve_node <- function(psi_vals_g, warm_par = NULL) {
    nd <- build_node(psi_vals_g)
    obj_g <- nd$obj
    lo2 <- nd$lower
    hi2 <- nd$upper
    d2 <- length(obj_g$par)
    p_start <- if (!is.null(warm_par) && length(warm_par) == d2 && all(is.finite(warm_par))) {
      pmin(pmax(warm_par, lo2 + 1e-6), hi2 - 1e-6)
    } else {
      obj_g$par
    }

    opt_g <- stats::nlminb(p_start, obj_g$fn, obj_g$gr, lower = lo2, upper = hi2, control = control)
    if (isTRUE(adaptive) && !is.null(obj_g$refresh_centers)) {
      opt_g <- lumos_recentre_loop(opt_g, obj_g$refresh_centers,
        function(p, prev) stats::nlminb(p, obj_g$fn, obj_g$gr, lower = lo2, upper = hi2, control = control), rounds = 50L)
    }
    # 換中心的迴圈和 jaba_fit 一樣最多 50 輪、同一個收斂判準。以前最多 2 輪、不檢查（第七輪）
    settled <- is.null(opt_g$recentre) || isTRUE(opt_g$recentre$settled)
    p_hat <- stats::setNames(opt_g$par, names(obj_g$par))
    H_g <- if (!is.null(obj_g$he)) obj_g$he(p_hat) else lumos_fd_hessian_central(obj_g$gr, p_hat)
    H_g <- 0.5 * (H_g + t(H_g))
    ev_g <- tryCatch(eigen(H_g, symmetric = TRUE), error = function(e) NULL)
    ok_pd <- !is.null(ev_g) && lumos_hess_pd(ev_g$values)
    if (ok_pd) {
      V_g <- solve(H_g)
      log_det_H <- sum(log(ev_g$values))
      log_ml_g <- -opt_g$objective + 0.5 * d2 * log(2 * pi) - 0.5 * log_det_H
    } else if (!is.null(ev_g) && all(is.finite(ev_g$values))) {
      ev_safe <- pmax(ev_g$values, 1e-6)
      V_g <- ev_g$vectors %*% diag(1 / ev_safe, d2) %*% t(ev_g$vectors)
      log_ml_g <- -opt_g$objective + 0.5 * d2 * log(2 * pi) - 0.5 * sum(log(ev_safe))
    } else {
      V_g <- matrix(NA_real_, d2, d2)
      log_ml_g <- NA_real_
    }
    sd_g <- ifelse(!is.na(diag(V_g)) & diag(V_g) > 0, sqrt(diag(V_g)), NA_real_)
    list(
      ok = is.finite(opt_g$objective) && all(is.finite(p_hat)) && all(is.finite(sd_g)),
      par = p_hat,
      sd = sd_g,
      vcov = V_g,
      log_ml = log_ml_g,
      convergence = opt_g$convergence,
      settled = settled,
      rounds = opt_g$recentre$rounds %||% 0L
    )
  }
  attr(solve_node, "build_node") <- build_node
  solve_node
}

# Cut 與完整模式（不加 cut）的回饋比較表。第十輪 D3（plans/science/d3_stage1_analyse.R、results_D3_stage1.md）：
#   z = (mean_cut - mean_full) / sqrt(max(sd_cut^2 - sd_full^2, 1e-12))，用 $summary 的平均與 SD。
#   沒有衝突時 cut 的後驗較寬，兩個平均之差的變異約是 sd_cut^2 - sd_full^2（Hausman 型）。
#   sd_cut / sd_full < 1.001 時分母只是數值雜訊（D3 的 beta 約 1.0002），z 給 NA 並在 note 說明。
#   旗標：用到的 m 個參數裡 max |z| > qnorm(1 - alpha / (2 m))（Bonferroni，雙尾），alpha 預設 0.05，
#   options(jaba.torch.cut_feedback_alpha = ) 可改（D3 第二階段還在跑，門檻先留成可調）。
#   cut 參數本身（psi）的列用第一步的摘要（stage1$summary）：衝突偏的就是它（D3 第一階段 n = 50 誤報率 0.057，
#   n = 200 是 0.033，δ = 0.6 時檢定力 1.00）。舊的 0.2 SD 規則（std_shift）拿掉：沒有衝突時誤報 0.717。
cut_feedback_table <- function(sum_cut, sum_full, sum_stage1 = NULL, psi = character()) {
  pick <- function(sm, keep = NULL) {
    if (is.null(sm) || nrow(sm) == 0L) return(NULL)
    if (!is.null(keep)) sm <- sm[sub("\\[.*$", "", as.character(sm$par)) %in% keep, , drop = FALSE]
    if (nrow(sm) == 0L) return(NULL)
    data.frame(key = make.unique(as.character(sm$par), sep = "_"), mean = sm$mean, sd = sm$sd,
      stringsAsFactors = FALSE)
  }
  cut_rows <- rbind(pick(sum_stage1, psi), pick(sum_cut))
  if (is.null(cut_rows)) return(NULL)
  cut_rows <- cut_rows[!duplicated(cut_rows$key), , drop = FALSE]
  full_rows <- pick(sum_full)
  if (is.null(full_rows)) return(NULL)
  common <- intersect(cut_rows$key, full_rows$key)
  if (length(common) == 0L) return(NULL)
  a <- cut_rows[match(common, cut_rows$key), ]
  b <- full_rows[match(common, full_rows$key), ]
  ratio <- a$sd / b$sd
  z <- (a$mean - b$mean) / sqrt(pmax(a$sd^2 - b$sd^2, 1e-12))
  use <- is.finite(ratio) & ratio >= 1.001 & is.finite(z)
  note <- ifelse(use, "", "sd_cut / sd_full < 1.001: z not used")
  z[!use] <- NA_real_
  alpha <- getOption("jaba.torch.cut_feedback_alpha", 0.05)
  m <- sum(use)
  crit <- if (m > 0L) stats::qnorm(1 - alpha / (2 * m)) else NA_real_
  st1_picked <- pick(sum_stage1, psi)
  st1_keys <- if (is.null(st1_picked)) character(0) else st1_picked$key
  tab <- data.frame(
    par = common,
    source = ifelse(common %in% st1_keys, "stage 1", "stage 2"),
    mean_cut = a$mean,
    sd_cut = a$sd,
    mean_full = b$mean,
    sd_full = b$sd,
    diff = a$mean - b$mean,
    sd_ratio = ratio,
    z = z,
    note = note,
    stringsAsFactors = FALSE
  )
  attr(tab, "test") <- list(alpha = alpha, m = m, crit = crit,
    max_abs_z = if (m > 0L) max(abs(z[use])) else NA_real_,
    flag = m > 0L && max(abs(z[use])) > crit)
  tab
}

#' Fit a jaba model containing `cut()` using pure torch
#'
#' Supports two-step ML/MAP with Murphy-Topel (`"corrected"`), stacked M-estimator
#' (`"sandwich"`), and leverage-adjusted Mancl-DeRouen (`"md"`, plus `"auto"`)
#' standard errors, as well as Bayesian Cut posteriors via deterministic ELGM
#' quadrature synthesis (`cut(mode = "deterministic")`, ready for zero-refit
#' [jaba_smi()] paths) or Stage-1 Monte Carlo posterior propagation (`cut(mode = "draws")`).
#'
#' @details The two-step sandwich SE uses per-unit scores of both steps. With `method = "map"` the priors
#'   enter the Hessians but not the per-unit scores, a small approximation that vanishes as the number of
#'   units grows. With a discrete (latent class) measurement module, `fit$modular$entropy_r2` reports the
#'   stage-1 classification quality and a warning is given below 0.6.
#' @param model A `jaba_dsl` blueprint with `|> cut()`.
#' @param data Named list or data.frame of data.
#' @param method One of `"elgm"` (Bayesian cut posterior), `"map"`, `"ml"`, or `"gva"` (`"gvem"`).
#' @param inits Optional named list of starting values.
#' @param k,grid,points,adaptive,lower,upper,control Forwarded to [jaba_fit()].
#' @param n_draws Default number of Stage-1 posterior draws when `mode = "draws"`. Overridden by `cut(draws = ...)`. Default `20L`.
#' @param seed Default random seed for Stage-1 draws. Overridden by `cut(seed = ...)`. Default `1L`.
#' @param mode Optional override for Bayesian cut mode: `"auto"` (deterministic ELGM when `d1 <= 8` and `draws` was not explicitly requested, else `"mc"`), `"deterministic"`, `"mc"`, or `"draws"`.
#' @param coords Optional named list of coordinate vectors (DSL v2).
#' @param inference Optional named list overriding latent-variable inference strategies (DSL v2).
#' @param ... Extra arguments forwarded to [jaba_fit()].
#' @return An object of class `c("jaba_torch_cut", "jaba_torch_fit")`.
#' @export
jaba_torch_cut <- function(model, data, method = c("elgm", "mala", "map", "ml", "gva", "gvem"),
                           inits = list(), k = NULL, grid = c("sparse", "product", "mala"),
                           points = NULL, adaptive = TRUE, lower = NULL, upper = NULL,
                           control = list(iter.max = 1000L, eval.max = 2000L),
                           n_draws = 20L, seed = 1L,
                           mode = c("auto", "deterministic", "mc", "draws"),
                           coords = NULL, inference = NULL, ...) {
  method <- match.arg(method)
  if (identical(method, "mala")) {
    method <- "elgm"
    grid <- "mala"
  }
  grid <- match.arg(grid)
  n_draws_missing <- missing(n_draws)
  seed_missing <- missing(seed)
  mode_arg_missing <- missing(mode)
  mode_arg <- match.arg(mode)
  t0 <- proc.time()[["elapsed"]]
  if (is.data.frame(data)) data <- as.list(data)

  raw_cut_args <- if (inherits(model, "jaba_dsl") && is.call(model$expr) && identical(model$expr[[1L]], as.name("{"))) {
    unlist(lapply(as.list(model$expr)[-1L], \(s) names(cut_split(s)$cut)), use.names = FALSE)
  } else {
    character(0)
  }
  mods <- cut_modules(model, data)
  psi <- mods$psi
  if (n_draws_missing && ("draws" %in% raw_cut_args) && !is.null(mods$draws)) {
    n_draws <- as.integer(mods$draws)
  }
  if (seed_missing && ("seed" %in% raw_cut_args) && !is.null(mods$seed)) {
    seed <- as.integer(mods$seed)
  }
  do_feedback <- isTRUE(mods$feedback)

  has_explicit_draws <- (!n_draws_missing) || ("draws" %in% raw_cut_args)
  cut_mode <- if (!mode_arg_missing && mode_arg != "auto") {
    if (mode_arg == "mc") "draws" else mode_arg
  } else if (("mode" %in% raw_cut_args) && !is.null(mods$mode)) {
    if (mods$mode == "mc") "draws" else mods$mode
  } else if (has_explicit_draws) {
    "draws"
  } else {
    "auto"
  }

  start_of <- function(m) {
    nm <- all.vars(m$expr)
    st <- inits[intersect(names(inits), nm)]
    for (v in grep("^cut_(sd|scale)_", nm, value = TRUE)) st[[v]] <- st[[v]] %||% 1
    for (v in grep("^cut_loc_", nm, value = TRUE)) st[[v]] <- st[[v]] %||% 0
    st
  }

  inf_of <- function(m) {
    if (is.null(inference) || !is.list(inference)) return(inference)
    keep <- intersect(names(inference), all.vars(m$expr))
    if (length(keep) > 0L) inference[keep] else NULL
  }

  # 萃取階段一參數值（包含 |> tie() 經確定性步驟重建出的目標陣列，例如 b <- b_free[...]）
  extract_psi_vals <- function(prog1, par_vec, psi_nms) {
    pl <- prog1$par_list(par_vec)
    miss <- setdiff(psi_nms, names(pl))
    if (length(miss) == 0L) return(pl[psi_nms])
    ir1 <- prog1$meta$ir
    sp_parent <- prog1$meta$static_parent %||% list2env(prog1$meta$static_env, parent = prog1$meta$math_env %||% torch_prog_math_env())
    dists1 <- prog1$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))
    torch::with_no_grad({
      up <- prog1$unpack(tt(unname(as.numeric(par_vec))))
      env1 <- new.env(parent = sp_parent)
      for (v in names(up$ph)) {
        dims <- ir1$vars[[v]]$dims %||% length(ir1$values[[v]])
        env1[[v]] <- jtp_arr(up$ph[[v]], dims)
      }
      lat_dep1 <- unique(c(ir1$layer$vars$sr, ir1$layer$vars$random, ir1$layer$vars$marginalize))
      for (k in ir1$order) {
        dk <- ir1$decls[[k]]
        if (!identical(dk$type, "determ")) next
        if (any(all.vars(dk$rhs) %in% lat_dep1)) {
          lat_dep1 <- unique(c(lat_dep1, dk$target))
          next
        }
        sp_d <- torch_prog_compile_decl(dk, ir1, k, rep(FALSE, jaba.ir::ir_n_rows(ir1)), rep(TRUE, jaba.ir::ir_n_rows(ir1)))
        if (!is.null(sp_d)) torch_prog_eval_step(sp_d, env1, dists1, ir1)
      }
      out <- vector("list", length(psi_nms))
      names(out) <- psi_nms
      for (nm in psi_nms) {
        if (nm %in% names(pl)) {
          out[[nm]] <- pl[[nm]]
        } else if (exists(nm, envir = env1, inherits = FALSE)) {
          val_t <- as_jtp_t(get(nm, envir = env1, inherits = FALSE))$to(device = "cpu")
          dims_nm <- ir1$vars[[nm]]$dims
          raw_v <- as.numeric(val_t)
          out[[nm]] <- if (length(dims_nm) > 1L) array(raw_v, dim = dims_nm) else raw_v
        }
      }
      out
    })
  }

  # 若為 method == "elgm" 且可能採確定性 ELGM Cut，先在階段一檢查維度並直接執行真實 ELGM！
  use_det_elgm <- FALSE
  if (method == "elgm" && !identical(grid, "mala")) {
    if (cut_mode == "deterministic") {
      use_det_elgm <- TRUE
    } else if (cut_mode == "auto") {
      obj1_peek <- as_objective(mods$m1, cut_data1(mods, data), inits = start_of(mods$m1),
        bayes = TRUE, points = points, adaptive = adaptive, he_mode = "none",
        coords = coords, inference = inf_of(mods$m1))
      use_det_elgm <- length(obj1_peek$par) <= 8L &&
        requireNamespace("aghq", quietly = TRUE) &&
        requireNamespace("mvQuad", quietly = TRUE)
    }
  }

  m1_method <- if (method == "elgm") (if (use_det_elgm || identical(grid, "mala")) "elgm" else "map") else method
  fit1 <- jaba_fit(mods$m1, cut_data1(mods, data), method = m1_method,
    inits = start_of(mods$m1), k = k, grid = grid, points = points,
    adaptive = adaptive, lower = lower, upper = upper, control = control,
    coords = coords, inference = inf_of(mods$m1), ...)

  # 階段一點估計（ELGM 用後驗平均映射，其餘用眾數報告值；支援 |> tie() 目標陣列重建）
  prog1 <- fit1$objective$env$program
  ties1 <- prog1$meta$tr$tie %||% list()
  alias1 <- prog1$meta$tr$cut$alias %||% list()
  psi_fb <- unique(c(
    psi,
    unlist(lapply(intersect(psi, names(ties1)), \(v) ties1[[v]]$free_var), use.names = FALSE),
    unlist(alias1[intersect(psi, names(alias1))], use.names = FALSE),
    paste0(psi, "_cpc")
  ))
  par1_est <- if (identical(m1_method, "elgm") && !is.null(fit1$summary$mean) && all(is.finite(fit1$summary$mean))) {
    fit1$summary$mean
  } else {
    fit1$par
  }
  vals1 <- extract_psi_vals(prog1, par1_est, psi)

  data2 <- c(data, vals1)
  m2_method <- if (method == "elgm") "map" else method
  fit2 <- jaba_fit(mods$m2, data2, method = m2_method,
    inits = start_of(mods$m2), k = k, grid = grid, points = points,
    adaptive = adaptive, lower = lower, upper = upper, control = control,
    coords = coords, inference = inf_of(mods$m2), ...)
  # 第一步的邊界旗標（不正定、條件數大於 1e8、中心沒收斂等）也要出現在回傳的 fit 上（第八輪）
  if (isTRUE(fit1$boundary_flag) && nzchar(fit1$boundary_reason %||% "")) {
    fit2$boundary_flag <- TRUE
    fit2$boundary_reason <- paste(c(if (nzchar(fit2$boundary_reason %||% "")) fit2$boundary_reason,
      paste0("stage 1: ", fit1$boundary_reason)), collapse = "; ")
  }
  cov_naive <- fit2$vcov
  dn2 <- list(names(fit2$par), names(fit2$par))
  if (is.null(dimnames(cov_naive))) dimnames(cov_naive) <- dn2
  fit2$vcov <- cov_naive

  se_req <- mods$se %||% "corrected"
  se_used <- if (identical(se_req, "naive")) "naive" else se_req
  cov_corrected <- NULL
  H21 <- NULL
  max_leverage <- NA_real_
  bayes_cut_info <- NULL
  feedback_info <- NULL

  make_var_keys <- function(nms) {
    ave_seq <- stats::ave(seq_along(nms), nms, FUN = seq_along)
    paste0(nms, "#", ave_seq)
  }

  if (method %in% c("ml", "map") && se_used != "naive") {
    obj_joint <- as_objective(mods$joint, data, inits = start_of(mods$joint),
      bayes = (method != "ml"), points = points, adaptive = adaptive, he_mode = "none",
      coords = coords, inference = inf_of(mods$joint))
    jn <- names(obj_joint$par)
    n1 <- names(fit1$par)
    n2 <- names(fit2$par)
    # 若 psi 含 |> tie()，自由參數名稱會是 <psi>_free（存在於 fit1$par 而非 fit2$par）
    psi_pars <- intersect(unique(c(psi, setdiff(n1, n2))), unique(jn))
    par_joint <- numeric(length(jn))
    names(par_joint) <- jn
    for (v in unique(jn)) {
      src <- if (v %in% psi_pars) fit1$par[n1 == v] else fit2$par[n2 == v]
      if (length(src) != sum(jn == v)) {
        stop(sprintf("jaba_torch_cut: `%s` has %d elements in joint model vs %d in module fit",
          v, sum(jn == v), length(src)), call. = FALSE)
      }
      par_joint[jn == v] <- src
    }
    H <- lumos_fd_hessian_central(obj_joint$gr, par_joint)
    H_sym <- 0.5 * (H + t(H))

    k_joint <- make_var_keys(jn)
    k_m1_psi <- make_var_keys(n1)[n1 %in% psi_pars]
    k_m2 <- make_var_keys(n2)
    i_psi <- match(k_m1_psi, k_joint)
    i_beta <- match(k_m2, k_joint)
    if (anyNA(i_psi) || anyNA(i_beta)) {
      stop("jaba_torch_cut: failed to align joint Hessian parameter indices with Stage-1/Stage-2 parameters",
        call. = FALSE)
    }
    if (length(i_psi) > 0L && length(i_beta) > 0L) {
      H21 <- H_sym[i_beta, i_psi, drop = FALSE]
      V2 <- cov_naive
      idx_1 <- which(n1 %in% psi_pars)
      S11 <- fit1$vcov[idx_1, idx_1, drop = FALSE]

      did_sand <- FALSE
      if (se_used %in% c("sandwich", "md", "auto") &&
          !is.null(tryCatch(torch_fit_unit_ll_fn(fit1, for_score = TRUE), error = function(e) NULL)) &&
          !is.null(tryCatch(torch_fit_unit_ll_fn(fit2, for_score = TRUE), error = function(e) NULL))) {
        # ψ̂ 的影響函數要用第一步全部參數的分數乘完整的 H1⁻¹ 再取 ψ 的欄（模組 1 有 ψ 以外的參數時，例如
        # cut_pi_、cut_sd_，只用 ψ 的分數乘 ψ 的子矩陣是錯的）：IF_ψ,i = (H1⁻¹ S1_i)_ψ
        S1_all <- tryCatch(jaba_scores(fit1), error = function(e) NULL)
        S1_u <- if (is.null(S1_all) || ncol(S1_all) != nrow(fit1$vcov)) NULL else S1_all %*% fit1$vcov[, idx_1, drop = FALSE]
        S2_u <- tryCatch(jaba_scores(fit2), error = function(e) NULL)
        if (!is.null(S1_u) && !is.null(S2_u) && nrow(S1_u) == nrow(S2_u) && nrow(S2_u) >= 3L) {
          n_cl <- nrow(S2_u)
          d2_p <- ncol(S2_u)
          # 單位槓桿近似 h_i = min(0.99, rowSums((S2_u %*% V2) * S2_u) / max(1, d2_p))（Mancl & DeRouen 2001 叢集分數槓桿）
          lev_i <- pmax(0, rowSums((S2_u %*% V2) * S2_u) / max(1L, d2_p))
          max_leverage <- max(lev_i)
          auto_pick <- if (n_cl >= 100L) {
            "sandwich"
          } else if (n_cl >= 20L && is.finite(max_leverage) && max_leverage <= 0.75) {
            "md"
          } else {
            "corrected"
          }
          eff_mode <- if (identical(se_used, "auto")) auto_pick else se_used
          if (eff_mode %in% c("sandwich", "md")) {
            psi1_i <- S1_u
            psi2_i <- (S2_u - psi1_i %*% t(H21)) %*% V2
            if (identical(eff_mode, "md")) {
              # Mancl & DeRouen (2001) (1 - h_i)^{-1} 槓桿放大修正（上限 h_i <= 0.75 防爆）
              adj_w <- 1 / pmax(1 - pmin(lev_i, 0.75), 0.25)
              psi2_adj <- psi2_i * adj_w
              cov_corrected <- crossprod(psi2_adj)
              se_used <- "md"
            } else {
              cov_corrected <- crossprod(psi2_i)
              se_used <- "sandwich"
            }
            did_sand <- TRUE
          }
        }
      }
      if (!did_sand) {
        if (!se_req %in% c("naive", "corrected", "auto")) {
          warning(sprintf("jaba_torch_cut: unit scores unavailable or misaligned for `se = \"%s\"`; using Murphy-Topel `\"corrected\"` SE",
            se_req), call. = FALSE)
        }
        se_used <- "corrected"
        A <- V2 %*% H21
        cov_corrected <- V2 + A %*% S11 %*% t(A)
      }
      dimnames(cov_corrected) <- dimnames(V2)
      if (any(!is.finite(diag(cov_corrected)))) {
        warning(sprintf(paste0("jaba_torch_cut: some two-step SEs (`se = \"%s\"`) are NA because the stage-1 ",
          "covariance is not available (stage-1 Hessian not positive definite?); they are not replaced by naive SEs"),
          se_used), call. = FALSE)
      }
      fit2$vcov <- cov_corrected
      dv_c <- diag(cov_corrected)
      se_c <- ifelse(!is.na(dv_c) & dv_c > 0, sqrt(dv_c), NA_real_)
      fit2$summary$sd <- se_c
      fit2$summary$q025 <- as.numeric(fit2$par) - stats::qnorm(0.975) * se_c
      fit2$summary$q975 <- as.numeric(fit2$par) + stats::qnorm(0.975) * se_c
    }
    if (do_feedback) {
      fit_full <- jaba_fit(mods$full, data, method = method, inits = start_of(mods$full),
        points = points, adaptive = adaptive, lower = lower, upper = upper, control = control,
        coords = coords, inference = inf_of(mods$full), ...)
      feedback_info <- list(table = cut_feedback_table(fit2$summary, fit_full$summary, fit1$summary, psi_fb), full = fit_full)
    }
  } else if (method %in% c("ml", "map") && do_feedback) {
    fit_full <- jaba_fit(mods$full, data, method = method, inits = start_of(mods$full),
      points = points, adaptive = adaptive, lower = lower, upper = upper, control = control,
      coords = coords, inference = inf_of(mods$full), ...)
    feedback_info <- list(table = cut_feedback_table(fit2$summary, fit_full$summary, fit1$summary, psi_fb), full = fit_full)
  } else if (method %in% c("gva", "gvem") && se_used != "naive") {
    warning("jaba_torch_cut: two-step cross-Hessian correction is not computed for `method = \"gva\"`; reporting Stage-2 `se = \"naive\"`",
      call. = FALSE)
    se_used <- "naive"
  } else if (method == "elgm" && use_det_elgm && !is.null(fit1$quad$nodesandweights)) {
    # 招牌菜 B+C：純 torch 確定性 ELGM Cut（零蒙地卡羅誤差、非高斯邊際分位數、between_share 拆解、直接支援 jaba_smi()！）
    nw1 <- fit1$quad$nodesandweights
    d1 <- length(fit1$par)
    raw_lnc1 <- fit1$quad$lognormconst
    w1_raw <- nw1$weights * exp(nw1$logpost - raw_lnc1)
    u1_mat <- as.matrix(nw1[, paste0("theta", seq_len(d1)), drop = FALSE])
    id_lo1 <- fit1$objective$lower %||% rep(-Inf, d1)
    id_hi1 <- fit1$objective$upper %||% rep(Inf, d1)
    x1_mat <- if (any(is.finite(id_lo1) | is.finite(id_hi1))) {
      tr_u1 <- outer_transform(id_lo1, id_hi1)
      xm <- t(apply(u1_mat, 1L, tr_u1$to_x))
      if (d1 == 1L) matrix(xm, ncol = 1L) else xm
    } else {
      u1_mat
    }

    m2_vars <- all.vars(mods$m2$expr)
    inits2_warm <- fit2$report[intersect(names(fit2$report), m2_vars)]
    solve_st2 <- build_fast_stage2_solver(
      m2_dsl = mods$m2, data_base = data, psi_vals0 = vals1, inits2 = inits2_warm,
      bayes = TRUE, points = points, adaptive = adaptive, lower = lower, upper = upper, control = control,
      coords = coords, inference = inf_of(mods$m2)
    )

    n_g <- nrow(x1_mat)
    par_names2 <- make.unique(names(fit2$par), sep = "_")
    d2 <- length(par_names2)
    psi_flat_list <- vector("list", n_g)
    psi_vals_list <- vector("list", n_g)
    st2_list <- vector("list", n_g)
    ok_g <- logical(n_g)
    warm_p <- as.numeric(fit2$par)

    # 第一步權重在 double 裡是 0 的節點（例如 CCD 點落在後驗很遠的地方）對結果沒有貢獻，不解第二步，
    # 也不算失敗。其餘節點第二步失敗才警告（第七輪）
    w_pos <- is.finite(w1_raw) & abs(w1_raw) > 0
    st2_memo <- list()
    for (g in seq_len(n_g)) {
      th1_g <- stats::setNames(as.numeric(x1_mat[g, ]), names(fit1$par))
      v1_g <- extract_psi_vals(prog1, th1_g, psi)
      psi_flat_list[[g]] <- unlist(v1_g)
      psi_vals_list[[g]] <- v1_g
      if (!w_pos[g]) next
      # 第一步若有其他參數，很多節點的 psi 一樣（只差捨入誤差），第二步的解也一樣，只解一次
      key_g <- cut_psi_key(v1_g)
      res_g <- st2_memo[[key_g]] %||% tryCatch(solve_st2(v1_g, warm_par = warm_p),
        error = function(e) list(ok = FALSE, error = conditionMessage(e)))
      st2_memo[[key_g]] <- res_g
      st2_list[[g]] <- res_g
      ok_g[g] <- isTRUE(res_g$ok)
    }
    if (!any(ok_g)) {
      stop("jaba_torch_cut: Stage-2 optimization failed at all Stage-1 ELGM quadrature nodes", call. = FALSE)
    }
    st2_reasons <- cut_stage2_node_check(st2_list[w_pos], ok_g[w_pos], "Stage-1 ELGM quadrature nodes with positive weight")
    if (length(st2_reasons) > 0L) {
      fit2$boundary_flag <- TRUE
      fit2$boundary_reason <- paste(c(if (nzchar(fit2$boundary_reason %||% "")) fit2$boundary_reason, st2_reasons), collapse = "; ")
    }

    w1_ok <- w1_raw[ok_g]
    w1_ok <- w1_ok / sum(w1_ok)
    st2_ok <- st2_list[ok_g]
    n_ok <- length(st2_ok)
    cond_mean <- matrix(0, nrow = n_ok, ncol = d2, dimnames = list(NULL, par_names2))
    cond_sd <- matrix(0, nrow = n_ok, ncol = d2, dimnames = list(NULL, par_names2))
    log_ml_2 <- numeric(n_ok)
    v_within <- matrix(0, nrow = d2, ncol = d2)
    for (gg in seq_len(n_ok)) {
      cond_mean[gg, ] <- as.numeric(st2_ok[[gg]]$par)
      cond_sd[gg, ] <- as.numeric(st2_ok[[gg]]$sd)
      log_ml_2[gg] <- as.numeric(st2_ok[[gg]]$log_ml)
      v_within <- v_within + w1_ok[gg] * st2_ok[[gg]]$vcov
    }

    mix_res <- cut_det_mixture_summary(w1_ok, cond_mean, cond_sd, par_names2)
    mu_c <- mix_res$summary$mean
    mc_diff <- sweep(cond_mean, 2L, mu_c, "-")
    v_between <- crossprod(mc_diff, mc_diff * w1_ok)
    cov_cut <- 0.5 * ((v_within + v_between) + t(v_within + v_between))
    dimnames(cov_cut) <- dimnames(cov_naive)

    fit2$par <- stats::setNames(mu_c, names(fit2$par))
    fit2$vcov <- cov_cut
    fit2$summary$mean <- mu_c
    fit2$summary$sd <- mix_res$summary$sd
    fit2$summary$q025 <- mix_res$summary$q025
    fit2$summary$q500 <- mix_res$summary$q500
    fit2$summary$q975 <- mix_res$summary$q975

    # 原尺度摘要更新
    tr_plan2 <- fit2$objective$env$program$meta$ir$layer$transform %||% list()
    orig_rows <- list()
    for (j in seq_len(d2)) {
      vn <- names(fit2$par)[j]
      ktr <- tr_plan2[[vn]]$kind %||% "identity"
      if (!ktr %in% c("log", "logit")) next
      if (ktr == "log") {
        mu_g <- cond_mean[, j]; s2_g <- cond_sd[, j]^2
        m_o <- sum(w1_ok * exp(mu_g + 0.5 * s2_g))
        v_o <- sum(w1_ok * exp(2 * mu_g + 2 * s2_g)) - m_o^2
        sd_o <- if (is.finite(v_o) && v_o > 0) sqrt(v_o) else NA_real_
        inv_f <- exp
      } else {
        m_o <- stats::plogis(mu_c[j])
        sd_o <- m_o * (1 - m_o) * mix_res$summary$sd[j]
        inv_f <- stats::plogis
      }
      orig_rows[[length(orig_rows) + 1L]] <- data.frame(
        par = par_names2[j], transform = ktr, mean = m_o, sd = sd_o,
        q025 = inv_f(fit2$summary$q025[j]), q500 = inv_f(fit2$summary$q500[j]), q975 = inv_f(fit2$summary$q975[j]),
        stringsAsFactors = FALSE
      )
    }
    fit2$summary_orig <- if (length(orig_rows) > 0L) do.call(rbind, orig_rows) else NULL

    psi_mat <- do.call(rbind, psi_flat_list[ok_g])
    if (is.null(colnames(psi_mat))) colnames(psi_mat) <- paste0("psi", seq_len(ncol(psi_mat)))

    if (do_feedback) {
      fit_full <- jaba_fit(mods$full, data, method = "elgm", inits = start_of(mods$full),
        k = k, grid = grid, points = points, adaptive = adaptive, lower = lower, upper = upper, control = control,
        coords = coords, inference = inf_of(mods$full), ...)
      feedback_info <- list(table = cut_feedback_table(fit2$summary, fit_full$summary, fit1$summary, psi_fb), full = fit_full)
    }

    se_used <- "cut_posterior"
    bayes_cut_info <- list(
      mode = "deterministic",
      n_nodes = n_ok,
      w1 = w1_ok,
      cond_mean = cond_mean,
      cond_sd = cond_sd,
      log_ml_2 = log_ml_2,
      between_share = mix_res$between_share,
      v_within = v_within,
      v_between = v_between
    )
    fit2$modular <- list(
      method = "cut_elgm_deterministic",
      se = se_used,
      psi = psi,
      psi_hat = vals1,
      stage1 = fit1,
      psi_draws = psi_mat,
      psi_nodes = x1_mat[ok_g, , drop = FALSE],
      w1 = w1_ok,
      cond_mean = cond_mean,
      cond_sd = cond_sd,
      log_ml_2 = log_ml_2,
      par_names = par_names2,
      n_nodes = n_ok,
      between_share = mix_res$between_share,
      cov_naive = cov_naive,
      cov_corrected = cov_cut,
      cross_hessian = NULL,
      bayes_cut = bayes_cut_info,
      feedback = feedback_info,
      smi_inputs = list(
        psi_list = psi_vals_list[ok_g],
        build_node = attr(solve_st2, "build_node"),
        warm = warm_p,
        control = control
      )
    )
    fit2$elapsed <- proc.time()[["elapsed"]] - t0
    class(fit2) <- c("jaba_torch_cut", "jaba_torch_fit")
    return(fit2)
  } else if (method == "elgm") {
    # 蒙地卡羅抽樣傳遞（高維 d1 > 8 或使用者顯式要求 cut(draws = ..., mode = "draws")），使用單次預編譯階段二求解器！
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

    d1 <- length(fit1$par)
    st1_mcmc_draws <- if (!is.null(fit1$mcmc) && !is.null(fit1$mcmc$draws_mat)) {
      torch_draws(fit1, S = n_draws, source = "mcmc")
    } else {
      NULL
    }
    L1 <- if (is.null(st1_mcmc_draws)) {
      V1_sym <- 0.5 * (fit1$vcov + t(fit1$vcov)) + 1e-10 * diag(d1)
      t(chol(V1_sym))
    } else {
      NULL
    }
    d2 <- length(fit2$par)
    beta_draws <- matrix(NA_real_, nrow = n_draws, ncol = d2)
    colnames(beta_draws) <- names(fit2$par)
    v_within <- matrix(0, nrow = d2, ncol = d2)

    m2_vars <- all.vars(mods$m2$expr)
    inits2_warm <- fit2$report[intersect(names(fit2$report), m2_vars)]
    solve_st2 <- build_fast_stage2_solver(
      m2_dsl = mods$m2, data_base = data, psi_vals0 = vals1, inits2 = inits2_warm,
      bayes = TRUE, points = points, adaptive = adaptive, lower = lower, upper = upper, control = control,
      coords = coords, inference = inf_of(mods$m2)
    )
    warm_p <- as.numeric(fit2$par)
    ok_r <- logical(n_draws)
    st2_r_list <- vector("list", n_draws)

    for (r in seq_len(n_draws)) {
      draw_r <- if (!is.null(st1_mcmc_draws)) {
        as.numeric(st1_mcmc_draws[r, ])
      } else {
        as.numeric(fit1$par + L1 %*% stats::rnorm(d1))
      }
      names(draw_r) <- names(fit1$par)
      v1_r <- extract_psi_vals(prog1, draw_r, psi)
      res_r <- tryCatch(solve_st2(v1_r, warm_par = warm_p), error = function(e) list(ok = FALSE))
      st2_r_list[[r]] <- res_r
      if (isTRUE(res_r$ok)) {
        beta_draws[r, ] <- as.numeric(res_r$par)
        v_within <- v_within + res_r$vcov
        ok_r[r] <- TRUE
      }
    }
    n_ok_r <- sum(ok_r)
    if (n_ok_r < 2L) {
      stop("jaba_torch_cut: fewer than 2 Stage-1 posterior draws converged in Stage 2", call. = FALSE)
    }
    st2_reasons <- cut_stage2_node_check(st2_r_list, ok_r, "Stage-1 posterior draws")
    if (length(st2_reasons) > 0L) {
      fit2$boundary_flag <- TRUE
      fit2$boundary_reason <- paste(c(if (nzchar(fit2$boundary_reason %||% "")) fit2$boundary_reason, st2_reasons), collapse = "; ")
    }
    beta_draws <- beta_draws[ok_r, , drop = FALSE]
    v_within <- v_within / n_ok_r

    beta_mean <- colMeans(beta_draws)
    v_between <- stats::cov(beta_draws)
    cov_cut <- v_within + v_between
    dimnames(cov_cut) <- dimnames(cov_naive)
    se_cut <- ifelse(!is.na(diag(cov_cut)) & diag(cov_cut) > 0, sqrt(diag(cov_cut)), NA_real_)
    bshare <- ifelse(!is.na(se_cut) & se_cut > 0, pmin(1, pmax(0, diag(v_between) / (se_cut^2))), NA_real_)
    names(bshare) <- make.unique(names(fit2$par), sep = "_")

    fit2$par <- stats::setNames(beta_mean, names(fit2$par))
    fit2$vcov <- cov_cut
    fit2$summary$mean <- as.numeric(beta_mean)
    fit2$summary$sd <- se_cut
    fit2$summary$q025 <- as.numeric(beta_mean) - stats::qnorm(0.975) * se_cut
    fit2$summary$q500 <- as.numeric(beta_mean)
    fit2$summary$q975 <- as.numeric(beta_mean) + stats::qnorm(0.975) * se_cut
    se_used <- "cut_posterior"
    bayes_cut_info <- list(
      mode = "draws",
      n_draws = n_ok_r,
      draws = beta_draws,
      between_share = bshare,
      v_within = v_within,
      v_between = v_between
    )
    if (do_feedback) {
      fit_full <- jaba_fit(mods$full, data, method = "map", inits = start_of(mods$full),
        points = points, adaptive = adaptive, lower = lower, upper = upper, control = control,
        coords = coords, inference = inf_of(mods$full), ...)
      feedback_info <- list(table = cut_feedback_table(fit2$summary, fit_full$summary, fit1$summary, psi_fb), full = fit_full)
    }
  }

  # 離散潛在變項（LCA）：第一步的分類品質。entropy R² 低時，第二步的結論對第一步很敏感（低分離時類別截距的
  # SE 可以是 naive 的 2 到 4 倍，科學組 review_r3b §2）
  entropy_r2 <- NULL
  pc1 <- fit1$report$post_class
  if (is.matrix(pc1) && ncol(pc1) >= 2L && nrow(pc1) >= 1L) {
    entropy_r2 <- 1 - sum(-pc1 * log(pmax(pc1, 1e-300))) / (nrow(pc1) * log(ncol(pc1)))
    if (is.finite(entropy_r2) && entropy_r2 < 0.6) {
      warning(sprintf(paste0("jaba_torch_cut: the measurement module separates the classes poorly (entropy R2 = %.2f < 0.6); ",
        "the second-step results depend strongly on the first step. Report the sandwich SEs (cut(se = \"sandwich\"))"),
        entropy_r2), call. = FALSE)
    }
  }
  fit2$modular <- list(
    method = if (method == "elgm") "bayes_cut" else "two_step",
    entropy_r2 = entropy_r2,
    se = se_used,
    max_leverage = max_leverage,
    psi = psi,
    psi_hat = vals1,
    stage1 = fit1,
    between_share = if (!is.null(bayes_cut_info)) bayes_cut_info$between_share else NULL,
    cov_naive = cov_naive,
    cov_corrected = cov_corrected,
    cross_hessian = H21,
    bayes_cut = bayes_cut_info,
    feedback = feedback_info
  )
  fit2$elapsed <- proc.time()[["elapsed"]] - t0
  class(fit2) <- c("jaba_torch_cut", "jaba_torch_fit")
  fit2
}

#' @export
print.jaba_torch_cut <- function(x, ...) {
  md <- x$modular
  lev_note <- if (isTRUE(is.finite(md$max_leverage) && md$max_leverage > 0.75)) {  # Bayesian cut fits have no max_leverage
    sprintf(", max_leverage = %.2f", md$max_leverage)
  } else {
    ""
  }
  cat(sprintf("jaba_torch_cut (%s, se = %s%s, cut = %s): %.2f s\n",
    md$method, md$se, lev_note, paste(md$psi, collapse = ", "), x$elapsed))
  if (!is.null(md$between_share)) {
    cat("  Stage-1 uncertainty share (between_share):",
      paste(sprintf("%s=%.1f%%", names(md$between_share), 100 * md$between_share), collapse = ", "), "\n")
  }
  ft <- attr(md$feedback$table, "test")
  if (!is.null(ft)) {
    cat(sprintf(paste0("  Feedback check against the full model: max |z| = %.2f over %d parameter%s, critical value %.2f ",
      "(Bonferroni, alpha %.2g)%s; table in $modular$feedback$table\n"), ft$max_abs_z, ft$m, if (ft$m == 1L) "" else "s",
      ft$crit, ft$alpha, if (isTRUE(ft$flag)) ": the cut and full posteriors conflict" else ""))
  }
  NextMethod()
}

# 貝氏 cut 每個第一步節點（或抽樣）的第二步：沒收斂而被丟掉的、換中心沒收斂的，都要說，不悄悄重新加權（第七輪）
cut_stage2_node_check <- function(st2_list, ok, what) {
  n <- length(st2_list)
  n_drop <- sum(!ok)
  n_unsettled <- sum(vapply(st2_list, function(r) isFALSE(r$settled), logical(1)))
  reasons <- character()
  if (n_drop > 0L) {
    warning(sprintf(paste0("jaba_torch_cut: Stage 2 failed at %d of %d %s (non-finite estimate or SE); they are left out ",
      "and the remaining weights are renormalised"), n_drop, n, what), call. = FALSE)
    reasons <- c(reasons, sprintf("stage 2 failed at %d of %d %s", n_drop, n, what))
  }
  if (n_unsettled > 0L) {
    warning(sprintf(paste0("jaba_torch_cut: the adaptive integrate() centres of Stage 2 did not settle after 50 rounds ",
      "at %d of %d %s; those estimates may not be the maximum"), n_unsettled, n, what), call. = FALSE)
    reasons <- c(reasons, "stage-2 integrate() centres did not settle")
  }
  reasons
}

# 節點 psi 的比對鍵：有效位數 12 位，只差捨入誤差的節點視為同一個
cut_psi_key <- function(v) paste(format(signif(unlist(v), 12L), digits = 12L), collapse = ",")
