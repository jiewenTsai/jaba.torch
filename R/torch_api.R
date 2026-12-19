# PyMC 風格唯一介面與 6 道建構期靜態防呆：jaba_check()、as_objective()、jaba_fit()

#' @rawNamespace import(jaba.ir, except = c(jaba))
#' @import lumos
NULL

#' @importFrom jaba.ir jaba_model dsl_set_inference
#' @export
jaba.ir::jaba_model

#' @export
jaba.ir::dsl_set_inference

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

#' Run 6 fail-fast static checks on a jaba_model() + data before fitting
#'
#' @param model A model from [jaba_model()].
#' @param data Named list or data.frame of observed data and sizes.
#' @param inits Optional named list of starting values.
#' @param coords Optional named list of coordinate vectors (DSL v2).
#' @param inference Optional named list overriding latent-variable inference strategies (DSL v2).
#' @return Invisibly, a `jaba_check_result` list.
#' @export
jaba_check <- function(model, data, inits = list(), coords = NULL, inference = NULL) {
  if (!inherits(model, "jaba_dsl")) {
    stop("jaba_check: `model` must be created with jaba_model()", call. = FALSE)
  }
  if (is.data.frame(data)) data <- as.list(data)
  if (!is.list(data)) {
    stop("jaba_check: `data` must be a named list or data.frame", call. = FALSE)
  }
  if (!is.list(inits)) {
    stop("jaba_check: `inits` must be a named list", call. = FALSE)
  }
  if (length(inits) > 0L && (is.null(names(inits)) || any(!nzchar(names(inits))))) {
    stop("jaba_check: every element of `inits` must be named", call. = FALSE)
  }
  user_init_names <- names(inits)

  # 1. 翻譯 + 缺漏／拼字錯誤檢查
  tr <- tryCatch(
    jaba.ir::dsl_translate(model, data, coords = coords, inference = inference),
    error = function(e) {
      msg <- conditionMessage(e)
      # 嘗試對缺漏變數提供拼字建議
      m <- regmatches(msg, regexec("`([^`]+)`", msg))[[1L]]
      # 只在反引號裡是變數名稱、而且不在資料裡時才猜拼字（以前對 `~` 也猜，給出誤導的「did you mean `y`?」，探測 G8）
      if (length(m) >= 2L && length(names(data)) > 0L && identical(make.names(m[2L]), m[2L]) &&
          !m[2L] %in% names(data)) {
        cand <- agrep(m[2L], names(data), max.distance = 0.3, value = TRUE)
        if (length(cand) > 0L) {
          msg <- paste0(msg, sprintf(" (did you mean `%s`?)", cand[1L]))
        }
      }
      stop(msg, call. = FALSE)
    }
  )

  constants <- tr$constants %||% list()
  data_chk <- data
  for (v in names(tr$data)) {
    if (!is.null(constants[[v]])) constants[[v]] <- tr$data[[v]] else data_chk[[v]] <- tr$data[[v]]
  }
  used <- all.names(tr$code)
  data_used <- data_chk[names(data_chk) %in% used]
  const_used <- constants[names(constants) %in% used]
  for (v in names(tr$fix)) {
    fv <- tr$fix[[v]]
    x <- inits[[v]] %||% fv
    x[!is.na(fv)] <- fv[!is.na(fv)]
    inits[[v]] <- x
  }
  tie_norm <- normalize_tie_inits(inits, tr, caller = "jaba_check")
  inits <- tie_norm$inits
  ir <- jaba.ir::ir_compile(tr$code, c(data_used, const_used), inits = inits)

  # 2. 缺漏先驗檢查（所有非觀測、非決定性變數都必須有 ~ 宣告）
  no_prior <- names(Filter(\(v) !isTRUE(v$data) && !isTRUE(v$defined), ir$vars))
  if (length(no_prior) > 0L) {
    stop(sprintf("jaba_check: parameter `%s` has no prior distribution (~); every unknown parameter must have a prior",
      no_prior[1L]), call. = FALSE)
  }

  # 2b. 驗證使用者提供的 inits 名稱（攔截拼字錯誤）
  valid_init_targets <- unique(c(names(ir$vars), names(tr$fix), names(tr$tie)))
  bad_inits <- setdiff(user_init_names, valid_init_targets)
  if (length(bad_inits) > 0L) {
    cand <- agrep(bad_inits[1L], valid_init_targets, max.distance = 0.3, value = TRUE)
    hint <- if (length(cand) > 0L) sprintf(" (did you mean `%s`?)", cand[1L]) else ""
    stop(sprintf("jaba_check: `inits` contains unknown variable `%s`%s", bad_inits[1L], hint), call. = FALSE)
  }

  # 3. 支撐域（Support）與觀測資料值域／起始值嚴格檢查（PyMC fail-fast 標準）
  pos_dists <- c("dgamma", "dexp", "dlnorm", "dinvgamma", "dweib", "dchisq", "dpar",
    "dhalfflat", "dpc_sd", "dpc_prec")
  unit_dists <- c("dbeta", "ddirch")
  pd_dists <- c("dwish", "dinvwish")
  censor_supported <- c("dnorm", "dlnorm", "dlogis", "dexp", "dweib")
  var_support <- list()
  env_static <- list2env(c(data_used, const_used), parent = baseenv())

  eval_const_num <- function(expr) {
    if (is.numeric(expr)) return(as.numeric(expr))
    if (all(all.vars(expr) %in% ls(env_static))) {
      v <- tryCatch(eval(expr, env_static), error = function(e) NULL)
      if (is.numeric(v)) return(as.numeric(v))
    }
    NULL
  }

  for (d in ir$decls) {
    if (d$type != "stoch") next
    lo_num <- if (isTRUE(d$truncated)) eval_const_num(as.list(d$rhs)[["lower_"]]) else NULL
    sup <- if (d$dist %in% pos_dists || (!is.null(lo_num) && all(is.finite(lo_num) & lo_num >= 0))) {
      "positive"
    } else if (d$dist %in% unit_dists) {
      "unit"
    } else if (d$dist %in% pd_dists) {
      "pd"
    } else if (d$dist %in% c("dnorm", "dt", "dlogis", "dshash", "dald", "dflat")) {
      "real"
    } else {
      "other"
    }
    var_support[[d$target]] <- sup
  }

  # 檢查 inits 數值合法性、維度與支撐域（已轉寫至 free_var 的原 tie 宣告名稱不再檢查，避免讀到 NULL）
  chk_init_names <- intersect(unique(c(setdiff(user_init_names, names(tr$tie)), tie_norm$mapped_free)), names(ir$vars))
  for (nm in chk_init_names) {
    if (isTRUE(ir$vars[[nm]]$data)) next
    disp_nm <- tie_norm$alias_of[[nm]] %||% nm
    iv <- inits[[nm]]
    if (!is.numeric(iv)) {
      stop(sprintf("jaba_check: `inits$%s` must be numeric", disp_nm), call. = FALSE)
    }
    if (any(is.nan(iv) | is.infinite(iv))) {
      stop(sprintf("jaba_check: `inits$%s` contains NaN or Inf", disp_nm), call. = FALSE)
    }
    exp_dims <- ir$vars[[nm]]$dims
    if (!is.null(exp_dims) && length(iv) != prod(exp_dims)) {
      stop(sprintf("jaba_check: `inits$%s` has length %d, expected %d (%s)",
        disp_nm, length(iv), as.integer(prod(exp_dims)), paste(exp_dims, collapse = " x ")), call. = FALSE)
    }
    iv_ok <- iv[!is.na(iv)]
    sup_nm <- var_support[[nm]] %||% "other"
    if (identical(sup_nm, "positive") && any(iv_ok <= 0)) {
      stop(sprintf("jaba_check: starting values in `inits$%s` must be strictly positive (> 0)", disp_nm), call. = FALSE)
    }
    if (identical(sup_nm, "unit") && any(iv_ok <= 0 | iv_ok >= 1)) {
      stop(sprintf("jaba_check: starting values in `inits$%s` must lie strictly in (0, 1)", disp_nm), call. = FALSE)
    }
    if (identical(sup_nm, "pd") && length(exp_dims) == 2L && exp_dims[1L] == exp_dims[2L] && !anyNA(iv)) {
      m_iv <- matrix(as.numeric(iv), exp_dims[1L], exp_dims[2L])
      ch_ok <- tryCatch({ chol(0.5 * (m_iv + t(m_iv))); TRUE }, error = function(e) FALSE)
      if (!ch_ok) {
        stop(sprintf("jaba_check: starting matrix `inits$%s` is not positive definite", disp_nm), call. = FALSE)
      }
    }
    ord_entry <- (tr$ordered %||% list())[[nm]]
    if (!is.null(ord_entry)) {
      blks_ord <- if (is.list(ord_entry) && !is.null(ord_entry$blocks)) {
        ord_entry$blocks
      } else {
        jaba.ir::ordered_blocks(exp_dims, axis = if (is.list(ord_entry)) ord_entry$axis else NULL)
      }
      iv_num <- as.numeric(iv)
      for (blk in blks_ord) {
        vb <- iv_num[blk]
        if (!anyNA(vb) && length(vb) > 1L && any(diff(vb) <= 0)) {
          stop(sprintf("jaba_check: starting values in `inits$%s` must be strictly increasing along the ordered axis", disp_nm),
            call. = FALSE)
        }
      }
    }
  }

  extract_sym <- function(e) {
    if (is.name(e)) return(as.character(e))
    if (is.call(e) && identical(e[[1L]], as.name("[")) && is.name(e[[2L]])) return(as.character(e[[2L]]))
    NULL
  }
  is_unbounded_real_expr <- function(e) {
    if (is.call(e) && identical(e[[1L]], as.name("("))) return(is_unbounded_real_expr(e[[2L]]))
    sv <- extract_sym(e)
    if (!is.null(sv)) return(identical(var_support[[sv]], "real"))
    if (is.call(e)) {
      fn <- as.character(e[[1L]])
      if (fn %in% c("exp", "ilogit", "expit", "phi", "iprobit", "pnorm", "icloglog", "abs", "sqrt")) return(FALSE)
      if (fn %in% c("+", "-") && length(e) == 3L) {
        return(is_unbounded_real_expr(e[[2L]]) || is_unbounded_real_expr(e[[3L]]))
      }
    }
    FALSE
  }

  pos_arg_specs <- list(
    dnorm = "sd", dlnorm = "sdlog", dt = c("df", "sigma"), dexp = "rate",
    dgamma = c("shape", "scale"), dinvgamma = c("shape", "rate"),
    dweib = c("shape", "scale"), dlogis = "scale", dshash = c("sigma", "tau"),
    dald = "sigma", dpois = "lambda", dnegbin = "size", dzipois = "lambda",
    dpc_sd = "u", dpc_prec = "u"
  )
  prob_arg_specs <- list(
    dbern = "prob", dbin = "prob", dnegbin = "prob", dzipois = "zi", dald = "tau"
  )

  for (d in ir$decls) {
    if (d$type != "stoch") next
    if (identical(d$dist, "dinterval")) {
      y_var_c <- all.vars(as.list(d$rhs)[[2L]])[1L]
      yk_c <- which(vapply(ir$decls, \(dd) dd$type == "stoch" && identical(dd$target, y_var_c), logical(1)))[1L]
      if (!is.na(yk_c) && !ir$decls[[yk_c]]$dist %in% censor_supported) {
        stop(sprintf("jaba_check: `censor()` does not support distribution `%s` on `%s` (supported: normal, lognormal, logistic, exponential, weibull)",
          ir$decls[[yk_c]]$dist, y_var_c), call. = FALSE)
      }
      next
    }

    args <- jaba.ir::ir_dist_args(d)
    p_chk <- pos_arg_specs[[d$dist]] %||% character()
    for (anm in intersect(p_chk, names(args))) {
      ae <- args[[anm]]
      c_num <- eval_const_num(ae)
      if (!is.null(c_num)) {
        allow_zero <- d$dist %in% c("dpois", "dzipois") && identical(anm, "lambda")
        if (any(is.na(c_num)) || (if (allow_zero) any(c_num < 0) else any(c_num <= 0))) {
          stop(sprintf("jaba_check: `%s` argument in `%s` (%s) must be positive", anm, d$target, d$dist), call. = FALSE)
        }
      } else if (is_unbounded_real_expr(ae)) {
        sv <- extract_sym(ae) %||% deparse1(ae)
        stop(sprintf("jaba_check: `%s` parameter `%s` in `%s` (%s) has unbounded real support and can be negative; use pc_sd(), half_normal(), lognormal(), or exp()",
          anm, sv, d$target, d$dist), call. = FALSE)
      }
    }

    pr_chk <- prob_arg_specs[[d$dist]] %||% character()
    for (anm in intersect(pr_chk, names(args))) {
      ae <- args[[anm]]
      c_num <- eval_const_num(ae)
      if (!is.null(c_num)) {
        strict_01 <- identical(d$dist, "dald")
        bad_p <- if (strict_01) any(is.na(c_num) | c_num <= 0 | c_num >= 1) else any(is.na(c_num) | c_num < 0 | c_num > 1)
        if (bad_p) {
          stop(sprintf("jaba_check: `%s` argument in `%s` (%s) must lie in [0, 1]", anm, d$target, d$dist), call. = FALSE)
        }
      } else if (is_unbounded_real_expr(ae)) {
        sv <- extract_sym(ae) %||% deparse1(ae)
        hint_p <- if (d$dist %in% c("dbern", "dbin")) "bernoulli(logit = ...) / binomial(..., logit = ...) or beta()" else "inv_logit(...) or beta()"
        stop(sprintf("jaba_check: probability parameter `%s` in `%s` (%s) is unbounded; use %s",
          sv, d$target, d$dist, hint_p), call. = FALSE)
      }
    }

    # 觀測資料值域檢查
    v_tgt <- d$target
    if (isTRUE(ir$vars[[v_tgt]]$data) && !identical(d$dist, "dloglik")) {
      y_raw <- as.numeric(ir$values[[v_tgt]])
      if (any(is.nan(y_raw) | is.infinite(y_raw))) {
        stop(sprintf("jaba_check: observed data `%s` contains NaN or Inf", v_tgt), call. = FALSE)
      }
      y_fin <- y_raw[!is.na(y_raw)]
      if (length(y_fin) > 0L) {
        if (d$dist %in% c("dbern", "dbern_logit", "dbern_probit", "dbern_cloglog") && !all(y_fin %in% c(0, 1))) {
          stop(sprintf("jaba_check: observed values of `%s` in bernoulli() must be 0 or 1", v_tgt), call. = FALSE)
        }
        if (d$dist %in% c("dbin", "dbin_logit", "dbin_probit", "dbin_cloglog")) {
          if (any(y_fin < 0 | y_fin != floor(y_fin))) {
            stop(sprintf("jaba_check: observed values of `%s` in binomial() must be non-negative integers", v_tgt), call. = FALSE)
          }
          sz_num <- if (!is.null(args$size)) eval_const_num(args$size) else NULL
          if (!is.null(sz_num) && length(sz_num) %in% c(1L, length(y_raw))) {
            sz_fin <- if (length(sz_num) == 1L) sz_num else sz_num[!is.na(y_raw)]
            if (any(y_fin > sz_fin)) {
              stop(sprintf("jaba_check: observed values of `%s` in binomial() exceed `n` (`size`)", v_tgt), call. = FALSE)
            }
          }
        }
        if (d$dist %in% c("dpois", "dpois_log", "dnegbin", "dzipois") && any(y_fin < 0 | y_fin != floor(y_fin))) {
          stop(sprintf("jaba_check: observed counts of `%s` in %s() must be non-negative integers", v_tgt, d$dist), call. = FALSE)
        }
        if (d$dist %in% c("dlnorm", "dgamma", "dinvgamma", "dpc_prec") && any(y_fin <= 0)) {
          stop(sprintf("jaba_check: observed values of `%s` in %s() must be strictly positive (> 0)", v_tgt, d$dist), call. = FALSE)
        }
        if (d$dist %in% c("dexp", "dweib", "dpc_sd") && any(y_fin < 0)) {
          stop(sprintf("jaba_check: observed values of `%s` in %s() must be non-negative (>= 0)", v_tgt, d$dist), call. = FALSE)
        }
        if (identical(d$dist, "dbeta") && any(y_fin <= 0 | y_fin >= 1)) {
          stop(sprintf("jaba_check: observed values of `%s` in beta() must lie strictly in (0, 1)", v_tgt), call. = FALSE)
        }
        if (d$dist %in% c("dordlogit", "dordprobit", "dpcm", "dtppcm", "dcat", "dcatlogit", "dcat_sum_one")) {
          if (any(y_fin < 1 | y_fin != floor(y_fin))) {
            stop(sprintf("jaba_check: observed categories of `%s` in %s() must be positive integers 1..K", v_tgt, d$dist), call. = FALSE)
          }
          if (d$dist %in% c("dordlogit", "dordprobit") && !is.null(args$cut)) {
            cv <- extract_sym(args$cut)
            if (!is.null(cv) && !is.null(ir$vars[[cv]]$dims)) {
              cdm <- ir$vars[[cv]]$dims
              ord_ax <- NULL
              ord_tr <- tr$ordered %||% list()
              if (!is.null(ord_tr[[cv]]) && !is.null(ord_tr[[cv]]$axis)) {
                ord_ax <- as.integer(ord_tr[[cv]]$axis)
              } else {
                for (oe in ord_tr) {
                  if (is.list(oe) && identical(oe$source, cv) && !is.null(oe$axis)) {
                    ord_ax <- as.integer(oe$axis); break
                  }
                }
              }
              if (is.null(ord_ax) && is.call(args$cut) && identical(args$cut[[1L]], as.name("["))) {
                idx_args <- as.list(args$cut)[-(1:2)]
                empty_ax <- which(vapply(idx_args, \(a) is.symbol(a) && !nzchar(as.character(a)), logical(1)))
                if (length(empty_ax) == 1L) ord_ax <- empty_ax
              }
              if (is.null(ord_ax) || ord_ax < 1L || ord_ax > length(cdm)) ord_ax <- length(cdm)
              k_max <- cdm[ord_ax] + 1L
              if (any(y_fin > k_max)) {
                stop(sprintf("jaba_check: observed category in `%s` (%d) exceeds K = %d implied by cutpoints `%s`",
                  v_tgt, as.integer(max(y_fin)), as.integer(k_max), cv), call. = FALSE)
              }
            }
          }
        }
      }
    }
  }

  # 4. 索引與維度越界檢查（以參數自身宣告維度為準，並攔截資料索引裡的 NA）
  collect_idx_vars <- function(e) {
    if (!is.call(e)) return(character())
    out <- if (identical(e[[1L]], as.name("["))) {
      unique(unlist(lapply(as.list(e)[-(1:2)], all.vars)))
    } else {
      character()
    }
    unique(c(out, unlist(lapply(as.list(e)[-1L], collect_idx_vars))))
  }
  idx_data_vars <- intersect(collect_idx_vars(tr$code), names(data_used))
  for (iv in idx_data_vars) {
    if (anyNA(data_used[[iv]])) {
      stop(sprintf("jaba_check: index variable `%s` contains NA", iv), call. = FALSE)
    }
  }
  decl_dims <- list()
  for (d in ir$decls) {
    if (d$type == "stoch" && !isTRUE(ir$vars[[d$target]]$data)) {
      if (ncol(d$grid) > 0L) {
        decl_dims[[d$target]] <- as.integer(apply(d$grid, 2L, max))
      } else {
        decl_dims[[d$target]] <- ir$vars[[d$target]]$dims
      }
    }
  }
  for (d in ir$decls) {
    for (r in d$refs) {
      dims <- decl_dims[[r$var]] %||% ir$vars[[r$var]]$dims
      if (is.null(dims) || is.null(r$axes)) next
      for (ax in seq_along(r$axes)) {
        if (ax > length(dims)) next
        vals <- r$axes[[ax]]
        if (is.list(vals)) vals <- unlist(vals, use.names = FALSE)
        if (!is.numeric(vals) || length(vals) == 0L) next
        if (anyNA(vals)) {
          stop(sprintf("jaba_check: index into `%s` (axis %d) contains NA", r$var, ax), call. = FALSE)
        }
        if (any(vals < 1L | vals > dims[ax])) {
          stop(sprintf("jaba_check: index into `%s` (axis %d) out of bounds [1, %d] (got [%d, %d])",
            r$var, ax, dims[ax], min(vals), max(vals)), call. = FALSE)
        }
      }
    }
  }

  # 5. 混合模式對稱性檢查（依參數自身支撐集選擇合法的打破對稱起點，絕不對正值/單位區間/單純形參數塞負數）
  symmetry_inits <- list()
  marg_vars <- c(tr$latent$marginalize, tr$latent$sum) %||% character()
  need_sym <- setdiff(names(Filter(\(v) !isTRUE(v$data), ir$vars)),
    c(names(inits), marg_vars))
  if (length(marg_vars) > 0L && length(need_sym) > 0L) {
    for (mv in marg_vars) {
      mz <- tryCatch(jaba.ir::marg_setup(ir, mv), error = function(e) NULL)
      if (is.null(mz) || isTRUE(mz$multi)) next
      C <- mz$n_class
      make_sym_seq <- function(v) {
        sup <- var_support[[v]] %||% "real"
        if (identical(sup, "pd")) return(NULL)
        raw_s <- seq(-0.4, 0.4, length.out = C)
        if (identical(sup, "positive")) return(exp(raw_s))
        if (identical(sup, "unit")) {
          v_decls <- Filter(\(dd) dd$type == "stoch" && identical(dd$target, v), ir$decls)
          if (length(v_decls) > 0L && all(vapply(v_decls, \(dd) identical(dd$dist, "ddirch"), logical(1)))) {
            p0 <- exp(raw_s * 0.2)
            return(p0 / sum(p0))
          }
          return(stats::plogis(raw_s))
        }
        if (identical(sup, "other")) {
          v_decls <- Filter(\(dd) dd$type == "stoch" && identical(dd$target, v), ir$decls)
          if (length(v_decls) > 0L && identical(v_decls[[1L]]$dist, "dunif")) {
            da <- jaba.ir::ir_dist_args(v_decls[[1L]])
            env_u <- list2env(c(ir$inputs, ir$values), parent = baseenv())
            lo_u <- tryCatch(as.numeric(eval(da$min, env_u))[1L], error = function(e) NA_real_)
            hi_u <- tryCatch(as.numeric(eval(da$max, env_u))[1L], error = function(e) NA_real_)
            if (is.finite(lo_u) && is.finite(hi_u) && hi_u > lo_u) {
              return(seq(lo_u + 0.25 * (hi_u - lo_u), lo_u + 0.75 * (hi_u - lo_u), length.out = C))
            }
          }
        }
        seq(-0.5, 0.5, length.out = C)
      }
      for (k in mz$block_decl) {
        d <- ir$decls[[k]]
        for (r in d$refs) {
          v <- r$var
          if (v %in% names(inits) || v %in% names(symmetry_inits) || v %in% marg_vars || isTRUE(ir$vars[[v]]$data)) next
          if (identical(var_support[[v]], "pd")) next
          dims <- ir$vars[[v]]$dims
          s_vec <- make_sym_seq(v)
          if (is.null(s_vec)) next
          if (length(dims) == 1L && dims[1L] == C) {
            symmetry_inits[[v]] <- s_vec
          } else if (length(dims) == 2L && dims[2L] == C) {
            symmetry_inits[[v]] <- matrix(rep(s_vec, each = dims[1L]),
              nrow = dims[1L], ncol = C)
          } else if (length(dims) == 2L && dims[1L] == C) {
            symmetry_inits[[v]] <- matrix(rep(s_vec, times = dims[2L]),
              nrow = C, ncol = dims[2L])
          }
        }
      }
    }
  }

  # 6. 不支援組合攔截 + 短測驗二元/序位逐變數使用 |> laplace() 提醒
  warn_msgs <- character()
  rnd_vars <- unique(c(tr$latent$random, tr$latent$laplace) %||% character())
  if (length(marg_vars) > 0L && length(rnd_vars) > 0L) {
    stop("jaba_check: combining discrete `|> enumerate()` with `|> laplace()` is not supported; use `|> integrate()` for continuous latents alongside `|> enumerate()`",
      call. = FALSE)
  }
  # laplace() 變數的分配依賴 integrate() 變數：Laplace 層要在求積層外面（例如學校效果在學生 θ 外面），
  # 反過來時沒有處理，以前會卡住不動（2026-12-13 探測 G4）
  sr_decl <- unique(c(tr$latent$sr, tr$latent$quadrature, tr$latent$grid) %||% character())
  for (rv in rnd_vars) {
    rv_rows <- jaba.ir::ir_var_rows(ir, rv)
    for (sv in sr_decl) {
      if (any(rv_rows %in% jaba.ir::ir_var_dependents(ir, sv, self = FALSE))) {
        stop(sprintf(paste0("jaba_check: the distribution of `%s` (|> laplace()) depends on `%s` (|> integrate()). ",
          "A laplace() variable must sit above the integrate() variables it touches, not below them. ",
          "Integrate both (|> integrate() on `%s` too) or use |> laplace() for both"), rv, sv, rv), call. = FALSE)
      }
    }
  }
  if (length(rnd_vars) > 0L && is.null(tr$vi)) {
    bin_ord_dists <- c("dbern", "dbern_logit", "dbern_probit", "dbern_cloglog",
      "dordlogit", "dordprobit", "dpcm", "dtppcm")
    for (rv in rnd_vars) {
      dep_rows <- jaba.ir::ir_data_dependents(ir, rv)
      if (length(dep_rows) == 0L) next
      dep_bo <- dep_rows[vapply(dep_rows, \(g) ir$decls[[ir$row_decl[g]]]$dist %in% bin_ord_dists, logical(1))]
      n_u <- length(jaba.ir::ir_var_rows(ir, rv))
      if (length(dep_bo) > 0L && n_u > 0L && (length(dep_bo) / n_u) < 10) {
        w <- sprintf("jaba_check: binary/ordinal model has %.1f observations per `%s` unit (< 10); consider |> integrate() instead of |> laplace()",
          length(dep_bo) / n_u, rv)
        warning(w, call. = FALSE)
        warn_msgs <- c(warn_msgs, w)
      }
    }
  }

  invisible(structure(list(
    ok = TRUE,
    model = model,
    data = data,
    inits = inits,
    coords = coords,
    inference = inference,
    layers = tr$latent,
    symmetry_inits = symmetry_inits,
    warnings = warn_msgs,
    compiled = list(tr = tr, ir = ir, data_used = data_used, dat_all = c(data_used, const_used),
      user_init_vars = unique(c(user_init_names, tie_norm$mapped_free)))
  ), class = "jaba_check_result"))
}

# 快速路徑（批次塊對角或二部圖 Schur）不適用時，記下原因再回傳 NULL；呼叫端退回一般 Laplace 前用
# fast_fallback_notice() 說出來（2026-12-13：GRM 切點欄無名，Schur 一直默默失敗，退回慢路徑沒人發現）。
# options(jaba.torch.fallback = )："message"（預設）、"error"（測試與基準實驗用）、"silent"
.jt_fast <- new.env(parent = emptyenv())
fast_none <- function(why) {
  .jt_fast$why <- why
  NULL
}
# 一般 Laplace 的上限（第十輪第 3 步，plans/eng/r10_scope/notes.md）：交叉模型上一般路徑整個 ML 擬合
# ≤ 60 秒且 RSS 增加 ≤ 2 GB 的最大維度。K = 500 是 33.55 秒、0.88 GB，K = 1000 是 179.72 秒、2.51 GB。
# options(jaba.torch.generic_laplace_max_dim = ) 可以改
generic_laplace_max_dim <- 500L
fast_fallback_notice <- function(prog) {
  why <- .jt_fast$why %||% "unknown reason"
  .jt_fast$why <- NULL
  ir <- prog$meta$ir
  k_lap <- sum(lengths(ir$layer$idx[ir$layer$vars$random]))
  k_max <- getOption("jaba.torch.generic_laplace_max_dim", generic_laplace_max_dim)
  if (k_lap > k_max) {
    stop(sprintf(paste0("jaba.torch: the fast Laplace path does not apply (%s), and the generic Laplace would have ",
      "%d dimensions, above the limit of %d (options(jaba.torch.generic_laplace_max_dim)). Put the person-side ",
      "effects (theta) under quadrature() instead of laplace(), or fit this model with jaba, which handles large ",
      "sparse Laplace problems."), why, k_lap, k_max), call. = FALSE)
  }
  mode <- getOption("jaba.torch.fallback", "message")
  msg <- paste0("jaba.torch: the fast Laplace path does not apply (", why,
    "); using the generic Laplace, which is slower")
  if (identical(mode, "error")) stop(msg, call. = FALSE)
  if (!identical(mode, "silent")) message(msg)
  invisible(why)
}

# 純 R（tape = FALSE，零 RTMB 呼叫）橋接：把 jaba_torch_program 的純 Laplace 模式優先送入閉式批次 torch_elgm_obj 或二部圖 Schur 補數 torch_schur_obj！
torch_fast_laplace_obj <- function(prog) {
  ir <- prog$meta$ir
  tr <- prog$meta$tr
  data_used <- prog$meta$data_used
  if (is.null(tr) || is.null(data_used)) return(fast_none("the program has no translated code or data"))
  lay <- ir$layer
  rnd_vars <- lay$vars$random
  if (length(rnd_vars) == 0L || length(lay$vars$sr) > 0L || length(lay$vars$marginalize) > 0L) {
    return(fast_none("the model mixes laplace() with quadrature() or marginalized variables"))
  }
  tr_plan <- lay$transform %||% list()
  kinds <- vapply(tr_plan, \(x) x$kind, character(1))
  # logit（dbeta 先驗，例如 lkj_corr 的 R_cpc）由 jaba_build 依先驗自動決定，這裡只需放行（TE90）
  ok_k <- c("identity", "log", "logit")
  if (any(!kinds %in% ok_k)) {
    return(fast_none(sprintf("parameter transforms other than identity/log/logit (%s)",
      paste(unique(kinds[!kinds %in% ok_k]), collapse = ", "))))
  }
  fixed <- names(tr_plan)
  log_par <- fixed[kinds == "log"]
  br <- tryCatch(
    jaba_build(
      code = tr$code,
      constants = tr$constants %||% list(),
      data = data_used,
      inits = ir$values[fixed],
      fixed = fixed,
      random = rnd_vars,
      sr = character(),
      log_par = log_par,
      bayes = isTRUE(lay$bayes),
      map = prog$meta$map %||% list(),
      parsed = list(ir = ir, sec = 0),
      tape = FALSE
    ),
    error = function(e) e
  )
  if (inherits(br, "error")) return(fast_none(paste("building the tape-free model failed:", conditionMessage(br))))
  if (is.null(br) || !identical(names(br$obj$par), names(prog$par)) ||
      length(br$obj$par) != length(prog$par)) {
    return(fast_none("the tape-free model has different outer parameters"))
  }
  f_mod <- list(
    obj = br$obj,
    ir = br$ir,
    make_unit_f = br$make_unit_f,
    layers = br$ir$layer$vars,
    idx = br$idx,
    bayes = isTRUE(lay$bayes)
  )
  ul <- unit_labels(br$ir, rnd_vars, character(), br$idx)
  if (anyNA(ul$elem_unit) || any(ul$elem_unit > ul$n_unit)) return(fast_none("some Laplace elements belong to no unit"))
  dims <- tabulate(ul$elem_unit, ul$n_unit)
  fast <- if (max(dims) <= 8L) {
    tryCatch(torch_elgm_obj(f_mod, par = prog$par, quad_points = 1L, n_threads = NULL, check = FALSE),
      error = function(e) e)
  } else {
    NULL
  }
  why_blk <- if (inherits(fast, "error")) conditionMessage(fast) else sprintf("largest unit has %d elements", max(dims))
  if (!is.list(fast) || inherits(fast, "error")) {
    fast <- tryCatch(torch_schur_obj(f_mod, par = prog$par, n_threads = NULL, max_p_dim = 8L),
      error = function(e) e)
  }
  if (inherits(fast, "error")) {
    return(fast_none(sprintf("block-diagonal path: %s; Schur path: %s", why_blk, conditionMessage(fast))))
  }
  if (is.null(fast)) return(fast_none("no fast path applies"))

  # 包裝成標準 jaba_torch_obj 契約（注意 fast$scores / fast$unit_values 為負對數概似 L_u = -ll_u，轉正號對齊 jaba_scores / unit_ll_t）
  par0 <- prog$par
  d <- length(par0)
  env <- new.env(parent = emptyenv())
  env$program <- prog
  env$last.par <- par0
  env$fast_laplace <- fast
  env$f_mod <- f_mod # 給 jaba_laplace_check 的參考解與之後的 IS 修正重建用
  env$backend <- fast$jaba_torch_laplace$backend %||% "torch_fast_laplace"

  fn_wrap <- function(p = par0) {
    p_num <- unname(as.numeric(p))
    env$last.par <- stats::setNames(p_num, names(par0))
    as.numeric(fast$fn(p_num))
  }
  gr_wrap <- function(p = par0) {
    p_num <- unname(as.numeric(p))
    env$last.par <- stats::setNames(p_num, names(par0))
    as.numeric(fast$gr(p_num))
  }
  scores_wrap <- if (is.function(fast$scores)) {
    function(p = par0) {
      sc <- -fast$scores(unname(as.numeric(p)))
      colnames(sc) <- make.unique(names(par0), sep = "_")
      sc
    }
  } else {
    NULL
  }
  if (is.function(fast$unit_values)) {
    lazy_prog_lap <- NULL
    env$unit_ll_t <- function(p_t) {
      if (is_t(p_t) && isTRUE(p_t$requires_grad)) {
        if (is.null(lazy_prog_lap)) lazy_prog_lap <<- torch_laplace_prog_obj(prog, he_mode = "none")
        return(lazy_prog_lap$env$unit_ll_t(p_t))
      }
      p_num <- if (is_t(p_t)) as.numeric(p_t$detach()$to(device = "cpu")) else unname(as.numeric(p_t))
      tt(-fast$unit_values(p_num))
    }
  }
  report_wrap <- function(p = env$last.par) {
    p_num <- unname(as.numeric(p))
    pl_raw <- fast$env$parList(p_num)
    tmc_res <- if (is.function(fast$env$tmc_shift)) tryCatch(fast$env$tmc_shift(p_num), error = function(e) NULL) else NULL
    mode_list <- list()
    sd_list <- list()
    tmc_list <- list()
    off_r <- 0L
    for (v in rnd_vars) {
      idx_v <- br$idx[[v]]
      nv <- length(idx_v)
      mv_full <- as.numeric(ir$values[[v]])
      mv_full[idx_v] <- as.numeric(pl_raw[[v]])[idx_v]
      mode_list[[v]] <- mv_full
      if (!is.null(tmc_res)) {
        sh_v <- tmc_res$shift[off_r + seq_len(nv)]
        tm_full <- mv_full
        tm_full[idx_v] <- mv_full[idx_v] + sh_v
        tmc_list[[v]] <- tm_full
        if (!is.null(tmc_res$sd)) {
          sd_full <- rep(0, length(mv_full))
          sd_full[idx_v] <- tmc_res$sd[off_r + seq_len(nv)]
          sd_list[[v]] <- sd_full
        }
      }
      off_r <- off_r + nv
    }
    c(
      prog$par_list(p),
      list(
        mode = mode_list,
        sd = if (length(sd_list) > 0L) sd_list else NULL,
        tmc_mean = if (length(tmc_list) > 0L) tmc_list else mode_list,
        backend = env$backend
      )
    )
  }

  list(
    par = par0,
    lower = prog$lower %||% stats::setNames(rep(-Inf, d), names(par0)),
    upper = prog$upper %||% stats::setNames(rep(Inf, d), names(par0)),
    fn = fn_wrap,
    gr = gr_wrap,
    he = NULL,
    report = report_wrap,
    scores = scores_wrap,
    env = env
  )
}

#' Build a universal MakeADFun-compatible objective (`par`, `fn`, `gr`, `he`, `report`, `scores`, `env`)
#'
#' @param model A model from [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param inits Optional named list of starting values.
#' @param bayes Logical; include priors and parameter transform Jacobians? Default `TRUE`.
#' @param points Optional quadrature points per dimension for `|> integrate()`.
#' @param adaptive Logical; use adaptive Gauss-Hermite quadrature? Default `TRUE`.
#' @param he_mode One of `"auto"`, `"exact"`, `"none"`.
#' @param coords Optional named list of coordinate vectors (DSL v2).
#' @param inference Optional named list overriding latent-variable inference strategies (DSL v2).
#' @return A `jaba_torch_obj` exposing `{par, fn, gr, he, report, scores, env}`.
#' @export
as_objective <- function(model, data, inits = list(), bayes = TRUE, points = NULL,
                         adaptive = TRUE, he_mode = c("auto", "exact", "none"),
                         coords = NULL, inference = NULL) {
  he_mode <- match.arg(he_mode)
  inits <- lkj_inits(model, inits)
  chk <- jaba_check(model, data, inits = inits, coords = coords, inference = inference)
  inits <- chk$inits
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
  lay <- prog$meta$ir$layer$vars
  if (length(lay$random) > 0L && length(lay$sr) > 0L) {
    q_inner <- torch_quad_obj(prog, points = points, adaptive = adaptive,
      he_mode = "none", allow_random = TRUE)
    o_mix <- torch_laplace_prog_obj(prog, he_mode = "none",
      eval_joint_fn = q_inner$eval_joint_fn,
      refresh_inner_fn = q_inner$refresh_centers,
      eval_louis_fn = q_inner$eval_louis_fn)
    if (is.environment(o_mix$env) && is.null(o_mix$env$backend)) o_mix$env$backend <- "torch_laplace_quad"
    if (is.environment(o_mix$env)) {
      o_mix$env$quad_info <- q_inner$env$quad_info
      o_mix$env$q_inner <- q_inner
    }
    return(lq_attach_unit_ll(o_mix, q_inner))
  }
  # backend 標籤：只用 integrate() 是 torch_quad，integrate() 加 enumerate()（混合模型）是 torch_quad_enum，
  # 只用 enumerate() 是 torch_enum，沒有潛在變項是 torch_outer
  set_backend <- function(o, lab) {
    if (is.environment(o$env) && is.null(o$env$backend)) o$env$backend <- lab
    o
  }
  if (length(lay$sr) > 0L) {
    o_q <- torch_quad_obj(prog, points = points, adaptive = adaptive, he_mode = he_mode)
    return(set_backend(o_q, if (length(lay$marginalize) > 0L) "torch_quad_enum" else "torch_quad"))
  }
  if (length(lay$marginalize) > 0L) {
    return(set_backend(torch_enum_obj(prog, he_mode = he_mode), "torch_enum"))
  }
  if (length(lay$random) > 0L) {
    fast_lap <- torch_fast_laplace_obj(prog)
    if (!is.null(fast_lap)) return(fast_lap)
    fast_fallback_notice(prog)
    o_gen <- torch_laplace_prog_obj(prog, he_mode = "none")
    if (is.environment(o_gen$env) && is.null(o_gen$env$backend)) o_gen$env$backend <- "torch_laplace_generic"
    return(o_gen)
  }
  set_backend(torch_outer_obj(prog, he_mode = he_mode), "torch_outer")
}

#' Fit a jaba_model() using pure torch (ELGM by default, or MAP / ML)
#'
#' @details A model with both `|> laplace()` and `|> integrate()` (or `quadrature()`) variables (backend
#'   `"torch_laplace_quad"`) has no limit on the number of Laplace dimensions, and its memory grows with them: on a
#'   crossed model with 500 persons under `quadrature()` and the item effects under `laplace()`, peak memory grew by
#'   about 2.4 GB at 300 Laplace dimensions and 4.1 GB at 1000 (one thread).
#'
#' @param model A model from [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param method One of `"elgm"` (default), `"mala"` (alias for `method = "elgm", grid = "mala"`), `"map"`, `"ml"`, or `"gva"` (`"gvem"` is accepted as an alias).
#' @param inits Optional named list of starting values.
#' @param k Quadrature order per dimension for outer ELGM (`method = "elgm"`). Default `NULL` selects `k = 3L`.
#' @param grid Outer integration/sampling mode: `"sparse"` (default), `"product"`, or `"mala"` (Full-Covariance Preconditioned Batched MALA via [lumos::lumos_batched_mala()]).
#' @param points Optional inner quadrature points per dimension for `|> integrate()`. Default: 10 for 1 and 2
#'   dimensions, 7 for 3 and 4, 4 for 5 and 6 (product Gauss-Hermite rule, adaptive).
#' @param adaptive Logical; adaptive inner quadrature? Default `TRUE`.
#' @param lower,upper Optional box bounds on the optimizer scale (full-length vectors). Defaults to `[-Inf, Inf]` for
#'   `identity` parameters and `[-15, 15]` for transformed (`log`, `logit`, `simplex`, `pd`) parameters. With
#'   `method = "ml"` or `"map"`, coefficients that multiply an `|> integrate()` variable in the linear predictor of a
#'   discrete outcome (Bernoulli, binomial, categorical, ordinal, Poisson, ...; discriminations and loadings such as
#'   `a` in `a[item] * theta[person]`, on the scale of the integrate() variable) also get `|value| <= 10`; continuous
#'   outcomes such as `normal()` get no such bound (upper `log(10)` when log-transformed); an estimate
#'   at that bound gives a warning naming it, a boundary flag, and `NA` for its SE. Giving `lower` or `upper` replaces
#'   the defaults on that side.
#' @param control Control list. `iter.max` and `eval.max` go to the outer optimizer; the defaults are kept when only some
#'   entries are given. `optimizer`: `"auto"` (default; BFGS started from a finite-difference Hessian for 2 to 200 outer
#'   parameters, falling back to [stats::nlminb()]), `"qn"` or `"nlminb"`; also settable with
#'   `options(jaba.torch.optimizer = )`. `laplace_is`: number of draws per unit for an importance-sampling correction of the
#'   inner Laplace at every ELGM grid point (`method = "elgm"`, block-diagonal Laplace backend only); see
#'   [jaba_laplace_check()]. `elgm_check`: also compute the ELGM log marginal likelihood with level `k + 1` and store
#'   the difference in `fit$elgm_diag$log_ml_check` (default `FALSE`). Read it as indicative only: it can understate
#'   the error (on a 6-parameter IRT model, levels 3 and 4 differ by 1.5e-4 but both are about 0.03 too low), and with
#'   10 outer parameters at `k = 3` it often misses the error altogether.
#' @param se Logical; compute the outer Hessian for standard errors? Default `TRUE`. With `FALSE` the Hessian is
#'   skipped (faster) and `sd`, `q025` and `q975` are `NA`; `method = "elgm"` always computes it, since the grid needs it.
#' @param coords Optional named list of coordinate vectors (DSL v2).
#' @param inference Optional named list overriding latent-variable inference strategies (DSL v2).
#' @param ... Extra arguments forwarded to [jaba_gva()] when `method = "gva"`.
#' @return An object of class `jaba_torch_fit`.
#' @export
jaba_fit <- function(model, data, method = c("elgm", "mala", "map", "ml", "gva", "gvem"), inits = list(),
                     k = NULL, grid = c("sparse", "product", "mala"), points = NULL,
                     adaptive = TRUE, lower = NULL, upper = NULL,
                     control = list(iter.max = 1000L, eval.max = 2000L), se = TRUE,
                     coords = NULL, inference = NULL, ...) {
  method_missing <- missing(method)
  method <- match.arg(method)
  if (identical(method, "mala")) {
    method <- "elgm"
    grid <- "mala"
  }
  grid <- match.arg(grid)
  if (inherits(model, "jaba_dsl") && dsl_has_cut(model)) {
    return(jaba_torch_cut(model, data = data, method = method, inits = inits,
      k = k %||% 3L, grid = grid, points = points, adaptive = adaptive,
      lower = lower, upper = upper, control = control,
      coords = coords, inference = inference, ...))
  }
  # 若 DSL 內顯式寫了 |> vi(...) 且未另行覆蓋 method，自動導向 jaba_gva() 而非靜默改跑 laplace()
  tr_peek <- NULL
  if (inherits(model, "jaba_dsl")) {
    tr_peek <- tryCatch(
      jaba.ir::dsl_translate(model, if (is.data.frame(data)) as.list(data) else data,
        coords = coords, inference = inference),
      error = function(e) NULL
    )
    if (method_missing && !is.null(tr_peek) && !is.null(tr_peek$vi)) {
      method <- "gva"
    }
  }
  if (method %in% c("gva", "gvem")) {
    dots <- list(...)
    if (is.null(dots$gh_points) && !is.null(points)) dots$gh_points <- points
    if (!is.null(tr_peek) && !is.null(tr_peek$vi)) {
      if (is.null(dots$gh_points) && !is.null(tr_peek$vi$q)) dots$gh_points <- tr_peek$vi$q
      if (is.null(dots$mc_samples) && !is.null(tr_peek$vi$S)) dots$mc_samples <- tr_peek$vi$S
    }
    return(do.call(jaba_gva, c(list(model = model, data = data, inits = inits,
      lower = lower, upper = upper, coords = coords, inference = inference), dots)))
  }
  bayes <- method != "ml"
  # 使用者只給部分 control（例如 optimizer）時，保留 iter.max / eval.max 的預設，不整個換掉
  control <- utils::modifyList(list(iter.max = 1000L, eval.max = 2000L), control %||% list())
  # control$laplace_is = S：ELGM 每個格點加上內層 Laplace 的 IS 修正 Δ(θ)（jaba_laplace_check 的同一套抽樣）
  lis_S <- control$laplace_is
  control$laplace_is <- NULL
  elgm_check <- control$elgm_check
  control$elgm_check <- NULL
  mala_chains <- control$mala_chains; control$mala_chains <- NULL
  mala_warmup <- control$mala_warmup; control$mala_warmup <- NULL
  mala_samples <- control$mala_samples; control$mala_samples <- NULL
  mala_seed <- control$mala_seed; control$mala_seed <- NULL
  mala_step_size <- control$mala_step_size; control$mala_step_size <- NULL
  mala_device <- control$mala_device; control$mala_device <- NULL
  mala_trace <- isTRUE(control$mala_trace); control$mala_trace <- NULL
  # 其餘只認最佳化器的設定。認不得的名字（例如 control$torch，那是 jaba() 的 casewise 引擎用的）以前被默默忽略
  # inv_hessian：BFGS 的起始逆 Hessian（lumos_outer_optimize 讀它）
  ctl_known <- c("optimizer", "inv_hessian", "eval.max", "iter.max", "trace", "abs.tol", "rel.tol", "x.tol", "xf.tol", "step.min",
    "step.max", "sing.tol", "scale.init", "diff.g")
  ctl_bad <- setdiff(names(control), ctl_known)
  if (length(ctl_bad) > 0L) {
    warning(sprintf("jaba_fit: control element%s %s not used and ignored (jaba_fit reads optimizer, inv_hessian, laplace_is, elgm_check and the nlminb settings)",
      if (length(ctl_bad) > 1L) "s" else "", paste(ctl_bad, collapse = ", ")), call. = FALSE)
    control <- control[setdiff(names(control), ctl_bad)]
  }

  t0 <- proc.time()[["elapsed"]]
  obj <- as_objective(model, data, inits = inits, bayes = bayes,
    points = points, adaptive = adaptive, he_mode = "none",
    coords = coords, inference = inference)
  d <- length(obj$par)
  ir <- obj$env$program$meta$ir
  tr_plan <- ir$layer$transform %||% list()
  par_nms <- names(obj$par)
  is_tr <- vapply(par_nms, \(nm) {
    k_tr <- tr_plan[[nm]]$kind %||% "identity"
    k_tr != "identity"
  }, logical(1))
  id_lower <- obj$lower %||% rep(-Inf, d)
  id_upper <- obj$upper %||% rep(Inf, d)
  # 含 Laplace 內層時，正值標準差下界壓過低會使內層先驗精度 1/tau^2 在 float64 條件數崩潰並令 nlminb 死鎖（如 g040）
  lap_backends <- c("torch_laplace_quad", "torch_laplace_generic", "torch_schur", "torch_elgm")
  id_lower_opt <- if ((obj$env$backend %||% "") %in% lap_backends) {
    ifelse(is.finite(id_lower) & id_lower > 0 & id_lower < 1e-4, 1e-4, id_lower)
  } else {
    id_lower
  }

  user_lower <- !is.null(lower)
  user_upper <- !is.null(upper)
  if (is.null(lower)) lower <- ifelse(is_tr, -15, id_lower_opt)
  if (is.null(upper)) upper <- ifelse(is_tr, 15, id_upper)
  # 鑑別度（乘在 integrate() 變數前面的係數）的預設盒限制，只在 ML 和 MAP。ELGM 有先驗，不加。
  # 理由：求積誤差大時（例如以前 3 維的 Stroud 27 點），最佳化器會把鑑別度推到很大去利用誤差（探測 D 格 a 到 3.3e4）。
  # 使用者給了 lower 或 upper 就完全照使用者的（同 jaba_fit 原本的寫法，只有這一種覆寫方式）
  disc_info <- NULL
  if (method %in% c("ml", "map")) {
    disc_info <- discrimination_bounds(model, ir, par_nms, tr_plan, bound = getOption("jaba.torch.discrimination_bound", 10))
    if (!is.null(disc_info)) {
      if (!user_lower) lower[disc_info$idx] <- pmax(lower[disc_info$idx], disc_info$lower)
      if (!user_upper) upper[disc_info$idx] <- pmin(upper[disc_info$idx], disc_info$upper)
      if (user_lower && user_upper) disc_info <- NULL
    }
  }

  # 外層最佳化：預設 BFGS + 差分 Hessian 起點（lumos_outer_optimize()），control$optimizer = "nlminb"
  # 或 options(jaba.torch.optimizer = "nlminb") 可改回
  ctl_opt <- control
  ctl_opt$optimizer <- control$optimizer %||% getOption("jaba.torch.optimizer", "auto")
  # 先在起始值凍結一次 AGHQ 中心（TE88）：第一輪最佳化也走凍結中心（可追蹤、不必每次重找中心）的路徑，
  # 之後的換中心輪照樣在新估計值重找中心。options(jaba.torch.freeze_start = FALSE) 可改回第一輪不凍結
  if (isTRUE(adaptive) && !is.null(obj$refresh_centers) && isTRUE(getOption("jaba.torch.freeze_start", TRUE))) {
    invisible(obj$refresh_centers(obj$par))
  }
  opt <- lumos_outer_optimize(obj$par, obj$fn, obj$gr, lower = lower, upper = upper, control = ctl_opt)
  if (isTRUE(adaptive) && !is.null(obj$refresh_centers)) {
    opt <- lumos_recentre_loop(opt, obj$refresh_centers,
      function(p, prev) {
        ctl <- ctl_opt
        # 換中心只讓目標函數小幅移動，沿用上一次 BFGS 的逆 Hessian，不再花 d 次梯度重算差分 Hessian
        # （D 格 d = 3：69.0 → 47.9 秒，nll 不變，2026-12-13）
        ctl$inv_hessian <- prev$inv_hessian
        lumos_outer_optimize(p, obj$fn, obj$gr, lower = lower, upper = upper, control = ctl)
      }, rounds = 50L)
    # 換中心的不動點迴圈。以前最多 4 輪，沒收斂也不說：常態隨機截距（G = 20，SD 25，每組 15 筆）每輪 b 只移動約 4，
    # 4 輪後停在 b = 32（lme4 105），q 對 2q 檢查還通過（在那一點上求積是準的，只是那一點不是最大值）。
    # 現在最多 50 輪（這個例子 24 輪，D 格 d = 3 仍是 4 輪），沒收斂就警告（第六輪）
    if (!isTRUE(opt$recentre$settled)) {
      warning(sprintf(paste0("jaba_fit: the adaptive integrate() centres did not settle after %d rounds of recentring and ",
        "re-optimising; the estimate may not be the maximum. Try other starting values (inits =)"), opt$recentre$rounds),
        call. = FALSE)
    }
  }
  if (opt$convergence != 0L) {
    warning(sprintf("jaba_fit: %s did not converge (code %d: %s)", opt$optimizer %||% "nlminb", opt$convergence, opt$message),
      call. = FALSE)
  }
  par_hat <- stats::setNames(opt$par, names(obj$par))
  # integrate() 的求積檢查：在估計值上用新的中心、q 點與 2q 點各算一次目標函數（門檻與理由見 quad_stability_check()）
  quad_chk <- quad_stability_check(model, data, inits, bayes, adaptive, par_hat, opt$objective, obj$env$quad_info,
    coords = coords, inference = inference)
  g_hat <- tryCatch(as.numeric(obj$gr(par_hat)), error = function(e) rep(NA_real_, d))
  max_grad <- if (all(is.finite(g_hat))) max(abs(g_hat)) else NA_real_

  lq_batch_pre <- NULL
  if (identical(method, "elgm") && identical(grid, "mala") &&
      identical(obj$env$backend %||% "", "torch_laplace_quad")) {
    lq_batch_pre <- tryCatch(
      lq_batch_build(obj, par_hat, is_tr = is_tr, device = mala_device),
      error = function(e) NULL
    )
  }

  compute_se <- isTRUE(se) || identical(method, "elgm")
  if (compute_se) {
    # 路徑 1（有 obj$inner_u）：g_hat 剛在 par_hat 算過，內層眾數就是 u(par_hat)，差分時拿它當內層 Newton 的起點（TE88）
    H <- if (!is.null(obj$he)) {
      obj$he(par_hat)
    } else if (!is.null(lq_batch_pre) && d > 0L) {
      # 單次 [2*d, d] 跨點批次中央差分梯度，省去 22-44 次單點 CPU 內層 Laplace 求解
      h_fd <- 1e-4 * pmax(1.0, abs(as.numeric(par_hat)))
      if (any(is_tr)) {
        h_fd[is_tr] <- pmin(h_fd[is_tr], 0.4 * pmax(0.0, 15.0 - abs(as.numeric(par_hat)[is_tr])))
      }
      if (any(is.finite(id_lower))) {
        fl <- is.finite(id_lower)
        h_fd[fl] <- pmin(h_fd[fl], 0.4 * pmax(0.0, as.numeric(par_hat)[fl] - id_lower[fl]))
      }
      if (any(is.finite(id_upper))) {
        fu <- is.finite(id_upper)
        h_fd[fu] <- pmin(h_fd[fu], 0.4 * pmax(0.0, id_upper[fu] - as.numeric(par_hat)[fu]))
      }
      H_b <- NULL
      if (all(h_fd > 1e-10)) {
        P_fd <- matrix(rep(as.numeric(par_hat), each = 2L * d), nrow = 2L * d, ncol = d)
        for (jj in seq_len(d)) {
          P_fd[2L * jj - 1L, jj] <- P_fd[2L * jj - 1L, jj] + h_fd[jj]
          P_fd[2L * jj, jj]     <- P_fd[2L * jj, jj]     - h_fd[jj]
        }
        vg_fd <- lq_batch_pre$val_grad_fn(P_fd)
        if (all(is.finite(vg_fd$lp))) {
          g_fd <- -vg_fd$grad
          H_b <- matrix(0.0, nrow = d, ncol = d)
          for (jj in seq_len(d)) {
            H_b[, jj] <- (g_fd[2L * jj - 1L, ] - g_fd[2L * jj, ]) / (2.0 * h_fd[jj])
          }
        }
      }
      if (!is.null(H_b)) H_b else (quad_exact_hessian(obj, par_hat) %||% lumos_fd_hessian_central(obj$gr, par_hat))
    } else {
      quad_exact_hessian(obj, par_hat) %||%
        (if (!is.null(obj$inner_u)) fd_hessian_inner(obj$gr, par_hat, inner = obj$inner_u) else
          lumos_fd_hessian_central(obj$gr, par_hat))
    }
    H_sym <- 0.5 * (H + t(H))
    ev_H <- tryCatch(eigen(H_sym, symmetric = TRUE, only.values = TRUE)$values, error = function(e) rep(NA_real_, d))
    pd_hess <- d == 0L || lumos_hess_pd(ev_H)
    cond_number <- if (pd_hess && d > 0L) max(ev_H) / min(ev_H) else Inf
  } else {
    H_sym <- NULL
    pd_hess <- NA
    cond_number <- NA_real_
  }

  hit_lo <- is.finite(lower) & (abs(par_hat - lower) <= 1e-4)
  hit_hi <- is.finite(upper) & (abs(par_hat - upper) <= 1e-4)
  reasons <- character()
  # 只算停在預設鑑別度界限本身的（使用者只給了一邊時，另一邊仍是預設界限）
  hit_disc <- integer()
  if (!is.null(disc_info)) {
    at_d <- (!user_lower & abs(par_hat[disc_info$idx] - disc_info$lower) <= 1e-4) |
      (!user_upper & abs(par_hat[disc_info$idx] - disc_info$upper) <= 1e-4)
    hit_disc <- disc_info$idx[at_d]
  }
  if (length(hit_disc) > 0L) {
    lab <- disc_info$label[match(hit_disc, disc_info$idx)]
    reasons <- c(reasons, sprintf("at discrimination bound (|value| <= %g): %s", disc_info$bound, paste(lab, collapse = ", ")))
    warning(sprintf(paste0("jaba_fit: %s reached the default discrimination bound |value| <= %g (an artificial box, not a ",
      "parameter-space boundary; its SE is NA). The likelihood keeps rising ",
      "toward a degenerate solution: quadrature error (raise |> integrate(points =)) or an item that almost ",
      "separates the persons. The bound is on the scale of the integrate() variable: if its SD is estimated or ",
      "one discrimination is fixed at 1, set your own with jaba_fit(lower =, upper =)"), paste(lab, collapse = ", "), disc_info$bound),
      call. = FALSE)
    hit_lo[hit_disc] <- FALSE
    hit_hi[hit_disc] <- FALSE
  }
  # 兩種邊界分開報：轉換過的參數（SD、變異數、相關、機率）走到轉換尺度的盡頭 ±15，是參數空間的邊界
  # （例如變異數 → 0、相關 → ±1，檢定要用 Self & Liang 1987 的混合卡方）；沒轉換的參數碰到 lower、upper 是人為的盒子
  hit_any <- hit_lo | hit_hi
  if (any(hit_any & is_tr)) {
    hit_nms <- unique(par_nms[hit_any & is_tr])
    reasons <- c(reasons, sprintf("at parameter-space boundary: %s", paste(hit_nms, collapse = ", ")))
    warning(sprintf(paste0("jaba_fit: %s is at the boundary of its parameter space (for example a variance near 0 or ",
      "a correlation near +-1); Hessian-based SEs are not valid there"), paste(hit_nms, collapse = ", ")), call. = FALSE)
  }
  if (any(hit_any & !is_tr)) {
    hit_nms <- unique(par_nms[hit_any & !is_tr])
    reasons <- c(reasons, sprintf("at box bound: %s", paste(hit_nms, collapse = ", ")))
    warning(sprintf("jaba_fit: estimate hit the box bound (lower/upper) on %s; Hessian-based SEs may be invalid",
      paste(hit_nms, collapse = ", ")), call. = FALSE)
  }
  if (compute_se) {
    if (!pd_hess) {
      reasons <- c(reasons, "non-PD Hessian")
      warning("jaba_fit: Hessian at optimum is not positive definite; non-positive variance SEs are set to NA",
        call. = FALSE)
    } else if (is.finite(cond_number) && cond_number > 1e8) {
      reasons <- c(reasons, sprintf("ill-conditioned Hessian (cond = %.2g)", cond_number))
    }
  }
  if (!is.null(opt$recentre) && !isTRUE(opt$recentre$settled)) reasons <- c(reasons, "integrate() centres did not settle")
  if (!is.null(quad_chk) && !isTRUE(quad_chk$ok)) {
    reasons <- c(reasons, "unstable integrate() quadrature")
    warning(sprintf(paste0("jaba_fit: the integrate() objective is not stable at the estimate: %.4f as fitted, ",
      "%.4f with fresh centres and %d points per dimension, %.4f with %d points (tolerance %.2g). ",
      "The estimates may exploit quadrature error; raise the points, e.g. |> integrate(points = %d)"),
      quad_chk$nll_fit, quad_chk$nll_q, quad_chk$q, quad_chk$nll_2q, quad_chk$q2, quad_chk$tol, quad_chk$q2),
      call. = FALSE)
  }
  boundary_flag <- length(reasons) > 0L
  boundary_reason <- if (boundary_flag) paste(reasons, collapse = "; ") else ""

  if (compute_se) {
    vcov_mat <- if (pd_hess) {
      tryCatch(solve(H_sym), error = function(e) matrix(NA_real_, d, d))
    } else {
      tryCatch({
        V_raw <- solve(H_sym)
        bad_d <- is.na(diag(V_raw)) | diag(V_raw) <= 0
        V_raw[bad_d, ] <- NA_real_
        V_raw[, bad_d] <- NA_real_
        V_raw
      }, error = function(e) matrix(NA_real_, d, d))
    }
    # 碰到鑑別度盒限制的參數：當成固定，它的 SE 是 NA；其他參數的共變異用拿掉那幾維的 Hessian
    if (length(hit_disc) > 0L && !is.null(H_sym)) {
      keep_k <- setdiff(seq_len(d), hit_disc)
      vcov_mat <- matrix(NA_real_, d, d)
      if (length(keep_k) > 0L) {
        vcov_mat[keep_k, keep_k] <- tryCatch(solve(H_sym[keep_k, keep_k, drop = FALSE]),
          error = function(e) matrix(NA_real_, length(keep_k), length(keep_k)))
      }
    }
    dimnames(vcov_mat) <- list(names(par_hat), names(par_hat))
    dv <- diag(vcov_mat)
    se_vec <- ifelse(!is.na(dv) & dv > 0, sqrt(dv), NA_real_)
  } else {
    vcov_mat <- NULL
    se_vec <- rep(NA_real_, d)
  }
  se <- se_vec

  quad <- NULL
  mcmc_info <- NULL
  log_normconst <- NA_real_
  weight_cancel <- NA_real_
  elgm_diag <- NULL
  summary_orig <- NULL

  # 計算受變換參數（log / logit / ordered）的原尺度摘要輔助器
  weighted_q_orig <- function(xv, wv, probs = c(0.025, 0.5, 0.975)) {
    ord <- order(xv)
    xs <- xv[ord]
    ws <- wv[ord]
    cs <- pmin(1, pmax(0, cumsum(ws) / sum(ws)))
    cs <- cummax(cs)
    stats::approx(cs, xs, xout = probs, rule = 2, ties = "ordered")$y
  }
  build_summary_orig <- function(sum_df, x_nodes = NULL, w_nodes = NULL) {
    orig_rows <- list()
    seen_ordered <- character(0)
    for (j in seq_len(nrow(sum_df))) {
      v_nm <- names(par_hat)[j]
      k_tr <- tr_plan[[v_nm]]$kind %||% "identity"
      if (k_tr %in% c("log", "logit")) {
        inv_fn <- if (k_tr == "log") exp else stats::plogis
        d_inv <- if (k_tr == "log") function(x) exp(x) else function(x) { p <- stats::plogis(x); p * (1 - p) }
        lbl <- make.unique(names(par_hat), sep = "_")[j]
        if (!is.null(x_nodes) && !is.null(w_nodes)) {
          gx <- inv_fn(x_nodes[, j])
          m_o <- sum(w_nodes * gx)
          v_o <- sum(w_nodes * (gx - m_o)^2)
          sd_o <- if (is.finite(v_o) && v_o > 0) sqrt(v_o) else NA_real_
        } else {
          m_o <- inv_fn(sum_df$mean[j])
          sd_o <- if (is.finite(sum_df$sd[j])) abs(d_inv(sum_df$mean[j])) * sum_df$sd[j] else NA_real_
        }
        orig_rows[[length(orig_rows) + 1L]] <- data.frame(
          par = lbl,
          transform = k_tr,
          mean = m_o,
          sd = sd_o,
          q025 = inv_fn(sum_df$q025[j]),
          q500 = inv_fn(sum_df$q500[j]),
          q975 = inv_fn(sum_df$q975[j]),
          stringsAsFactors = FALSE
        )
      } else if (identical(k_tr, "ordered") && !(v_nm %in% seen_ordered)) {
        seen_ordered <- c(seen_ordered, v_nm)
        info_o <- tr_plan[[v_nm]]$info
        is_pos_o <- isTRUE(info_o$positive)
        tr_lbl <- if (is_pos_o) "positive_ordered" else "ordered"
        pos_v <- which(names(par_hat) == v_nm)
        out_idx <- unlist(info_o$blocks, use.names = FALSE)
        val0_v <- as.numeric(ir$values[[v_nm]])
        lbls_v <- if (length(val0_v) == 1L) v_nm else sprintf("%s[%d]", v_nm, out_idx)
        if (!is.null(x_nodes) && !is.null(w_nodes)) {
          G_mat <- t(apply(x_nodes[, pos_v, drop = FALSE], 1L, function(th_r) {
            value_tr$ordered$backward(as.numeric(th_r), val0_v, info_o)$x[out_idx]
          }))
          if (length(out_idx) == 1L) G_mat <- matrix(G_mat, ncol = 1L)
          for (ii in seq_along(out_idx)) {
            gx <- G_mat[, ii]
            m_o <- sum(w_nodes * gx)
            v_o <- sum(w_nodes * (gx - m_o)^2)
            sd_o <- if (is.finite(v_o) && v_o > 0) sqrt(v_o) else NA_real_
            qs_o <- weighted_q_orig(gx, w_nodes)
            orig_rows[[length(orig_rows) + 1L]] <- data.frame(
              par = lbls_v[ii], transform = tr_lbl, mean = m_o, sd = sd_o,
              q025 = qs_o[1L], q500 = qs_o[2L], q975 = qs_o[3L],
              stringsAsFactors = FALSE
            )
          }
        } else {
          th_v <- as.numeric(sum_df$mean[pos_v])
          x_o <- value_tr$ordered$backward(th_v, val0_v, info_o)$x[out_idx]
          J_o <- matrix(0.0, nrow = length(out_idx), ncol = length(pos_v))
          off_o <- 0L
          for (blk in info_o$blocks) {
            mb <- length(blk)
            th_b <- th_v[off_o + seq_len(mb)]
            Jb <- matrix(0.0, nrow = mb, ncol = mb)
            Jb[, 1L] <- if (is_pos_o) exp(th_b[1L]) else 1.0
            if (mb > 1L) {
              for (kk in 2L:mb) Jb[kk:mb, kk] <- exp(th_b[kk])
            }
            J_o[off_o + seq_len(mb), off_o + seq_len(mb)] <- Jb
            off_o <- off_o + mb
          }
          sd_vec_o <- if (!is.null(vcov_mat) && all(pos_v <= nrow(vcov_mat))) {
            V_sub <- vcov_mat[pos_v, pos_v, drop = FALSE]
            vo <- diag(J_o %*% V_sub %*% t(J_o))
            ifelse(!is.na(vo) & vo > 0, sqrt(vo), NA_real_)
          } else {
            rep(NA_real_, length(out_idx))
          }
          for (ii in seq_along(out_idx)) {
            m_o <- x_o[ii]
            sd_o <- sd_vec_o[ii]
            if (is_pos_o && is.finite(m_o) && m_o > 0 && is.finite(sd_o)) {
              se_log <- sd_o / m_o
              q_lo <- m_o * exp(-stats::qnorm(0.975) * se_log)
              q_hi <- m_o * exp(stats::qnorm(0.975) * se_log)
            } else {
              q_lo <- m_o - stats::qnorm(0.975) * sd_o
              q_hi <- m_o + stats::qnorm(0.975) * sd_o
            }
            orig_rows[[length(orig_rows) + 1L]] <- data.frame(
              par = lbls_v[ii], transform = tr_lbl, mean = m_o, sd = sd_o,
              q025 = q_lo, q500 = m_o, q975 = q_hi,
              stringsAsFactors = FALSE
            )
          }
        }
      }
    }
    if (length(orig_rows) == 0L) NULL else do.call(rbind, orig_rows)
  }
  summary_tab <- data.frame(
    par = names(par_hat),
    mean = as.numeric(par_hat),
    sd = se,
    q025 = as.numeric(par_hat) - stats::qnorm(0.975) * se,
    q500 = as.numeric(par_hat),
    q975 = as.numeric(par_hat) + stats::qnorm(0.975) * se,
    stringsAsFactors = FALSE
  )

  if (method == "elgm") {
    grid_is_mala <- identical(grid, "mala")
    if (!grid_is_mala && (!requireNamespace("aghq", quietly = TRUE) || !requireNamespace("mvQuad", quietly = TRUE))) {
      stop("jaba_fit(method = \"elgm\"): requires `aghq` and `mvQuad` packages (or use `grid = \"mala\"`)", call. = FALSE)
    }
    # 小維度 (d <= 2) 自動升為無負權重的乘積格點（除非使用者顯式指定 grid = "mala"）。預設 k = 3，不分維度（第十輪使用者決定）：科學組 D2 加做
    # （plans/science/results_D2_k3.md，3 題偏易的 2PL，外層 6 維）k = 4 沒有比較準：N 300 時 k = 3 平均低 0.022、
    # k = 4 低 0.044；N 1000 時 0.041 對 0.044。第九輪曾改成 6 維以下 k = 4，以前 d = 3 稀疏格點是 k = 4
    grid_eff <- if (grid_is_mala) "mala" else if (d <= 2L) "product" else grid
    k_eff <- if (is.null(k)) 3L else as.integer(k)
    if (!grid_is_mala && k_eff < 2L) {
      stop("jaba_fit(method = \"elgm\"): `k` must be >= 2 (use `method = \"map\"` for Gaussian Laplace at the mode)",
        call. = FALSE)
    }
    # 若 identity 參數有自然支撐界限（如 half_normal / uniform / T(L, U)），先映到無界 u 尺度再擺 AGHQ 格點或跑 MALA
    has_id_bounds <- any(is.finite(id_lower) | is.finite(id_upper))
    tr_u <- outer_transform(id_lower, id_upper)
    is_id_b <- is.finite(id_lower) | is.finite(id_upper)
    make_vg_lq_u <- function(lqb) {
      function(u_mat_c) {
        if (!is.matrix(u_mat_c)) u_mat_c <- matrix(as.numeric(u_mat_c), nrow = 1L)
        C_m <- nrow(u_mat_c)
        lp_v <- rep(-Inf, C_m)
        gr_m <- matrix(0.0, nrow = C_m, ncol = d)
        ok_r <- apply(u_mat_c, 1L, \(r) {
          all(is.finite(r)) &&
            !any(is_tr & abs(r) > 15.0) &&
            !any(is_id_b & (r < -25.0 | r > 20.0))
        })
        if (!any(ok_r)) return(list(lp = lp_v, grad = gr_m))
        idx_ok <- which(ok_r)
        u_sub <- u_mat_c[idx_ok, , drop = FALSE]
        x_sub <- matrix(0.0, nrow = length(idx_ok), ncol = d)
        for (ii in seq_along(idx_ok)) {
          x_sub[ii, ] <- tr_u$to_x(as.numeric(u_sub[ii, ]))
        }
        rx <- lqb$val_grad_fn(x_sub)
        for (ii in seq_along(idx_ok)) {
          if (is.finite(rx$lp[ii])) {
            uc <- as.numeric(u_sub[ii, ])
            cc <- idx_ok[ii]
            lp_v[cc] <- rx$lp[ii] + tr_u$log_jac(uc)
            gr_m[cc, ] <- rx$grad[ii, ] * tr_u$dx_du(uc) + tr_u$dlog_jac(uc)
          }
        }
        list(lp = lp_v, grad = gr_m)
      }
    }
    vg_lq_u <- if (!is.null(lq_batch_pre) && has_id_bounds) make_vg_lq_u(lq_batch_pre) else NULL
    if (has_id_bounds) {
      if (!is.null(vg_lq_u)) {
        last_ug <- new.env(parent = emptyenv())
        eval_1u <- function(u) {
          u_num <- as.numeric(u)
          if (!is.null(last_ug$u) && identical(last_ug$u, u_num)) return(last_ug$res)
          r1 <- vg_lq_u(matrix(u_num, nrow = 1L))
          res <- list(f = if (is.finite(r1$lp[1L])) -r1$lp[1L] else Inf, g = -as.numeric(r1$grad[1L, ]))
          last_ug$u <- u_num
          last_ug$res <- res
          res
        }
        fn_u <- function(u) eval_1u(u)$f
        gr_u <- function(u) eval_1u(u)$g
      } else {
        fn_u <- function(u) obj$fn(tr_u$to_x(u)) - tr_u$log_jac(u)
        gr_u <- function(u) as.vector(obj$gr(tr_u$to_x(u))) * tr_u$dx_du(u) - tr_u$dlog_jac(u)
      }
      u_lo <- ifelse(is_tr, -15, ifelse(is_id_b, if ((obj$env$backend %||% "") %in% lap_backends) -9.2 else -20, -Inf))
      u_hi <- ifelse(is_tr, 15, ifelse(is_id_b, 15, Inf))
      u_start <- pmin(pmax(tr_u$to_u(par_hat), u_lo + 1e-3), u_hi - 1e-3)
      fn_u_safe <- function(u) {
        v <- tryCatch(as.numeric(fn_u(u)), error = function(e) Inf)
        if (length(v) != 1L || !is.finite(v)) 1e12 else v
      }
      gr_u_safe <- function(u) {
        g <- tryCatch(as.numeric(gr_u(u)), error = function(e) rep(0, d))
        if (length(g) != d || any(!is.finite(g))) rep(0, d) else g
      }
      opt_u <- stats::nlminb(u_start, fn_u_safe, gr_u_safe,
        lower = u_lo, upper = u_hi, control = control[names(control) != "optimizer"])
      u_hat <- opt_u$par
      # 若原約束 MAP 落在邊界（例如 half_normal tau_hat ~ 0）導致初次編譯失敗，在無界內點 u_hat 重新編譯批次張量求值器！
      if (is.null(lq_batch_pre) && grid_is_mala && identical(obj$env$backend %||% "", "torch_laplace_quad")) {
        x_int <- stats::setNames(tr_u$to_x(u_hat), names(par_hat))
        lq_batch_pre <- tryCatch(
          lq_batch_build(obj, x_int, is_tr = is_tr, device = mala_device),
          error = function(e) NULL
        )
        if (!is.null(lq_batch_pre)) {
          vg_lq_u <- make_vg_lq_u(lq_batch_pre)
        }
      }
      H_bu <- NULL
      if (!is.null(vg_lq_u) && d > 0L) {
        u_num_h <- as.numeric(u_hat)
        h_fdu <- 1e-4 * pmax(1.0, abs(u_num_h))
        if (any(is_tr)) {
          h_fdu[is_tr] <- pmin(h_fdu[is_tr], 0.4 * pmax(0.0, 15.0 - abs(u_num_h[is_tr])))
        }
        if (any(is_id_b)) {
          h_fdu[is_id_b] <- pmin(h_fdu[is_id_b],
            0.4 * pmax(0.0, u_num_h[is_id_b] - (-25.0)),
            0.4 * pmax(0.0, 20.0 - u_num_h[is_id_b]))
        }
        if (all(h_fdu > 1e-10)) {
          P_fdu <- matrix(rep(u_num_h, each = 2L * d), nrow = 2L * d, ncol = d)
          for (jj in seq_len(d)) {
            P_fdu[2L * jj - 1L, jj] <- P_fdu[2L * jj - 1L, jj] + h_fdu[jj]
            P_fdu[2L * jj, jj]     <- P_fdu[2L * jj, jj]     - h_fdu[jj]
          }
          vg_fdu <- vg_lq_u(P_fdu)
          if (all(is.finite(vg_fdu$lp))) {
            g_fdu <- -vg_fdu$grad
            H_bu <- matrix(0.0, nrow = d, ncol = d)
            for (jj in seq_len(d)) {
              H_bu[, jj] <- (g_fdu[2L * jj - 1L, ] - g_fdu[2L * jj, ]) / (2.0 * h_fdu[jj])
            }
          }
        }
      }
      H_u <- if (!is.null(H_bu)) H_bu else lumos_fd_hessian_central(gr_u, u_hat)
      H_u_sym <- 0.5 * (H_u + t(H_u))
    } else {
      fn_u <- obj$fn
      gr_u <- obj$gr
      u_hat <- unname(par_hat)
      H_u_sym <- H_sym
    }
    # 確保格點／預條件曲率正定（若數值差分有微小負特徵值，做安全截斷並警告）
    ev_u <- eigen(H_u_sym, symmetric = TRUE)
    if (any(!is.finite(ev_u$values)) || min(ev_u$values) <= 1e-8) {
      warning("jaba_fit(method = \"elgm\"): posterior Hessian at mode is not strictly positive definite; regularizing grid scale",
        call. = FALSE)
      H_u_sym <- ev_u$vectors %*% diag(pmax(ev_u$values, 1e-4), d) %*% t(ev_u$vectors)
    }

    if (grid_is_mala) {
      if (!is.null(lis_S)) {
        stop("jaba_fit(grid = \"mala\"): `control$laplace_is` is only supported on quadrature grids", call. = FALSE)
      }
      Sigma_u <- lumos_pd_inverse(H_u_sym)
      fast_ef <- if (!has_id_bounds &&
          (obj$env$backend %||% "") %in% c("torch_outer", "torch_quad", "torch_enum", "torch_quad_enum") &&
          is.function(obj$env$eval_fn)) {
        obj$env$eval_fn
      } else {
        NULL
      }
      vg_mala <- function(u_mat_c) {
        C_m <- nrow(u_mat_c)
        lp_v <- rep(-Inf, C_m)
        gr_m <- matrix(0.0, nrow = C_m, ncol = d)
        for (cc in seq_len(C_m)) {
          uc <- as.numeric(u_mat_c[cc, ])
          if (any(!is.finite(uc)) || any(is_tr & abs(uc) > 15)) next
          if (!is.null(fast_ef)) {
            ev_c <- tryCatch({
              p_tc <- tt(uc)$requires_grad_(TRUE)
              val_c <- fast_ef(p_tc)
              g_tc <- torch::autograd_grad(val_c, p_tc)[[1L]]
              list(f = as.numeric(val_c$item()), g = as.numeric(g_tc$to(device = "cpu")))
            }, error = function(e) NULL)
          } else {
            ev_c <- tryCatch({
              fv <- as.numeric(fn_u(uc))
              if (!is.finite(fv)) NULL else list(f = fv, g = as.numeric(gr_u(uc)))
            }, error = function(e) NULL)
          }
          if (!is.null(ev_c) && is.finite(ev_c$f) && all(is.finite(ev_c$g))) {
            lp_v[cc] <- -ev_c$f
            gr_m[cc, ] <- -ev_c$g
          }
        }
        list(lp = lp_v, grad = gr_m)
      }
      nc_m <- as.integer(mala_chains %||% (if (!is.null(lq_batch_pre)) 16L else 8L))
      nw_m <- as.integer(mala_warmup %||% 100L)
      ns_m <- as.integer(mala_samples %||% 150L)
      ss_m <- as.numeric(mala_step_size %||% min(1.0, 1.4 / max(1, d^(1 / 6))))
      sd_m <- as.integer(mala_seed %||% 1L)
      res_mala <- if (!is.null(lq_batch_pre)) {
        lumos_batched_mala(
          init = unname(u_hat),
          n_chains = nc_m,
          n_warmup = nw_m,
          n_samples = ns_m,
          step_size = ss_m,
          precond = Sigma_u,
          init_sd = 0.25,
          par_names = make.unique(names(par_hat), sep = "_"),
          seed = sd_m,
          device = "cpu",
          val_grad_fn = if (has_id_bounds) vg_lq_u else lq_batch_pre$val_grad_fn,
          trace = mala_trace
        )
      } else {
        lumos_batched_mala(
          init = unname(u_hat),
          n_chains = nc_m,
          n_warmup = nw_m,
          n_samples = ns_m,
          step_size = ss_m,
          precond = Sigma_u,
          init_sd = 0.25,
          par_names = make.unique(names(par_hat), sep = "_"),
          seed = sd_m,
          device = mala_device %||% "cpu",
          val_grad_fn = vg_mala,
          trace = mala_trace
        )
      }
      # 攤平 [n_samples, n_chains, d] 為 [S_tot, d] 並統一回傳原 x 尺度陣列（draws 與 draws_mat 尺度一致）
      u_draws <- matrix(res_mala$draws, nrow = ns_m * nc_m, ncol = d)
      x_draws <- if (has_id_bounds) t(apply(u_draws, 1L, tr_u$to_x)) else u_draws
      if (d == 1L) x_draws <- matrix(x_draws, ncol = 1L)
      colnames(x_draws) <- make.unique(names(par_hat), sep = "_")
      x_draws_arr <- array(x_draws, dim = c(ns_m, nc_m, d),
        dimnames = list(NULL, NULL, colnames(x_draws)))

      q_mean <- colMeans(x_draws)
      q_sd <- apply(x_draws, 2L, stats::sd)
      qs_m <- apply(x_draws, 2L, stats::quantile, probs = c(0.025, 0.5, 0.975), names = FALSE)
      if (!is.matrix(qs_m)) qs_m <- matrix(qs_m, nrow = 3L)

      V_mala <- stats::cov(x_draws)
      V_mala <- 0.5 * (V_mala + t(V_mala))
      ev_m <- tryCatch(eigen(V_mala, symmetric = TRUE, only.values = TRUE)$values, error = function(e) -1)
      if (all(is.finite(ev_m)) && min(ev_m) > 1e-10 * max(1, max(ev_m))) {
        dimnames(V_mala) <- dimnames(vcov_mat)
        vcov_mat <- V_mala
      }
      summary_tab$mean <- as.numeric(q_mean)
      summary_tab$sd <- as.numeric(q_sd)
      summary_tab$q025 <- as.numeric(qs_m[1L, ])
      summary_tab$q500 <- as.numeric(qs_m[2L, ])
      summary_tab$q975 <- as.numeric(qs_m[3L, ])
      rhat_v <- as.numeric(res_mala$summary$rhat)
      ess_v <- as.numeric(res_mala$summary$ess)
      summary_tab$rhat <- rhat_v
      summary_tab$ess <- ess_v

      w_eq <- rep(1 / nrow(x_draws), nrow(x_draws))
      summary_orig <- build_summary_orig(summary_tab, x_nodes = x_draws, w_nodes = w_eq)

      u_mean <- colMeans(u_draws)
      u_sd <- apply(u_draws, 2L, stats::sd)
      u_skew <- vapply(seq_len(d), \(j) {
        if (is.finite(u_sd[j]) && u_sd[j] > 0) mean((u_draws[, j] - u_mean[j])^3) / (u_sd[j]^3) else NA_real_
      }, numeric(1))
      names(u_skew) <- colnames(x_draws)
      has_improper <- any(vapply(ir$decls, \(dd) dd$type == "stoch" && dd$dist %in% c("dflat", "dhalfflat"), logical(1)))
      lml_lap <- if (has_improper) NA_real_ else {
        -as.numeric(fn_u(u_hat)) + 0.5 * d * log(2 * pi) - 0.5 * as.numeric(determinant(H_u_sym, logarithm = TRUE)$modulus)
      }
      weight_cancel <- 1.0
      max_rhat_m <- if (any(is.finite(rhat_v))) max(rhat_v, na.rm = TRUE) else NA_real_
      min_ess_m <- if (any(is.finite(ess_v))) min(ess_v, na.rm = TRUE) else NA_real_
      elgm_diag <- list(
        grid = "mala",
        rule = if (!is.null(lq_batch_pre)) "precond_batched_mala_tensor" else "precond_batched_mala",
        batched_tensor = !is.null(lq_batch_pre),
        diag_tau = isTRUE(lq_batch_pre$is_diag_tau),
        k = NA_integer_,
        n_nodes = nrow(x_draws),
        n_chains = nc_m,
        n_warmup = nw_m,
        n_samples = ns_m,
        accept_rate = res_mala$accept_rate,
        step_size = res_mala$step_size,
        max_rhat = max_rhat_m,
        min_ess = min_ess_m,
        log_ml_laplace = lml_lap,
        log_ml_check = NA_real_,
        weight_cancel = 1.0,
        neg_weight_mass = 0.0,
        improper_prior = has_improper,
        skewness = u_skew,
        laplace_is = NULL
      )
      mcmc_info <- list(
        draws = x_draws_arr,
        draws_mat = x_draws,
        draws_u = if (has_id_bounds) res_mala$draws else NULL,
        summary = res_mala$summary,
        accept_rate = res_mala$accept_rate,
        step_size = res_mala$step_size,
        n_chains = nc_m,
        n_warmup = nw_m,
        n_samples = ns_m,
        elapsed = res_mala$elapsed
      )
    } else {
    lis <- NULL
    if (!is.null(lis_S)) {
      inner_obj <- obj$env$fast_laplace %||% obj
      if (!is.function(inner_obj$is_check)) {
        stop(sprintf("jaba_fit(method = \"elgm\"): control$laplace_is needs the block-diagonal torch Laplace backend (this fit uses %s)",
          obj$env$backend %||% "another backend"), call. = FALSE)
      }
      lis <- new.env(parent = emptyenv())
      lis$k_max <- -Inf
      lis$n_high <- 0L
      lis$delta <- numeric()
      # 每個格點用同一個種子（共同亂數）：格點之間的 Δ 差比較穩
      delta_at <- function(u) {
        x <- if (has_id_bounds) tr_u$to_x(u) else u
        r <- inner_obj$is_check(as.numeric(x), S = lis_S)
        lis$k_max <- max(lis$k_max, r$pareto_k, na.rm = TRUE)
        lis$n_high <- max(lis$n_high, sum(r$pareto_k > r$k_threshold, na.rm = TRUE))
        lis$delta <- c(lis$delta, r$delta)
        r$delta
      }
      lis$delta_mode <- delta_at(u_hat)
    }
    ff <- list(
      fn = if (is.null(lis)) function(u) -fn_u(u) else function(u) -fn_u(u) + delta_at(u),
      gr = function(u) -gr_u(u),
      he = function(u) -lumos_fd_hessian_central(gr_u, u)
    )
    sparse_rule <- getOption("jaba.sparse_rule", "nHe")
    basegrid <- if (grid_eff == "sparse") {
      mvQuad::createNIGrid(d, sparse_rule, k_eff, "sparse")
    } else {
      mvQuad::createNIGrid(d, "GHe", k_eff, level.trans = FALSE)
    }
    optres <- list(ff = ff, mode = unname(u_hat), hessian = H_u_sym, convergence = opt$convergence)
    quad <- grid_normalize(optres, k = k_eff, basegrid = basegrid, cores = 1L)
    nw <- quad$nodesandweights
    raw_lnc <- quad$lognormconst
    # log_ml 的誤差提示：control$elgm_check = TRUE 時用 k + 1 再算一次（只有外層格點，內層照舊）。
    # 只當量級看，可能低估：6 維模型（LSAT7 前 3 題）稀疏 k = 3、4 只差 1.5e-4，但對乘積格點的參考都低 0.028 以上；
    # k = 4 對 k = 5 差 0.015，量級較接近（review_r9 §3.1）。負權重從 k = 2 就有，不能拿來排除 k = 5。
    # 預設不做：6 維時 k = 4 加上 k = 5 的檢查，時間是 k = 3 的 4.1 倍（第九輪，spec_B）
    do_check <- isTRUE(elgm_check)
    log_ml_check <- NA_real_
    if (do_check) {
      basegrid_chk <- if (grid_eff == "sparse") {
        mvQuad::createNIGrid(d, sparse_rule, k_eff + 1L, "sparse")
      } else {
        mvQuad::createNIGrid(d, "GHe", k_eff + 1L, level.trans = FALSE)
      }
      quad_chk2 <- grid_normalize(optres, k = k_eff + 1L, basegrid = basegrid_chk, cores = 1L)
      log_ml_check <- raw_lnc - quad_chk2$lognormconst
    }

    # 若有任何平坦/不當先驗（dflat / dhalfflat），邊際概似 log p(y) 無意義，設為 NA（對齊 GLOSSARY.md）
    has_improper <- any(vapply(ir$decls, \(dd) dd$type == "stoch" && dd$dist %in% c("dflat", "dhalfflat"), logical(1)))
    log_normconst <- if (has_improper) NA_real_ else raw_lnc

    w_post <- nw$weights * exp(nw$logpost - raw_lnc)
    weight_cancel <- sum(abs(w_post)) / max(1e-300, abs(sum(w_post)))
    if (is.finite(weight_cancel) && weight_cancel > 10) {
      warning(sprintf(paste0("jaba_fit(method = \"elgm\"): sparse-grid weight cancellation ratio is %.1f (> 10): the grid ",
        "has large negative weights. The ratio describes the grid; it is not a measure of the error in log_ml or ",
        "the posterior summaries"),
        weight_cancel), call. = FALSE)
    }

    u_mat <- as.matrix(nw[, paste0("theta", seq_len(d)), drop = FALSE])
    x_mat <- if (has_id_bounds) t(apply(u_mat, 1L, tr_u$to_x)) else u_mat
    if (d == 1L) x_mat <- matrix(x_mat, ncol = 1L)

    q_mean <- as.numeric(crossprod(w_post, x_mat))
    q_var <- as.numeric(crossprod(w_post, sweep(x_mat, 2L, q_mean, "-")^2))
    if (any(is.na(q_var) | q_var <= 0)) {
      warning("jaba_fit(method = \"elgm\"): non-positive quadrature posterior variance encountered (sparse-grid negative weights); setting affected SDs to NA",
        call. = FALSE)
    }
    q_sd <- ifelse(!is.na(q_var) & q_var > 0, sqrt(q_var), NA_real_)

    # 真實非對稱後驗分位數：在無界 u 尺度計算三階偏態 Cornish–Fisher 分位數（若有正權重乘積格點則用精確邊際加權經驗/樣條分位數），再映回 x 尺度
    u_mean <- as.numeric(crossprod(w_post, u_mat))
    u_var <- as.numeric(crossprod(w_post, sweep(u_mat, 2L, u_mean, "-")^2))
    q025 <- rep(NA_real_, d)
    q500 <- rep(NA_real_, d)
    q975 <- rep(NA_real_, d)
    cf_q <- function(mu_j, sd_j, skew_j, probs = c(0.025, 0.5, 0.975)) {
      z <- stats::qnorm(probs)
      sk <- max(min(skew_j, 2.0), -2.0)
      mu_j + sd_j * (z + ((z^2 - 1) / 6) * sk)
    }
    for (j in seq_len(d)) {
      if (is.finite(u_var[j]) && u_var[j] > 0) {
        sd_uj <- sqrt(u_var[j])
        m3_uj <- sum(w_post * (u_mat[, j] - u_mean[j])^3)
        sk_uj <- m3_uj / (sd_uj^3)
        uq <- cf_q(u_mean[j], sd_uj, sk_uj)
        # 若為正權重格點且節點數足夠（>= 5），在節點上用單調 PCHIP/線性插值平滑 CDF 修正尾端
        if (all(w_post >= 0) && length(unique(round(u_mat[, j], 10))) >= 5L) {
          ag <- stats::aggregate(w_post, by = list(u = round(u_mat[, j], 10)), FUN = sum)
          ag <- ag[order(ag$u), , drop = FALSE]
          ag$w <- ag$x / sum(ag$x)
          cdf_mid <- cumsum(ag$w) - 0.5 * ag$w
          if (min(cdf_mid) <= 0.025 && max(cdf_mid) >= 0.975) {
            uq <- stats::approx(cdf_mid, ag$u, xout = c(0.025, 0.5, 0.975), rule = 2)$y
          }
        }
        if (has_id_bounds) {
          u_tmp <- u_mean
          xq <- vapply(uq, \(uv) { u_tmp[j] <- uv; tr_u$to_x(u_tmp)[j] }, numeric(1))
        } else {
          xq <- uq
        }
        q025[j] <- xq[1L]
        q500[j] <- xq[2L]
        q975[j] <- xq[3L]
      }
    }
    # 更新 vcov 為正權重後驗共變異矩陣（若正定），讓 torch_draws 與 ELGM 後驗尺度一致
    if (all(!is.na(q_sd))) {
      xc <- sweep(x_mat, 2L, q_mean, "-")
      V_quad <- crossprod(xc, xc * w_post)
      V_quad <- 0.5 * (V_quad + t(V_quad))
      ev_q <- tryCatch(eigen(V_quad, symmetric = TRUE, only.values = TRUE)$values, error = function(e) -1)
      if (all(is.finite(ev_q)) && min(ev_q) > 1e-10 * max(1, max(ev_q))) {
        dimnames(V_quad) <- dimnames(vcov_mat)
        vcov_mat <- V_quad
      }
    }
    summary_tab$mean <- q_mean
    summary_tab$sd <- q_sd
    summary_tab$q025 <- q025
    summary_tab$q500 <- q500
    summary_tab$q975 <- q975
    summary_orig <- build_summary_orig(summary_tab, x_nodes = x_mat, w_nodes = w_post)

    # 記錄 ELGM 後驗格點形狀與偏態診斷（特別監控 log 變異成分左長尾偏態，對齊 GLOSSARY.md）
    u_skew <- rep(NA_real_, d)
    for (j in seq_len(d)) {
      if (is.finite(u_var[j]) && u_var[j] > 0) {
        u_skew[j] <- sum(w_post * (u_mat[, j] - u_mean[j])^3) / (u_var[j]^1.5)
      }
    }
    names(u_skew) <- make.unique(names(par_hat), sep = "_")
    elgm_diag <- list(
      grid = grid_eff,
      rule = if (grid_eff == "sparse") sparse_rule else "GHe",
      k = as.integer(k_eff),
      n_nodes = nrow(nw),
      log_ml_check = log_ml_check,
      weight_cancel = weight_cancel,
      neg_weight_mass = sum(abs(w_post[w_post < 0])),
      improper_prior = has_improper,
      skewness = u_skew,
      laplace_is = if (!is.null(lis)) list(S = lis_S, delta_mode = lis$delta_mode, delta_range = range(lis$delta),
        pareto_k_max = lis$k_max, n_high_k_max = lis$n_high)
    )
    }
  } else {
    summary_orig <- build_summary_orig(summary_tab)
  }

  rep <- obj$report(par_hat)
  elapsed <- proc.time()[["elapsed"]] - t0

  structure(list(
    method = method,
    par = par_hat,
    nll = opt$objective,
    convergence = opt$convergence,
    max_grad = max_grad,
    pd_hess = pd_hess,
    cond_number = cond_number,
    boundary_flag = boundary_flag,
    discrimination_bound = if (!is.null(disc_info)) list(vars = disc_info$vars, bound = disc_info$bound,
      lower = lower[disc_info$idx], upper = upper[disc_info$idx]) else NULL,
    boundary_reason = boundary_reason,
    weight_cancel = weight_cancel,
    elgm_diag = elgm_diag,
    summary = summary_tab,
    summary_orig = summary_orig,
    vcov = vcov_mat,
    quad = quad,
    mcmc = mcmc_info,
    log_normconst = log_normconst,
    log_ml = log_normconst,
    report = rep,
    objective = obj,
    backend = obj$env$backend %||% attr(obj, "backend") %||% NA_character_,
    structure_class = jt_classify_safe(ir),
    quad_check = quad_chk,
    optimizer = opt$optimizer %||% "nlminb",
    iterations = opt$iterations,
    evaluations = opt$evaluations,
    elapsed = elapsed
  ), class = "jaba_torch_fit")
}

#' @importFrom generics fit
#' @export
generics::fit

#' Fit a jaba model blueprint using pure torch (luz-style: `jaba({ ... }) |> fit(data)`)
#'
#' @param object A model blueprint from [jaba()] or [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param method One of `"elgm"` (default), `"mala"` (alias for `method = "elgm", grid = "mala"`), `"map"`, `"ml"`, or `"gva"` (`"gvem"` is accepted as an alias).
#' @param inits Optional named list of starting values.
#' @param k Quadrature order per dimension for outer ELGM (`method = "elgm"`). Default `NULL` selects `k = 3L`.
#' @param grid Outer integration/sampling mode: `"sparse"` (default), `"product"`, or `"mala"` (Full-Covariance Preconditioned Batched MALA via [lumos::lumos_batched_mala()]).
#' @param points Optional inner quadrature points per dimension for `|> integrate()`.
#' @param adaptive Logical; adaptive inner quadrature? Default `TRUE`.
#' @param lower,upper Optional box bounds passed to [stats::nlminb()].
#' @param control Control list passed to [stats::nlminb()].
#' @param coords Optional named list of coordinate vectors (DSL v2).
#' @param inference Optional named list overriding latent-variable inference strategies (DSL v2).
#' @param ... Extra arguments forwarded to [jaba_gva()] when `method = "gva"`.
#' @return An object of class `jaba_torch_fit`.
#' @export
fit.jaba_dsl <- function(object, data, method = c("elgm", "mala", "map", "ml", "gva", "gvem"), inits = list(),
                         k = 3L, grid = c("sparse", "product", "mala"), points = NULL,
                         adaptive = TRUE, lower = NULL, upper = NULL,
                         control = list(iter.max = 1000L, eval.max = 2000L),
                         coords = NULL, inference = NULL, ...) {
  jaba_fit(object, data = data, method = method, inits = inits, k = k, grid = grid,
    points = points, adaptive = adaptive, lower = lower, upper = upper, control = control,
    coords = coords, inference = inference, ...)
}

#' @rdname fit.jaba_dsl
#' @export
fit.jaba_check_result <- function(object, method = c("elgm", "mala", "map", "ml", "gva", "gvem"),
                                  k = 3L, grid = c("sparse", "product", "mala"), points = NULL,
                                  adaptive = TRUE, lower = NULL, upper = NULL,
                                  control = list(iter.max = 1000L, eval.max = 2000L), ...) {
  jaba_fit(object$model, data = object$data, method = method, inits = object$inits,
    k = k, grid = grid, points = points, adaptive = adaptive,
    lower = lower, upper = upper, control = control,
    coords = object$coords, inference = object$inference, ...)
}

#' @export
print.jaba_torch_fit <- function(x, ...) {
  if (identical(x$method, "gva") || identical(x$method, "gvem")) {
    cat(sprintf("jaba_torch_fit (gva, %s/%s/%s, se = %s): ELBO = %.4f, max_grad = %.2g, convergence = %d, %.2f s\n",
      x$variational$cov_type %||% "full", x$variational$rule %||% "auto",
      x$variational$optimizer %||% "newton", x$variational$se_type %||% "schur",
      x$elbo, x$max_grad %||% NA_real_, x$convergence, x$elapsed))
  } else if (identical(x$method, "elgm") && identical(x$elgm_diag$grid, "mala")) {
    ed <- x$elgm_diag
    cat(sprintf("jaba_torch_fit (elgm/mala, %d chains x %d samples = %d draws, acc = %.2f, max Rhat = %.3f, min ESS = %.0f): -logMode = %.4f, convergence = %d, %.2f s\n",
      ed$n_chains, ed$n_samples, ed$n_nodes, ed$accept_rate, ed$max_rhat, ed$min_ess,
      x$nll, x$convergence, x$elapsed))
  } else if (identical(x$method, "elgm") && is.finite(x$log_normconst %||% NA_real_)) {
    cat(sprintf("jaba_torch_fit (elgm): log_ml = %.4f, -logMode = %.4f, convergence = %d, %.2f s\n",
      x$log_normconst, x$nll, x$convergence, x$elapsed))
    ed <- x$elgm_diag
    if (!is.null(ed)) {
      chk <- ed$log_ml_check %||% NA_real_
      cat(sprintf(paste0("  Outer integration: %s grid, level %d (%d nodes). Levels 1 to 3 have the same order of error as ",
        "the Laplace approximation (about 1/n), levels 4 and 5 about 1/n^2.\n"), ed$grid, ed$k, ed$n_nodes))
      if (is.finite(chk)) {
        cat(sprintf("  k vs k+1 difference (indicative; may understate the error): %.2g (level %d minus level %d).\n",
          chk, ed$k, ed$k + 1L))
      } else if (ed$k <= 4L) {
        cat(paste0("  ELGM log_ml at k <= 4 can be too low. In a simulation with 3 easy items, k = 3 was too low by 0.022 ",
          "on average at N = 300 and 0.041 at N = 1000 (off by more than 0.03: 13% at N = 300 and 82% at N = 1000), ",
          "and k = 4 was not better. ",
          "control = list(elgm_check = TRUE) reports the difference to level k + 1 (indicative only).\n"))
      }
      if (ed$k <= 4L) cat("  Posterior SDs may be too small; use torch_draws(source = \"sir\") for accurate SDs.\n")
    }
  } else {
    cat(sprintf("jaba_torch_fit (%s): -logObj = %.4f, convergence = %d, %.2f s\n",
      x$method, x$nll, x$convergence, x$elapsed))
  }
  if (isTRUE(x$boundary_flag) && nzchar(x$boundary_reason %||% "")) {
    cat(sprintf("  [flag] %s\n", x$boundary_reason))
  }
  print(x$summary, digits = 4, row.names = FALSE)
  invisible(x)
}

#' @export
summary.jaba_torch_fit <- function(object, ...) {
  object$summary
}

#' @export
coef.jaba_torch_fit <- function(object, ...) {
  object$par
}

#' @export
logLik.jaba_torch_fit <- function(object, ...) {
  structure(-object$nll, df = length(object$par), class = "logLik")
}

# q 點對 2q 點的求積檢查（2026-12-13，探測 D 格）。只對乘積 Gauss-Hermite（沒給固定格點時）做。
# 在估計值上重建目標函數（新的自適應中心），各用 q 與 q2 點算一次：
#   |nll_fit - nll_q| 大：擬合時凍結的中心過時，回報的 nll 不是真的
#   |nll_q - nll_q2| 大：q 點的求積誤差大，估計值可能在利用求積誤差
# 門檻 tol = 0.1（對數概似單位）。理由：概似比檢定 1 個自由度的臨界值是對數概似差 1.92，0.1 遠小於它，
# 不會改變推論；探測裡正常的格子 q 對 2q 的差最大 1.4e-2（D d = 2，10 點），不會誤報。
# q2 = 2q，但每單位節點數超過 20000 時降到 q2^d <= 20000 的最大值（d = 4 時 11 點，d = 5 時 7 點）
quad_stability_check <- function(model, data, inits, bayes, adaptive, par_hat, nll_fit, qi, tol = 0.1,
                                 coords = NULL, inference = NULL) {
  if (is.null(qi) || !qi$rule %in% c("product", "stroud7") || !is.finite(nll_fit)) return(NULL)
  d <- qi$d_u
  # 非乘積的規則（只有測試用的 Stroud）拿預設點數的乘積規則來比
  q <- if (identical(qi$rule, "product")) as.integer(qi$points) else as.integer(default_quad_points(d))
  q2 <- 2L * q
  while (q2^d > 20000 && q2 > q + 1L) q2 <- q2 - 1L
  if (q2 <= q) return(NULL)
  nll_at <- function(pts) {
    ob <- suppressMessages(as_objective(model, data, inits = inits, bayes = bayes, points = pts,
      adaptive = adaptive, he_mode = "none", coords = coords, inference = inference))
    # 新物件的內層 laplace() 值從 0 起（torch_laplace_prog.R 的 cache$u），θ 的中心若直接凍結在那裡就放錯地方，
    # 檢查會誤報（第十輪 M_B：擬合值 46481.1979，換新中心 10 點 46483.1674，20 點 46481.2022）。
    # 先像擬合一樣把中心換到 par_hat 的眾數上，換到不再移動（同 lq_attach_unit_ll 的迴圈）
    if (is.function(ob$refresh_centers)) {
      for (r in seq_len(20L)) {
        sh <- tryCatch(as.numeric(ob$refresh_centers(par_hat))[1], error = function(e) NA_real_)
        if (!is.finite(sh) || sh < 1e-8) break
      }
    }
    tryCatch(as.numeric(ob$fn(par_hat)), error = function(e) NA_real_)
  }
  nll_q <- nll_at(q)
  nll_q2 <- nll_at(q2)
  ok <- is.finite(nll_q) && is.finite(nll_q2) && abs(nll_fit - nll_q) <= tol && abs(nll_q - nll_q2) <= tol
  list(ok = ok, q = q, q2 = q2, nll_fit = nll_fit, nll_q = nll_q, nll_2q = nll_q2,
    diff_q_fit = nll_q - nll_fit, diff_2q_q = nll_q2 - nll_q, tol = tol)
}


# 鑑別度：在離散觀測（bernoulli、binomial、類別、序位、poisson 等，logit、probit、log 連結）的線性預測式裡和
# integrate() 變數相乘的外層參數，例如 a[item] * theta[person]、多維時的負荷量。常態等連續觀測不加：那裡的負荷量
# 單位是 y 的單位，可以是任何大小，也沒有分離讓它發散（科學組 review_r4 §4.1：常態因素模型 lam = 20 到 35 被截在 10）。
# 回傳它們在外層參數向量裡的位置與尺度上的上下界（identity：±bound；log 轉換：上界 log(bound)）
discrete_obs_families <- c("bernoulli", "binomial", "categorical", "ordered_logistic", "ordered_probit",
  "partial_credit", "poisson", "negative_binomial", "zero_inflated_poisson",
  "dbern", "dbin", "dcat", "dpois", "dnegbin")

discrimination_bounds <- function(model, ir, par_nms, tr_plan, bound = 10) {
  if (!is.finite(bound) || bound <= 0) return(NULL)
  if (!inherits(model, "jaba_dsl") || is.null(ir)) return(NULL)
  sr <- ir$layer$vars$sr
  if (length(sr) == 0L) return(NULL)
  stmts <- as.list(model$expr)
  if (length(stmts) > 0L && identical(stmts[[1]], as.name("{"))) stmts <- stmts[-1]
  rhs <- lapply(stmts, function(s) {
    if (!is.call(s) || length(s) < 3) return(NULL)
    # 決定性式子的右邊不是分配，不剝管線（cut_peel 會把 sigma * z 剝成 sigma）
    if (identical(s[[1]], as.name("<-"))) s[[3]] else cut_peel(s[[3]])$dist
  })
  lhs <- vapply(stmts, function(s) if (is.call(s) && length(s) >= 3) paste(all.vars(s[[2]])[1], "") else "", character(1))
  lhs <- trimws(lhs)
  is_det <- vapply(stmts, function(s) is.call(s) && identical(s[[1]], as.name("<-")), logical(1))
  is_obs <- vapply(seq_along(stmts), function(k) {
    s <- stmts[[k]]
    r <- rhs[[k]]
    is.call(s) && identical(s[[1]], as.name("~")) && is.call(r) && is.name(r[[1]]) &&
      as.character(r[[1]]) %in% discrete_obs_families && isTRUE(ir$vars[[lhs[k]]]$data)
  }, logical(1))
  if (!any(is_obs)) return(NULL)
  # 進入離散觀測的式子：離散觀測本身，加上（遞迴）被它們用到的決定性式子
  use_k <- which(is_obs)
  repeat {
    used <- unique(unlist(lapply(rhs[use_k], all.vars)))
    add <- setdiff(which(is_det & lhs %in% used), use_k)
    if (length(add) == 0L) break
    use_k <- c(use_k, add)
  }
  # integrate() 變數經過決定性式子傳下去的名稱也算（例如 eta <- a * theta）
  carry <- sr
  repeat {
    new <- setdiff(lhs[is_det & vapply(rhs, function(r) !is.null(r) && any(all.vars(r) %in% carry), logical(1))], carry)
    if (length(new) == 0L) break
    carry <- c(carry, new)
  }
  cand <- unique(par_nms)
  mult <- unique(unlist(lapply(rhs[use_k], function(r) if (is.null(r)) character() else paired_names(r, "*", carry, cand))))
  mult <- setdiff(mult, sr)
  if (length(mult) == 0L) return(NULL)
  idx <- integer()
  lo <- numeric()
  up <- numeric()
  lab <- character()
  for (nm in mult) {
    kind <- tr_plan[[nm]]$kind %||% "identity"
    pos <- which(par_nms == nm)
    if (kind == "identity") {
      lo <- c(lo, rep(-bound, length(pos)))
      up <- c(up, rep(bound, length(pos)))
    } else if (kind == "log") {
      lo <- c(lo, rep(-Inf, length(pos)))
      up <- c(up, rep(log(bound), length(pos)))
    } else {
      next
    }
    idx <- c(idx, pos)
    lab <- c(lab, if (length(pos) == 1L) nm else sprintf("%s[%d]", nm, seq_along(pos)))
  }
  if (length(idx) == 0L) return(NULL)
  list(idx = idx, lower = lo, upper = up, label = lab, bound = bound, vars = mult)
}

# integrate() 目標函數的精確 Hessian（第五輪）。求積中心固定時，目標函數是光滑的有限和，對梯度再反傳一次就是精確的
# Hessian（D 格 d = 3：3.0 秒，中央差分 12.9 秒，SE 最大相對差 1.5e-6）。只用在求積的後端（Laplace 的內層眾數
# 不能直接反傳）。先用一個隨機方向的中央差分 H v 驗證（2 次梯度），差太多就改用差分並說明原因，不靜靜地換
quad_exact_hessian <- function(obj, par, tol = 1e-4) {
  if (!(obj$env$backend %||% "") %in% c("torch_quad", "torch_quad_enum")) return(NULL)
  ef <- obj$env$eval_fn
  if (!is.function(ef)) return(NULL)
  torch_state$used <- TRUE
  # 只給測試用：故意弄壞 H，確認抽查會擋下來並改用差分
  perturb <- if (isTRUE(getOption("jaba.torch.test_break_hessian"))) function(H) {
    H[, 1] <- H[, 1] * 1.01
    H
  }
  lumos_exact_hessian(ef, obj$gr, par, tol = tol, label = "jaba_fit", perturb = perturb)
}

# lkj_corr() 的起始值：模型裡的 R 是由典型偏相關 R_cpc 算出來的決定性變數，給 inits$R（相關矩陣）以前會被靜靜忽略。
# 換成 R_cpc：L = chol(R) 的下三角，z[r, c] = L[r, c] / sqrt(1 - sum_{m < c} L[r, m]^2)，u = (z + 1) / 2，
# 順序和 jaba.ir 的 dsl_lkj 一樣（先列後欄的下三角）
lkj_inits <- function(model, inits) {
  if (!inherits(model, "jaba_dsl") || length(inits) == 0L) return(inits)
  stmts <- as.list(model$expr)
  if (length(stmts) > 0L && identical(stmts[[1]], as.name("{"))) stmts <- stmts[-1]
  for (s in stmts) {
    if (!(is.call(s) && identical(s[[1]], as.name("~")) && length(s) == 3L && is.name(s[[2]]))) next
    r <- cut_peel(s[[3]])$dist
    if (!(is.call(r) && identical(r[[1]], as.name("lkj_corr")))) next
    v <- as.character(s[[2]])
    R <- inits[[v]]
    if (is.null(R)) next
    if (!is.matrix(R) || nrow(R) != ncol(R) || nrow(R) < 2L || !isSymmetric(unname(R)) || any(abs(diag(R) - 1) > 1e-8)) {
      stop(sprintf("jaba: `inits$%s` for lkj_corr() must be a correlation matrix", v), call. = FALSE)
    }
    L <- tryCatch(t(chol(R)), error = function(e) NULL)
    if (is.null(L)) stop(sprintf("jaba: `inits$%s` for lkj_corr() is not positive definite", v), call. = FALSE)
    K <- nrow(R)
    pairs <- which(lower.tri(diag(K)), arr.ind = TRUE)
    pairs <- pairs[order(pairs[, 1], pairs[, 2]), , drop = FALSE]
    z <- apply(pairs, 1, function(rc) {
      rr <- rc[1]
      cc <- rc[2]
      L[rr, cc] / sqrt(1 - sum(L[rr, seq_len(cc - 1L)]^2))
    })
    inits[[paste0(v, "_cpc")]] <- (pmin(pmax(z, -1 + 1e-6), 1 - 1e-6) + 1) / 2
    inits[[v]] <- NULL
  }
  inits
}

