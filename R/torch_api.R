# PyMC 風格唯一介面與 6 道建構期靜態防呆：jaba_check()、as_objective()、jaba_fit()

#' @rawNamespace import(jaba.ir, except = c(jaba))
#' @import lumos
NULL

#' @importFrom jaba.ir jaba_model
#' @export
jaba.ir::jaba_model

#' Run 6 fail-fast static checks on a jaba_model() + data before fitting
#'
#' @param model A model from [jaba_model()].
#' @param data Named list or data.frame of observed data and sizes.
#' @param inits Optional named list of starting values.
#' @return Invisibly, a `jaba_check_result` list.
#' @export
jaba_check <- function(model, data, inits = list()) {
  if (!inherits(model, "jaba_dsl")) {
    stop("jaba_check: `model` must be created with jaba_model()", call. = FALSE)
  }
  model <- dsl_strip_outer(model)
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
    jaba.ir::dsl_translate(model, data),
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
  ir <- jaba.ir::ir_compile(tr$code, c(data_used, const_used), inits = inits)

  # 2. 缺漏先驗檢查（所有非觀測、非決定性變數都必須有 ~ 宣告）
  no_prior <- names(Filter(\(v) !isTRUE(v$data) && !isTRUE(v$defined), ir$vars))
  if (length(no_prior) > 0L) {
    stop(sprintf("jaba_check: parameter `%s` has no prior distribution (~); every unknown parameter must have a prior",
      no_prior[1L]), call. = FALSE)
  }

  # 2b. 驗證使用者提供的 inits 名稱（攔截拼字錯誤）
  valid_init_targets <- unique(c(names(ir$vars), names(tr$fix)))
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

  # 檢查 inits 數值合法性、維度與支撐域
  for (nm in intersect(user_init_names, names(ir$vars))) {
    if (isTRUE(ir$vars[[nm]]$data)) next
    iv <- inits[[nm]]
    if (!is.numeric(iv)) {
      stop(sprintf("jaba_check: `inits$%s` must be numeric", nm), call. = FALSE)
    }
    if (any(is.nan(iv) | is.infinite(iv))) {
      stop(sprintf("jaba_check: `inits$%s` contains NaN or Inf", nm), call. = FALSE)
    }
    exp_dims <- ir$vars[[nm]]$dims
    if (!is.null(exp_dims) && length(iv) != prod(exp_dims)) {
      stop(sprintf("jaba_check: `inits$%s` has length %d, expected %d (%s)",
        nm, length(iv), as.integer(prod(exp_dims)), paste(exp_dims, collapse = " x ")), call. = FALSE)
    }
    iv_ok <- iv[!is.na(iv)]
    sup_nm <- var_support[[nm]] %||% "other"
    if (identical(sup_nm, "positive") && any(iv_ok <= 0)) {
      stop(sprintf("jaba_check: starting values in `inits$%s` must be strictly positive (> 0)", nm), call. = FALSE)
    }
    if (identical(sup_nm, "unit") && any(iv_ok <= 0 | iv_ok >= 1)) {
      stop(sprintf("jaba_check: starting values in `inits$%s` must lie strictly in (0, 1)", nm), call. = FALSE)
    }
    if (identical(sup_nm, "pd") && length(exp_dims) == 2L && exp_dims[1L] == exp_dims[2L] && !anyNA(iv)) {
      m_iv <- matrix(as.numeric(iv), exp_dims[1L], exp_dims[2L])
      ch_ok <- tryCatch({ chol(0.5 * (m_iv + t(m_iv))); TRUE }, error = function(e) FALSE)
      if (!ch_ok) {
        stop(sprintf("jaba_check: starting matrix `inits$%s` is not positive definite", nm), call. = FALSE)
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
              k_max <- cdm[length(cdm)] + 1L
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
    mz <- jaba.ir::marg_setup(ir, marg_vars[1L])
    if (!isTRUE(mz$multi)) {
      C <- mz$n_class
      make_sym_seq <- function(v) {
        sup <- var_support[[v]] %||% "real"
        raw_s <- seq(-0.4, 0.4, length.out = C)
        if (identical(sup, "positive")) return(exp(raw_s))
        if (identical(sup, "unit")) {
          # 若為 ddirch 單純形，回傳正且和為 1 的微擾向量；若為 dbeta，回傳 (0, 1) 內微擾值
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
          if (v %in% names(inits) || isTRUE(ir$vars[[v]]$data)) next
          dims <- ir$vars[[v]]$dims
          s_vec <- make_sym_seq(v)
          if (length(dims) == 1L && dims[1L] == C) {
            symmetry_inits[[v]] <- s_vec
          } else if (length(dims) == 2L && dims[2L] == C) {
            symmetry_inits[[v]] <- matrix(rep(s_vec, each = dims[1L]),
              nrow = dims[1L], ncol = C)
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
    layers = tr$latent,
    symmetry_inits = symmetry_inits,
    warnings = warn_msgs,
    compiled = list(tr = tr, ir = ir, data_used = data_used, dat_all = c(data_used, const_used))
  ), class = "jaba_check_result"))
}

# 通用 Laplace 找不到塊對角或交叉結構時，Hessian 是稠密的 K × K（P4a，取代原本「快速路徑不適用」的提示）。
# 稠密時記憶體與時間隨 K 長得很快：K > generic_laplace_max_dim 直接停下，K > dense_laplace_notice_dim 時說出來
# （2026-12-13：GRM 切點欄無名，結構偵測失敗、默默變慢沒人發現）。
# options(jaba.torch.fallback = )："message"（預設）、"error"（測試與基準實驗用）、"silent"
# 一般 Laplace 的上限（第十輪第 3 步，plans/eng/r10_scope/notes.md）：交叉模型上稠密路徑整個 ML 擬合
# ≤ 60 秒且 RSS 增加 ≤ 2 GB 的最大維度。K = 500 是 33.55 秒、0.88 GB，K = 1000 是 179.72 秒、2.51 GB。
# options(jaba.torch.generic_laplace_max_dim = ) 可以改
generic_laplace_max_dim <- 500L
dense_laplace_notice_dim <- 50L
dense_laplace_notice <- function(K) {
  k_max <- getOption("jaba.torch.generic_laplace_max_dim", generic_laplace_max_dim)
  if (K > k_max) {
    stop(sprintf(paste0("jaba.torch: the laplace() variables have no block-diagonal or crossed structure, so the ",
      "Laplace Hessian would be dense with %d dimensions, above the limit of %d ",
      "(options(jaba.torch.generic_laplace_max_dim)). Put the person-side effects (theta) under quadrature() instead ",
      "of laplace(), or fit this model with jaba, which handles large sparse Laplace problems."), K, k_max), call. = FALSE)
  }
  if (K <= dense_laplace_notice_dim) return(invisible(NULL))
  mode <- getOption("jaba.torch.fallback", "message")
  msg <- sprintf(paste0("jaba.torch: the laplace() variables have no block-diagonal or crossed structure; ",
    "using a dense %d x %d Laplace Hessian, which is slower"), K, K)
  if (identical(mode, "error")) stop(msg, call. = FALSE)
  if (!identical(mode, "silent")) message(msg)
  invisible(msg)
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
#' @return A `jaba_torch_obj` exposing `{par, fn, gr, he, report, scores, env}`.
#' @export
as_objective <- function(model, data, inits = list(), bayes = TRUE, points = NULL,
                         adaptive = TRUE, he_mode = c("auto", "exact", "none")) {
  he_mode <- match.arg(he_mode)
  inits <- lkj_inits(model, inits)
  chk <- jaba_check(model, data, inits = inits)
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
  prog <- jaba_torch_program(model, data, inits = inits, bayes = bayes, compiled = compiled)
  # 單位標記只依模式與資料：同一個 prog 建的物件共用（torch_quad_obj）
  prog$meta$unit_cache <- new.env(parent = emptyenv())
  objective_from_prog(prog, points = points, adaptive = adaptive, he_mode = he_mode)
}

# 由編譯好的模式建目標函數。擬合後的修正與 2q 檢查要同一個模式、不同點數的新物件，直接用擬合物件的 prog，
# 不必重新檢查、編譯與標記單位（1 維、N 20000、20 題：每次約 4 秒，TE192）
objective_from_prog <- function(prog, points = NULL, adaptive = TRUE, he_mode = "none") {
  lay <- prog$meta$ir$layer$vars
  if (length(lay$random) > 0L && length(lay$sr) > 0L) {
    q_inner <- torch_quad_obj(prog, points = points, adaptive = adaptive,
      he_mode = "none", allow_random = TRUE)
    sead <- if (sead_on()) sead_parts(q_inner)
    o_mix <- if (!is.null(sead)) {
      torch_laplace_prog_obj(prog, he_mode = "none", eval_joint_fn = q_inner$eval_joint_fn,
        refresh_inner_fn = q_inner$refresh_centers, linpred = sead$inner, outer_grad = sead$outer_grad)
    } else torch_laplace_prog_obj(prog, he_mode = "none",
      eval_joint_fn = q_inner$eval_joint_fn,
      refresh_inner_fn = q_inner$refresh_centers,
      # 內層 ψ 的 Hessian：預設用 Louis 恆等式（加速器）；options(jaba.torch.louis = FALSE) 改用穿過 θ 求積的 AD 批次
      # Hessian（參照答案）。兩者一致到 1e-12，但旗艦 CCREM 完整估計時 AD 慢 1.2–1.6 倍（TE94，P3）
      # θ 層一步帶圖（RQMC 或選項）時中心隨 ψ 移動，Louis 與 linpred 假設中心固定，所以不用
      eval_louis_fn = if (isTRUE(getOption("jaba.torch.louis", TRUE)) && !isTRUE(q_inner$theta_onestep())) q_inner$eval_louis_fn,
      # 內層 Newton 的 f、g、H 用 lumos_linpred 融合核心（符合條件才用，否則照舊；TE124、TE125）。
      # options(jaba.torch.linpred = FALSE) 關掉
      linpred = if (isTRUE(getOption("jaba.torch.louis", TRUE)) && !isTRUE(q_inner$theta_onestep())) q_inner$linpred)
    if (is.environment(o_mix$env) && is.null(o_mix$env$backend)) o_mix$env$backend <- "torch_laplace_quad"
    if (is.environment(o_mix$env)) o_mix$env$quad_info <- q_inner$env$quad_info
    # 塊對角的 ψ（和 θ 同單位）仍走原本的算法
    if (!is.null(sead) && !isTRUE(o_mix$laplace_inner$is_block)) {
      o_mix$env$sead_parts <- sead$n_parts
      o_mix$env$sead_moving <- sead$moving
      o_mix$env$sead_state <- sead$state
    }
    # R 的 gc 看不到 torch 張量的大小，大模型時用過的張量會一直累積（型 a、256 節點：每輪真正在用的固定 1.9 GB，
    # RSS 卻從 5 長到 9.5 GB，TE178）。節點 × 觀測列夠大時，每次梯度後主動回收
    if (q_inner$env$quad_info$Q * sum(q_inner$env$unit_n_obs) >= 5e5) {
      gr_mix <- o_mix$gr
      o_mix$gr <- function(p = o_mix$par) {
        g <- gr_mix(p)
        gc(full = FALSE)
        g
      }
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
    if (sead_on()) o_q <- sead_attach(o_q)
    return(set_backend(o_q, if (length(lay$marginalize) > 0L) "torch_quad_enum" else "torch_quad"))
  }
  if (length(lay$marginalize) > 0L) {
    return(set_backend(torch_enum_obj(prog, he_mode = he_mode), "torch_enum"))
  }
  if (length(lay$random) > 0L) {
    o_l <- torch_laplace_prog_obj(prog, he_mode = "none")
    return(torch_laplace_backend(if (sead_on()) sead_attach_laplace(o_l) else o_l))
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
#' @param method One of `"map"` (default; outer mode with the model priors, SE from the Hessian), `"elgm"`, `"ml"`, or `"gva"`
#' @param inits Optional named list of starting values.
#' @param k Quadrature order per dimension for outer ELGM (`method = "elgm"`). Default `NULL` selects `k = 3L`.
#' @param grid Outer quadrature grid type: `"sparse"` (default) or `"product"`.
#' @param points Optional inner quadrature points per dimension for `|> integrate()`. Default: 10 for 1 and 2
#'   dimensions, 7 for 3 and 4 (product Gauss-Hermite rule, adaptive). For 5 and 6 dimensions the default is randomised
#'   quasi-Monte Carlo with 256 to 4096 points per unit in total, more for more units; there `points` below 32 selects
#'   the product rule with that many points per dimension, and 32 or more sets the total.
#'   `options(jaba.torch.theta_rule = "gh")` restores the product rule (4 points per dimension for 5 and 6).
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
#'   10 outer parameters at `k = 3` it often misses the error altogether. `outer_is`: a number `M` (for example 2000)
#'   checks the ELGM summaries with importance sampling of the outer parameters (`method = "elgm"`): `M` draws from
#'   the same defensive Gaussian + \eqn{t_6} mixture as `torch_draws(source = "sir")`, each costing one evaluation
#'   of the objective. The draws come in `outer_is_rounds` rounds (default 3; adaptive multiple importance sampling):
#'   the first proposal is centred at the mode with covariance \eqn{H^{-1}}, each later one at the weighted mean of all
#'   draws so far with 1.5 times their weighted covariance, and the weights use the mixture of all proposals. A proposal fixed at the mode can
#'   miss the tails with a low \eqn{\hat k}; `outer_is_rounds = 1` gives that single proposal. `fit$elgm_diag$outer_is` holds the Pareto
#'   \eqn{\hat k}, the ESS, the IS means and SDs, their distance from ELGM (`z_diff`: mean difference in ELGM SDs;
#'   `sd_ratio`: IS SD / ELGM SD) and the IS log marginal likelihood. A warning follows when \eqn{\hat k} is above the
#'   threshold (the check cannot judge ELGM) or when ELGM is off by more than 0.1 SD in a mean, 10\% in an SD or 0.1 in
#'   `log_ml`.
#' @param cores Number of processes for the ELGM grid (`method = "elgm"`). With `cores > 1` the grid points are
#'   evaluated in that many background R sessions (PSOCK; forked processes hang in torch's autograd), each building
#'   the same objective with the `integrate()` centres frozen at the same point as the main session. Starting them
#'   costs one model build each, so it pays off when one evaluation of the objective is slow. Default
#'   `getOption("jaba.torch.cores", 1)`. Not used with `control$laplace_is`.
#' @param se Logical; compute the outer Hessian for standard errors? Default `TRUE`. With `FALSE` the Hessian is
#'   skipped (faster) and `sd`, `q025` and `q975` are `NA`; `method = "elgm"` always computes it, since the grid needs it.
#' @param ... Extra arguments forwarded to [jaba_gva()] when `method = "gva"`.
#' @return An object of class `jaba_torch_fit`. For models with adaptive `|> integrate()` and `se = TRUE`, the estimate
#'   gets one exact Newton correction for the quadrature centres moving with the parameters; `$theta_correct` holds
#'   `applied`, `reason` (when not applied), the shift in SE units (`shift_se`) and the time.
#'   `options(jaba.torch.theta_correct = FALSE)` turns it off, and fits with `options(jaba.torch.sead = TRUE)` do not need it,
#'   because their centres move during the fit. For models with `|> integrate()`, `$quad_check` compares the objective
#'   at the estimate with fresh centres at q and 2q points per dimension (randomised rule: 2q newly randomised points in total). With a positive-definite Hessian the
#'   criterion is the one-step Newton shift under the 2q objective, `shift_se` (largest shift in SE units, tolerance
#'   0.1); a shift above it gives a warning and a boundary flag. When the estimates are stable but `-logLik` moves by
#'   more than 0.1 (`loglik_ok = FALSE`), a message says so: raise the points before likelihood-ratio tests or AIC.
#'   Without a Hessian (`se = FALSE`) the criterion is the change in `-logLik` itself.
#'   With the randomised rule and a positive-definite Hessian, `$mc_error` holds the Monte Carlo standard deviation of
#'   each estimate over new randomisations of the points with the data fixed (`sd`), its ratio to the SE (`ratio`,
#'   `max_ratio`) and that of `-logLik` (`loglik_sd`). It comes from one gradient at the estimate for each of
#'   `getOption("jaba.torch.mc_reps", 8)` randomisations; 0 turns it off. The SEs do not include it. In one check against refits with
#'   8 seeds (5 dimensions, N = 500) it was about right overall and 2 to 3 times too large for the least precise items.
#' @export
jaba_fit <- function(model, data, method = c("map", "elgm", "ml", "gva"), inits = list(),
                     k = NULL, grid = c("sparse", "product"), points = NULL,
                     adaptive = TRUE, lower = NULL, upper = NULL,
                     control = list(iter.max = 1000L, eval.max = 2000L), se = TRUE,
                     cores = getOption("jaba.torch.cores", 1L), ...) {
  method_missing <- missing(method)
  if (identical(method, "gvem")) gvem_stop()
  method <- match.arg(method)
  # |> outer()：先記下使用者明確留在外層的參數，再拿掉標記（jaba.ir 不認得它）
  outer_vars <- if (inherits(model, "jaba_dsl")) dsl_outer_vars(model) else character()
  model <- dsl_strip_outer(model)
  if (inherits(model, "jaba_dsl") && dsl_has_cut(model)) {
    return(jaba_torch_cut(model, data = data, method = method, inits = inits,
      k = k %||% 3L, grid = grid, points = points, adaptive = adaptive,
      lower = lower, upper = upper, control = control, ...))
  }
  # 若 DSL 內顯式寫了 |> vi(...) 且未另行覆蓋 method，自動導向 jaba_gva() 而非靜默改跑 laplace()
  tr_peek <- NULL
  if (inherits(model, "jaba_dsl")) {
    tr_peek <- tryCatch(jaba.ir::dsl_translate(model, if (is.data.frame(data)) as.list(data) else data),
      error = function(e) NULL)
    if (method_missing && !is.null(tr_peek) && !is.null(tr_peek$vi)) {
      method <- "gva"
    }
  }
  if (method == "gva") {
    dots <- list(...)
    if (is.null(dots$gh_points) && !is.null(points)) dots$gh_points <- points
    if (!is.null(tr_peek) && !is.null(tr_peek$vi)) {
      if (is.null(dots$gh_points) && !is.null(tr_peek$vi$q)) dots$gh_points <- tr_peek$vi$q
      if (is.null(dots$mc_samples) && !is.null(tr_peek$vi$S)) dots$mc_samples <- tr_peek$vi$S
    }
    return(do.call(jaba_gva, c(list(model = model, data = data, inits = inits,
      lower = lower, upper = upper), dots)))
  }
  grid <- match.arg(grid)
  bayes <- method != "ml"
  # 使用者只給部分 control（例如 optimizer）時，保留 iter.max / eval.max 的預設，不整個換掉
  control <- utils::modifyList(list(iter.max = 1000L, eval.max = 2000L), control %||% list())
  # control$laplace_is = S：ELGM 每個格點加上內層 Laplace 的 IS 修正 Δ(θ)（jaba_laplace_check 的同一套抽樣）
  lis_S <- control$laplace_is
  control$laplace_is <- NULL
  elgm_check <- control$elgm_check
  control$elgm_check <- NULL
  # control$outer_is = M：ELGM 的外層 IS 檢查（torch_draws(source = "sir") 的同一套提議，中心在眾數、共變異 H^-1）
  ois_M <- control$outer_is
  control$outer_is <- NULL
  ois_rounds <- control$outer_is_rounds %||% 3L
  control$outer_is_rounds <- NULL
  # 其餘只認最佳化器的設定。認不得的名字（例如 control$torch，那是 jaba() 的 casewise 引擎用的）以前被默默忽略
  # inv_hessian：BFGS 的起始逆 Hessian（lumos_outer_optimize 讀它）
  ctl_known <- c("optimizer", "inv_hessian", "eval.max", "iter.max", "trace", "abs.tol", "rel.tol", "x.tol", "xf.tol", "step.min",
    "step.max", "sing.tol", "scale.init", "diff.g")
  ctl_bad <- setdiff(names(control), ctl_known)
  if (length(ctl_bad) > 0L) {
    warning(sprintf("jaba_fit: control element%s %s not used and ignored (jaba_fit reads optimizer, inv_hessian, laplace_is, elgm_check, outer_is, outer_is_rounds and the nlminb settings)",
      if (length(ctl_bad) > 1L) "s" else "", paste(ctl_bad, collapse = ", ")), call. = FALSE)
    control <- control[setdiff(names(control), ctl_bad)]
  }

  t0 <- proc.time()[["elapsed"]]
  # auto-psi：ELGM 時照 INLA 慣例把固定效果放進潛在場（ψ）（見 R/auto_psi.R）。建不出目標函數或外層變空時退回原模型
  auto_moved <- character()
  if (method == "elgm" && inherits(model, "jaba_dsl") && is.null(lis_S) && isTRUE(getOption("jaba.torch.auto_psi", TRUE))) {
    dat_l <- if (is.data.frame(data)) as.list(data) else data
    # INLA 慣例（TD68）：符合潛在高斯模式定義的參數（高斯或 flat 先驗、引數只含常數、不是別的參數的先驗參數、
    # 線性進入線性預測子）都放進潛在場，外層只留超參數。使用者明寫的分層優先
    auto_moved <- setdiff(tryCatch(auto_psi_candidates(model, dat_l), error = function(e) character()), outer_vars)
  }
  obj <- NULL
  if (length(auto_moved) > 0L) {
    model_auto <- auto_psi_rewrite(model, auto_moved)
    obj <- tryCatch(as_objective(model_auto, data, inits = inits[setdiff(names(inits), auto_moved)], bayes = bayes,
      points = points, adaptive = adaptive, he_mode = "none"), error = function(e) NULL)
    if (!is.null(obj) && length(obj$par) > 0L) {
      model <- model_auto
      inits <- inits[setdiff(names(inits), auto_moved)]
    } else {
      obj <- NULL
      auto_moved <- character()
    }
  }
  if (is.null(obj)) obj <- as_objective(model, data, inits = inits, bayes = bayes,
    points = points, adaptive = adaptive, he_mode = "none")
  d <- length(obj$par)
  ir <- obj$env$program$meta$ir
  tr_plan <- ir$layer$transform %||% list()
  if (method == "ml") fixed_prior_laplace_notice(ir)
  par_nms <- names(obj$par)
  is_tr <- vapply(par_nms, \(nm) {
    k_tr <- tr_plan[[nm]]$kind %||% "identity"
    k_tr != "identity"
  }, logical(1))
  id_lower <- obj$lower %||% rep(-Inf, d)
  id_upper <- obj$upper %||% rep(Inf, d)

  user_lower <- !is.null(lower)
  user_upper <- !is.null(upper)
  if (is.null(lower)) lower <- ifelse(is_tr, -15, id_lower)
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
  # 最後一次凍結 integrate() 中心的位置。ELGM 的平行工作行程在同一點凍結，中心就和主行程完全相同
  centre_at <- NULL
  refresh_rec <- function(p) {
    centre_at <<- as.numeric(p)
    obj$refresh_centers(p)
  }
  # 通用 AD 路徑每次求值自己解眾數，起始的凍結用不到（grm、N 500：一次約 7 s，TE234）
  if (isTRUE(adaptive) && !is.null(obj$refresh_centers) && isTRUE(getOption("jaba.torch.freeze_start", TRUE)) &&
      !isTRUE(obj$env$sead_moving)) {
    invisible(refresh_rec(obj$par))
  }
  opt <- lumos_outer_optimize(obj$par, obj$fn, obj$gr, lower = lower, upper = upper, control = ctl_opt)
  # 中心隨參數移動的通用 AD 路徑（torch_sead.R）：目標本身就是自適應目標，不用換中心的迴圈，也不用事後修正
  moving <- isTRUE(obj$env$sead_moving)
  if (isTRUE(adaptive) && !is.null(obj$refresh_centers) && !moving) {
    opt <- lumos_recentre_loop(opt, refresh_rec,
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
  g_hat <- tryCatch(as.numeric(obj$gr(par_hat)), error = function(e) rep(NA_real_, d))
  max_grad <- if (all(is.finite(g_hat))) max(abs(g_hat)) else NA_real_

  compute_se <- isTRUE(se) || identical(method, "elgm")
  if (compute_se) {
    # 路徑 1（有 obj$inner_u）：g_hat 剛在 par_hat 算過，內層眾數就是 u(par_hat)，差分時拿它當內層 Newton 的起點（TE88）
    H <- if (!is.null(obj$he)) {
      obj$he(par_hat)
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
  # 凍結中心收斂後補一步精確修正（見 theta_exact_correction()）。預設開（使用者 2026-12-17 決定）
  theta_correct <- NULL
  # 差分 Hessian 會把中心留在偏移後的參數上，移回估計值
  if (moving) invisible(refresh_rec(opt$par))
  if (!moving && isTRUE(getOption("jaba.torch.theta_correct", TRUE)) && isTRUE(adaptive) && isTRUE(pd_hess) && d > 0L &&
      !is.null(obj$refresh_centers) && (obj$env$quad_info$rule %||% "") %in% c("product", "is")) {
    theta_correct <- theta_exact_correction(obj$env$program, points, par_hat, H_sym, lower, upper,
      u_start = inner_mode_get(obj))
    if (isTRUE(theta_correct$applied)) {
      par_hat <- stats::setNames(theta_correct$par, names(obj$par))
      theta_correct$par <- NULL
      opt$par <- as.numeric(par_hat)
      invisible(refresh_rec(opt$par))
      opt$objective <- as.numeric(obj$fn(opt$par))
      g_hat <- tryCatch(as.numeric(obj$gr(opt$par)), error = function(e) g_hat)
      max_grad <- if (all(is.finite(g_hat))) max(abs(g_hat)) else NA_real_
    }
  }
  # integrate() 的求積檢查：在估計值上用新的中心、q 點與 2q 點各算一次目標函數，有 H 時用 2q 的一步 Newton
  # 位移 ÷ SE 當判準（門檻與理由見 quad_stability_check()）
  quad_chk <- quad_stability_check(obj$env$program, adaptive, par_hat, opt$objective, obj$env$quad_info,
    H = if (isTRUE(pd_hess)) H_sym else NULL,
    # 補過精確修正後，par_hat 是自適應目標的駐點，基準梯度是 0；g_hat 是凍結中心版的梯度，拿來減會帶進它的偏差
    g_hat = if (isTRUE(theta_correct$applied)) rep(0, d) else g_hat)

  mc_err <- is_mc_error(obj$env$program, obj$env$quad_info, par_hat, if (isTRUE(pd_hess)) H_sym else NULL,
    onestep = moving || isTRUE(theta_correct$applied), u_start = inner_mode_get(obj))

  # 界限上的判斷：距離 ≤ 1e-4，或不到 SE 的 2%（half_flat 的 SD 在 ML 下常停在 1e-4 多一點，TE222）
  se_b <- if (isTRUE(pd_hess) && d > 0L) {
    tryCatch(suppressWarnings(sqrt(diag(solve(H_sym)))), error = function(e) rep(NA_real_, d))
  } else rep(NA_real_, d)
  tol_b <- pmax(1e-4, ifelse(is.finite(se_b), 0.02 * se_b, 0))
  hit_lo <- is.finite(lower) & (abs(par_hat - lower) <= tol_b)
  hit_hi <- is.finite(upper) & (abs(par_hat - upper) <= tol_b)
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
  # 使用者沒給 lower、upper 時，剩下的有限界限是分配的支撐（half_flat、half_normal 的 0），也是參數空間的邊界
  is_tr <- is_tr | (hit_lo & !user_lower) | (hit_hi & !user_upper)
  if (any(hit_any & is_tr)) {
    hit_nms <- unique(par_nms[hit_any & is_tr])
    reasons <- c(reasons, sprintf("at parameter-space boundary: %s", paste(hit_nms, collapse = ", ")))
    warning(sprintf(paste0("jaba_fit: %s is at the boundary of its parameter space (for example a variance near 0 or ",
      "a correlation near +-1); Hessian-based SEs are not valid there"), paste(hit_nms, collapse = ", ")), call. = FALSE)
  }
  # 接近邊界但還沒到 ±15（F4，12-15 科學組）：型 c 有 6% 的重複 r 走到 ±1、收斂碼 0 卻沒有旗標。
  # logit 尺度 |x| > 7（機率在 1e-3 以內，lkj 的 |r| > 0.998），log 尺度 x < −7（SD < 1e-3）
  kind_vec <- vapply(par_nms, function(v) tr_plan[[v]]$kind %||% "identity", character(1))
  near_b <- !hit_any & ((kind_vec == "logit" & abs(par_hat) > 7) | (kind_vec == "log" & par_hat < -7))
  if (any(near_b)) {
    near_nms <- unique(par_nms[near_b])
    reasons <- c(reasons, sprintf("near parameter-space boundary: %s", paste(near_nms, collapse = ", ")))
    warning(sprintf(paste0("jaba_fit: %s is near the boundary of its parameter space (a correlation near +-1, a ",
      "probability near 0 or 1, or an SD below 1e-3); Hessian-based SEs and Wald intervals are unreliable there"),
      paste(near_nms, collapse = ", ")), call. = FALSE)
  }
  # 沒轉換的參數離界限不到 2 SE：Wald 區間會跨過界限，概似在那裡也不對稱（TE222）
  near_w <- !hit_any & !near_b & kind_vec == "identity" & is.finite(se_b) &
    ((is.finite(lower) & (par_hat - lower) <= 2 * se_b) | (is.finite(upper) & (upper - par_hat) <= 2 * se_b))
  if (!is.null(disc_info)) near_w[disc_info$idx] <- FALSE
  if (any(near_w)) {
    near_nms <- unique(par_nms[near_w])
    reasons <- c(reasons, sprintf("within 2 SE of a bound: %s", paste(near_nms, collapse = ", ")))
    warning(sprintf(paste0("jaba_fit: %s is within 2 SE of a bound of its parameter space, so its Wald interval crosses ",
      "the bound and is unreliable. For a variance component compare with the model without it (jaba_boundary_lrt())"),
      paste(near_nms, collapse = ", ")), call. = FALSE)
  }
  if (any(hit_any & !is_tr)) {
    hit_nms <- unique(par_nms[hit_any & !is_tr])
    reasons <- c(reasons, sprintf("at box bound: %s", paste(hit_nms, collapse = ", ")))
    warning(sprintf("jaba_fit: estimate hit the box bound (lower/upper) on %s; Hessian-based SEs may be invalid",
      paste(hit_nms, collapse = ", ")), call. = FALSE)
  }
  # 目標值不是有限值時最佳化器沒有東西可比，回傳的收斂碼 0 沒有意義（TE227）
  if (!is.finite(opt$objective)) {
    reasons <- c(reasons, "objective not finite at the estimate")
    warning(paste0("jaba_fit: the objective is not finite at the returned point, so nothing was optimised; the estimates are ",
      "the starting values. Give other starting values (inits =)"), call. = FALSE)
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
    shift_txt <- if (identical(quad_chk$criterion, "shift")) {
      sprintf("; with %d points the estimates would move by up to %.2f SE (tolerance %.2g SE)",
        quad_chk$q2, quad_chk$shift_se, quad_chk$shift_tol)
    } else ""
    warning(sprintf(paste0("jaba_fit: the integrate() objective is not stable at the estimate: %.4f as fitted, ",
      "%.4f with fresh centres and %d points%s, %.4f with %d points (tolerance %.2g)%s. ",
      "The estimates may exploit quadrature error; raise the points, e.g. |> integrate(points = %d)"),
      quad_chk$nll_fit, quad_chk$nll_q, quad_chk$q,
      if (identical(quad_chk$rule, "is")) " per unit" else " per dimension", quad_chk$nll_2q, quad_chk$q2, quad_chk$tol, shift_txt, quad_chk$q2),
      call. = FALSE)
  } else if (!is.null(quad_chk) && !isTRUE(quad_chk$loglik_ok) && identical(quad_chk$rule, "is")) {
    message(sprintf(paste0("jaba_fit: -logLik has Monte Carlo error: %.4f with %d randomised points per unit, %.4f with ",
      "%d new ones%s. For likelihood-ratio tests or AIC raise |> integrate(points =) until it changes by less than %.2g"),
      quad_chk$nll_q, quad_chk$q, quad_chk$nll_2q, quad_chk$q2,
      if (is.finite(quad_chk$shift_se)) sprintf(" (the estimates would move by %.3f SE)", quad_chk$shift_se) else "",
      quad_chk$tol))
  } else if (!is.null(quad_chk) && !isTRUE(quad_chk$loglik_ok)) {
    # 估計值穩定（位移 ÷ SE 小），只有對數概似的水準隨點數移動：LRT、AIC 用的 logLik 差了這麼多
    message(sprintf(paste0("jaba_fit: the estimates are stable in the integrate() points (shift %.3f SE with %d points), ",
      "but -logLik moves from %.4f to %.4f; for likelihood-ratio tests or AIC use |> integrate(points = %d)"),
      quad_chk$shift_se, quad_chk$q2, quad_chk$nll_q, quad_chk$nll_2q, quad_chk$q2))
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
  par_psi <- NULL
  auto_psi_nodes <- NULL
  log_normconst <- NA_real_
  weight_cancel <- NA_real_
  elgm_diag <- NULL
  summary_orig <- NULL

  # 計算受變換參數（log / logit）的原尺度摘要輔助器
  build_summary_orig <- function(sum_df, x_nodes = NULL, w_nodes = NULL) {
    orig_rows <- list()
    for (j in seq_len(nrow(sum_df))) {
      v_nm <- names(par_hat)[j]
      k_tr <- tr_plan[[v_nm]]$kind %||% "identity"
      if (!k_tr %in% c("log", "logit")) next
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
    if (!requireNamespace("aghq", quietly = TRUE) || !requireNamespace("mvQuad", quietly = TRUE)) {
      stop("jaba_fit(method = \"elgm\"): requires `aghq` and `mvQuad` packages", call. = FALSE)
    }
    # 小維度 (d <= 2) 自動升為無負權重的乘積格點。預設 k = 3，不分維度（第十輪使用者決定）：科學組 D2 加做
    # （plans/science/results_D2_k3.md，3 題偏易的 2PL，外層 6 維）k = 4 沒有比較準：N 300 時 k = 3 平均低 0.022、
    # k = 4 低 0.044；N 1000 時 0.041 對 0.044。第九輪曾改成 6 維以下 k = 4，以前 d = 3 稀疏格點是 k = 4
    grid_eff <- if (d <= 2L) "product" else grid
    k_eff <- if (is.null(k)) 3L else as.integer(k)
    # 格點上的 integrate() 用在眾數凍結的 θ 中心（F5，12-15 科學組）：d = 2、10 點時凍結與重找中心差 <= 3e-4，
    # 點數少時離眾數遠的格點誤差變大。點數比預設少（且少於 10）時警告；預設本身（d >= 3 時 7 或 4 點）不警告
    qi_el <- obj$env$quad_info
    if (!is.null(qi_el) && identical(qi_el$rule, "product") &&
        as.integer(qi_el$points) < min(10L, as.integer(default_quad_points(qi_el$d_u)))) {
      warning(sprintf(paste0("jaba_fit(method = \"elgm\"): |> integrate() uses %d points per dimension, fewer than the ",
        "default %d. At the outer grid nodes the integrate() centres stay where they were at the mode, which is ",
        "accurate with the default points (within 3e-4 at 10 points) but less so with fewer; raise the points or ",
        "leave them at the default"), as.integer(qi_el$points), as.integer(default_quad_points(qi_el$d_u))), call. = FALSE)
    }
    if (k_eff < 2L) {
      stop("jaba_fit(method = \"elgm\"): `k` must be >= 2 (use `method = \"map\"` for Gaussian Laplace at the mode)",
        call. = FALSE)
    }
    # 若 identity 參數有自然支撐界限（如 half_normal / uniform / T(L, U)），先映到無界 u 尺度再擺 AGHQ 格點
    has_id_bounds <- any(is.finite(id_lower) | is.finite(id_upper))
    tr_u <- outer_transform(id_lower, id_upper)
    if (has_id_bounds) {
      fn_u <- function(u) obj$fn(tr_u$to_x(u)) - tr_u$log_jac(u)
      gr_u <- function(u) as.vector(obj$gr(tr_u$to_x(u))) * tr_u$dx_du(u) - tr_u$dlog_jac(u)
      u_start <- tr_u$to_u(par_hat)
      opt_u <- stats::nlminb(u_start, fn_u, gr_u,
        lower = ifelse(is_tr, -15, -Inf), upper = ifelse(is_tr, 15, Inf), control = control[names(control) != "optimizer"])
      u_hat <- opt_u$par
      H_u <- lumos_fd_hessian_central(gr_u, u_hat)
      H_u_sym <- 0.5 * (H_u + t(H_u))
    } else {
      fn_u <- obj$fn
      gr_u <- obj$gr
      u_hat <- unname(par_hat)
      H_u_sym <- H_sym
    }
    # 確保格點曲率正定（若數值差分有微小負特徵值，在格點尺度做安全截斷並警告）
    ev_u <- eigen(H_u_sym, symmetric = TRUE)
    if (any(!is.finite(ev_u$values)) || min(ev_u$values) <= 1e-8) {
      warning("jaba_fit(method = \"elgm\"): posterior Hessian at mode is not strictly positive definite; regularizing grid scale",
        call. = FALSE)
      H_u_sym <- ev_u$vectors %*% diag(pmax(ev_u$values, 1e-4), d) %*% t(ev_u$vectors)
    }
    lis <- NULL
    if (!is.null(lis_S)) {
      inner_obj <- obj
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
    # cores > 1：格點分給 PSOCK 工作行程（fork 會卡在 torch 的 autograd，見 torch_cores）。每個行程自己建一份
    # 目標函數，在 centre_at 凍結 integrate() 中心，所以和主行程算的是同一個函數。laplace_is 的格點仍在主行程算
    pool <- NULL
    n_cores <- max(1L, as.integer(cores %||% 1L))
    if (n_cores > 1L && is.null(lis)) {
      pool <- tryCatch(elgm_worker_pool(n_cores, model, data, inits = inits, bayes = bayes, points = points,
        adaptive = adaptive, centre = centre_at), error = function(e) {
        warning(sprintf("jaba_fit(method = \"elgm\"): could not start %d worker processes (%s); running on 1 core",
          n_cores, conditionMessage(e)), call. = FALSE)
        NULL
      })
    }
    if (!is.null(pool)) {
      on.exit(pool$stop(), add = TRUE)
      ff$fn_rows <- function(U) {
        X <- if (has_id_bounds) t(apply(U, 1L, tr_u$to_x)) else U
        X <- matrix(X, ncol = d)
        lj <- if (has_id_bounds) apply(U, 1L, tr_u$log_jac) else 0
        -(pool$fn_rows(X) - lj)
      }
    }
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
    # 相消比 > 10 只警告、不設 boundary_flag（12-15 查證）：它幾乎只由外層維度與 k 決定。LSAT7 外層 10 維、
    # 相消比 14.1，ELGM 和可靠的 IS 參照（Pareto k 0.37）差在 0.1 SD 內；型 c 外層 11 維同樣 14.1，那裡 IS 參照自己
    # 也失敗（k 1.00、ESS 17）。要判 ELGM 準不準，用外層 IS 的 k̂（待做的 outer_is），不用相消比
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
    summary_orig <- rbind(summary_orig, lkj_summary_rows(model, par_hat, vcov_mat, x_nodes = x_mat, w_nodes = w_post))
    if (length(auto_moved) > 0L) {
      rep_rows <- if (!is.null(pool)) function(X, v) pool$report_rows(X, v) else NULL
      mix_rows <- tryCatch(auto_psi_mixture(obj, x_mat, w_post, auto_moved, report_rows = rep_rows), error = function(e) {
        warning(sprintf("jaba_fit(method = \"elgm\"): auto-psi mixture summary failed (%s)", conditionMessage(e)), call. = FALSE)
        NULL
      })
      if (!is.null(mix_rows)) {
        summary_tab <- rbind(summary_tab, mix_rows)
        rownames(summary_tab) <- NULL
        par_psi <- stats::setNames(mix_rows$mean, mix_rows$par)
        auto_psi_nodes <- attr(mix_rows, "nodes")
        attr(summary_tab, "nodes") <- NULL
      }
    }

    # 外層 IS 檢查（control$outer_is = M）。提議只用眾數與 H，和 ELGM 的格點結果無關，所以是獨立的檢查。
    # 權重用和 ELGM 同一個目標（有 laplace_is 時加上內層的 IS 修正）
    ois <- NULL
    if (!is.null(ois_M)) {
      ois <- elgm_outer_is_check(
        fn = if (is.null(lis)) obj$fn else function(x) obj$fn(x) - delta_at(if (has_id_bounds) tr_u$to_u(x) else x),
        mode = as.numeric(par_hat), H = H_sym, M = as.integer(ois_M), lower = id_lower, upper = id_upper,
        elgm_mean = q_mean, elgm_sd = q_sd, elgm_log_ml = raw_lnc, par_names = names(par_hat),
        rounds = as.integer(ois_rounds))
    }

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
        pareto_k_max = lis$k_max, n_high_k_max = lis$n_high),
      outer_is = ois
    )
  } else {
    summary_orig <- build_summary_orig(summary_tab)
    summary_orig <- rbind(summary_orig, lkj_summary_rows(model, par_hat, vcov_mat))
  }

  rep <- obj$report(par_hat)
  if (is.list(rep) && is.null(rep$backend) && is.environment(obj$env)) rep$backend <- obj$env$backend # 每個 backend 都寫進 report
  if (is.list(rep)) for (v in lkj_vars(model)) { # 相關矩陣本身（F7）；放在 report 裡也擋掉 $R 對 R_cpc 的部分比對
    idx <- which(names(par_hat) == paste0(v, "_cpc"))
    if (length(idx) > 0L && is.null(rep[[v]])) rep[[v]] <- lkj_corr_num(par_hat[idx])$R
  }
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
    auto_psi = auto_moved,
    par_psi = par_psi,
    auto_psi_nodes = auto_psi_nodes,
    summary = summary_tab,
    summary_orig = summary_orig,
    vcov = vcov_mat,
    quad = quad,
    log_normconst = log_normconst,
    log_ml = log_normconst,
    report = rep,
    objective = obj,
    backend = obj$env$backend %||% attr(obj, "backend") %||% NA_character_,
    structure_class = jt_classify_safe(ir),
    quad_check = quad_chk,
    theta_correct = theta_correct,
    mc_error = mc_err,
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
#' @param method One of `"map"` (default), `"elgm"`, `"ml"`, or `"gva"`.
#' @param inits Optional named list of starting values.
#' @param k Quadrature order per dimension for outer ELGM (`method = "elgm"`). Default `NULL` selects `k = 3L`.
#' @param grid Outer quadrature grid type: `"sparse"` (default) or `"product"`.
#' @param points Optional inner quadrature points per dimension for `|> integrate()`.
#' @param adaptive Logical; adaptive inner quadrature? Default `TRUE`.
#' @param lower,upper Optional box bounds passed to [stats::nlminb()].
#' @param control Control list passed to [stats::nlminb()].
#' @param ... Extra arguments forwarded to [jaba_gva()] when `method = "gva"`.
#' @return An object of class `jaba_torch_fit`.
#' @export
fit.jaba_dsl <- function(object, data, method = c("map", "elgm", "ml", "gva"), inits = list(),
                         k = 3L, grid = c("sparse", "product"), points = NULL,
                         adaptive = TRUE, lower = NULL, upper = NULL,
                         control = list(iter.max = 1000L, eval.max = 2000L), ...) {
  jaba_fit(object, data = data, method = method, inits = inits, k = k, grid = grid,
    points = points, adaptive = adaptive, lower = lower, upper = upper, control = control, ...)
}

#' @rdname fit.jaba_dsl
#' @export
fit.jaba_check_result <- function(object, method = c("map", "elgm", "ml", "gva"),
                                  k = 3L, grid = c("sparse", "product"), points = NULL,
                                  adaptive = TRUE, lower = NULL, upper = NULL,
                                  control = list(iter.max = 1000L, eval.max = 2000L), ...) {
  jaba_fit(object$model, data = object$data, method = method, inits = object$inits,
    k = k, grid = grid, points = points, adaptive = adaptive,
    lower = lower, upper = upper, control = control, ...)
}

#' @export
print.jaba_torch_fit <- function(x, ...) {
  if (identical(x$method, "gva")) {
    cat(sprintf("jaba_torch_fit (gva, %s/%s/%s, se = %s): ELBO = %.4f, max_grad = %.2g, convergence = %d, %.2f s\n",
      x$variational$cov_type %||% "full", x$variational$rule %||% "auto",
      x$variational$optimizer %||% "newton", x$variational$se_type %||% "schur",
      x$elbo, x$max_grad %||% NA_real_, x$convergence, x$elapsed))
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
      oi <- ed$outer_is
      if (!is.null(oi) && !is.null(oi$pareto_k)) {
        cat(sprintf(paste0("  Outer IS check (%d draws in %d round%s, k-hat %.2f, ESS %.0f): %s; largest mean difference %.2f SD, ",
          "SD ratio ELGM/IS %.2f to %.2f, log_ml difference %.3f.\n"), oi$M, oi$rounds %||% 1L,
          if ((oi$rounds %||% 1L) > 1L) "s" else "", oi$pareto_k, oi$ess,
          switch(oi$verdict, agrees = "agrees with ELGM", elgm_off = "ELGM is off", inconclusive = "inconclusive"),
          max(abs(oi$z_diff), na.rm = TRUE), min(oi$sd_ratio, na.rm = TRUE), max(oi$sd_ratio, na.rm = TRUE), oi$log_ml_diff))
      } else if (ed$k <= 4L) {
        cat("  Posterior SDs may be too small; use torch_draws(source = \"sir\") for accurate SDs.\n")
      }
    }
  } else {
    cat(sprintf("jaba_torch_fit (%s): -logObj = %.4f, convergence = %d, %.2f s\n",
      x$method, x$nll, x$convergence, x$elapsed))
  }
  li <- tryCatch(jaba_lights(x, level = "quick"), error = function(e) NULL)
  if (!is.null(li)) cat(sprintf("  Lights: %s\n", paste(li$part, ifelse(li$light == "grey", "not checked", li$light), collapse = " | ")))
  if (isTRUE(x$boundary_flag) && nzchar(x$boundary_reason %||% "")) {
    cat(sprintf("  [flag] %s\n", x$boundary_reason))
  }
  if (!is.null(x$mc_error)) {
    mc <- x$mc_error
    cat(sprintf(paste0("  Monte Carlo error of the estimates (%d points per unit, %d randomisations): largest %.3f SE; ",
      "of logLik: %.2f.\n"), mc$K, mc$reps, mc$max_ratio, mc$loglik_sd))
  }
  if (length(x$auto_psi) > 0L) {
    cat(sprintf(paste0("  Moved into the Laplace layer for ELGM (no hyperparameter in their prior, linear in the predictor): %s. ",
      "Their rows are mixtures of the conditional posteriors over the outer grid; options(jaba.torch.auto_psi = FALSE) ",
      "keeps them in the outer grid.\n"), paste(x$auto_psi, collapse = ", ")))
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
  # ELGM 自動移進 ψ 的參數（fit$auto_psi）不在 fit$par（外層），附在後面：值是格點混合的後驗平均
  c(object$par, object$par_psi)
}

#' @export
logLik.jaba_torch_fit <- function(object, ...) {
  # ml 以外的目標含先驗的對數密度與轉換的 Jacobian，不是對數概似（TE222：−87.3 對 −120.4）
  if (!identical(object$method, "ml")) {
    warning(sprintf(paste0("logLik: this fit used method = \"%s\", so the value is the penalised objective (log-likelihood ",
      "plus log priors and Jacobians), not the log-likelihood. For likelihood-ratio tests, AIC or BIC refit with ",
      "method = \"ml\""), object$method %||% "?"), call. = FALSE)
  }
  structure(-object$nll, df = length(object$par), class = "logLik")
}

# method = "ml" 時，laplace() 變數的分配沒有任何外層參數（例如 b ~ normal(0, 3, dim = J) |> laplace()）：
# 那個先驗照原樣進概似，結果是對 b 積分後的 integrated likelihood，不是把 b 當固定效果的 ML（工程組 F1 交叉審查，
# 12-15）。標準化的 normal(0, 1) 不提示：非中心化的隨機效果（sd * z）在別處乘上外層 SD，是一般的 ML
fixed_prior_laplace_notice <- function(ir) {
  lap <- ir$layer$vars$random %||% character()
  if (length(lap) == 0L || is.null(ir$decls)) return(invisible(NULL))
  stoch <- unique(unlist(lapply(ir$decls, function(dd) if (identical(dd$type, "stoch")) dd$target)))
  is_std_normal <- function(rhs) {
    if (!is.call(rhs) || !identical(as.character(rhs[[1]]), "dnorm")) return(FALSE)
    a <- as.list(rhs)[-1]
    nm <- names(a) %||% rep("", length(a))
    mu <- if ("mean" %in% nm) a[["mean"]] else a[[1]]
    sg <- if ("sd" %in% nm) a[["sd"]] else if (length(a) >= 2L) a[[2]] else NULL
    is.numeric(mu) && is.numeric(sg) && isTRUE(mu == 0) && isTRUE(sg == 1)
  }
  hits <- character()
  for (dd in ir$decls) {
    if (!identical(dd$type, "stoch") || !dd$target %in% lap || is.null(dd$rhs)) next
    if (length(intersect(all.vars(dd$rhs), setdiff(stoch, dd$target))) > 0L) next
    if (is_std_normal(dd$rhs)) next
    hits <- c(hits, dd$target)
  }
  hits <- unique(hits)
  if (length(hits) > 0L) {
    pr <- if (length(hits) > 1L) "them" else "it"
    message(sprintf(paste0("jaba_fit(method = \"ml\"): the distribution of %s (|> laplace()) has no estimated parameters, so ",
      "it enters the likelihood as given and the result is an integrated likelihood over %s, not ML with %s as fixed ",
      "effects. To estimate %s as fixed effects drop |> laplace(); to treat that distribution as a prior use ",
      "method = \"map\""), paste0("`", hits, "`", collapse = ", "), pr, pr, pr))
  }
  invisible(hits)
}

# 內層 laplace() 眾數的讀取與設定起點。修正和 2q 檢查都另建物件，眾數從 0 重找很貴（型 c、10 點：整個擬合的 41%，TE187），
# 所以從已經收斂的眾數出發；收斂標準不變。沒有內層眾數、或形狀不同時不動作
inner_mode_get <- function(ob) {
  if (!is.list(ob$inner_u) || !is.function(ob$inner_u$get)) return(NULL)
  tryCatch(ob$inner_u$get(), error = function(e) NULL)
}

inner_mode_set <- function(ob, u) {
  u0 <- inner_mode_get(ob)
  if (is.null(u) || is.null(u0) || !identical(dim(u), dim(u0))) return(invisible(FALSE))
  if (!isTRUE(all(is.finite(as.numeric(u$cpu()))))) return(invisible(FALSE))
  ob$inner_u$set(u)
  invisible(TRUE)
}

# 凍結中心收斂後的一步精確修正（TD198、TE175、TE176）。擬合時 integrate() 的中心在一輪最佳化裡固定，所以 par_hat
# 和自適應目標的最大值差一個求積誤差同階的量。這裡另建一個中心隨參數可微的物件（擬合用的物件裡 tape、Louis、linpred
# 都假設中心固定），算一次精確梯度 g，走一步 par - H^{-1} g。H 用凍結版的，差別只影響二階項。
# 不套用的情況：有參數在界限上或修正後會超出界限、位移超過 max_shift 個 SE（一步不可靠）、目標函數沒有變好
theta_exact_correction <- function(prog, points, par_hat, H, lower, upper, max_shift = 0.5,
                                   u_start = NULL) {
  t0 <- proc.time()[["elapsed"]]
  done <- function(applied, reason = NULL, shift_se = NA_real_, par = NULL) {
    list(applied = applied, reason = reason, shift_se = shift_se, par = par, time = proc.time()[["elapsed"]] - t0)
  }
  p0 <- as.numeric(par_hat)
  if (any(p0 - lower <= 1e-4 | upper - p0 <= 1e-4)) return(done(FALSE, "a parameter is at its bound"))
  V <- tryCatch(solve(H), error = function(e) NULL)
  if (is.null(V) || any(!is.finite(diag(V))) || any(diag(V) <= 0)) return(done(FALSE, "Hessian not invertible"))
  old <- options(jaba.torch.theta_onestep = TRUE, jaba.torch.jit = FALSE)
  on.exit(options(old), add = TRUE)
  ev <- tryCatch({
    ob <- suppressMessages(objective_from_prog(prog, points = points, adaptive = TRUE))
    inner_mode_set(ob, u_start)
    f0 <- as.numeric(ob$fn(p0))
    list(ob = ob, f0 = f0, g = as.numeric(ob$gr(p0)))
  }, error = function(e) conditionMessage(e))
  if (is.character(ev)) return(done(FALSE, ev))
  if (length(ev$g) != length(p0) || any(!is.finite(ev$g))) return(done(FALSE, "exact gradient not finite"))
  step <- as.numeric(V %*% ev$g)
  shift_se <- max(abs(step) / sqrt(diag(V)))
  p1 <- p0 - step
  if (shift_se > max_shift) return(done(FALSE, sprintf("shift above %g SE", max_shift), shift_se))
  if (any(p1 <= lower | p1 >= upper)) return(done(FALSE, "the corrected value crosses a bound", shift_se))
  f1 <- tryCatch(as.numeric(ev$ob$fn(p1)), error = function(e) NA_real_)
  # 1e-9 × |f|：目標函數的捨入誤差
  if (!is.finite(f1) || f1 > ev$f0 + 1e-9 * max(1, abs(ev$f0))) return(done(FALSE, "the objective did not improve", shift_se))
  done(TRUE, NULL, shift_se, p1)
}

# RQMC 的蒙地卡羅誤差（A3，TE194）。擬合只用一組固定的隨機節點，換一組節點估計值會變。在 par_hat 上換 reps 組新的
# 節點（點數不變），各算一次梯度 g_r，一步 Newton 的位移 −H⁻¹ g_r 就是第 r 組會得到的估計值減 par_hat。位移的標準差是
# par_hat 的 MC 標準差（對節點，資料固定），和 SE（對資料）是兩回事。reps = 8 時這個標準差自己的相對誤差約 1/√14 = 27%。
# 對照（5 維、N 500、K 256、8 個種子各重新擬合）：實際 ÷ 預測的均方根 0.93，各參數中位數 0.81；最難估的參數高估到
# 2 至 3 倍，所以 max_ratio 偏保守
# onestep：par_hat 補過精確修正時，估計值是中心隨參數移動的目標的駐點，梯度要用同一個目標算
is_mc_error <- function(prog, qi, par_hat, H, onestep, reps = getOption("jaba.torch.mc_reps", 8L), u_start = NULL) {
  reps <- as.integer(reps)
  if (!identical(qi$rule, "is") || is.null(H) || length(par_hat) == 0L || reps < 2L) return(NULL)
  t0 <- proc.time()[["elapsed"]]
  V <- tryCatch(solve(H), error = function(e) NULL)
  if (is.null(V) || any(!is.finite(diag(V))) || any(diag(V) <= 0)) return(NULL)
  seed0 <- getOption("jaba.torch.is_seed", 20261217L)
  old <- options(jaba.torch.jit = FALSE, jaba.torch.theta_onestep = onestep)
  on.exit(options(old), add = TRUE)
  p0 <- as.numeric(par_hat)
  one <- function(r) {
    # 種子離擬合（seed0）和 quad_check（seed0 + 7919）都遠
    old_seed <- options(jaba.torch.is_seed = seed0 + 104729L * r)
    on.exit(options(old_seed))
    tryCatch({
      ob <- suppressMessages(objective_from_prog(prog, points = qi$points, adaptive = TRUE))
      inner_mode_set(ob, u_start)
      nll <- as.numeric(ob$fn(p0))
      c(nll, as.numeric(ob$gr(p0)))
    }, error = function(e) NULL)
  }
  ev <- do.call(cbind, lapply(seq_len(reps), one))
  if (is.null(ev) || ncol(ev) < reps || any(!is.finite(ev))) return(NULL)
  mc_sd <- apply(V %*% ev[-1L, , drop = FALSE], 1L, stats::sd)
  ratio <- mc_sd / sqrt(diag(V))
  nm <- names(par_hat)
  list(sd = stats::setNames(mc_sd, nm), ratio = stats::setNames(ratio, nm), max_ratio = max(ratio),
    loglik_sd = stats::sd(ev[1L, ]), K = qi$points, reps = reps, time = proc.time()[["elapsed"]] - t0)
}

# q 點對 2q 點的求積檢查（2026-12-13，探測 D 格；F1 改判準，12-15 科學組與工程組）。只對乘積 Gauss-Hermite
# （沒給固定格點時）做。在估計值上重建目標函數（新的自適應中心），各用 q 與 q2 點算一次：
#   |nll_fit - nll_q| > tol：擬合時凍結的中心過時，回報的 nll 不是真的
#   位移 / SE > shift_tol：換成 q2 點時估計值會移動。用 2q 目標函數的一步 Newton：δ = H⁻¹ (g_2q − g_hat)，
#     shift_se = max_k |δ_k| / SE_k。H 是擬合用的 Hessian（q 點），一步就夠：q 與 2q 的 Hessian 只差求積誤差
#   |nll_q - nll_q2| > tol 但位移小：估計值穩定，只有 logLik（LRT、AIC）差了這麼多，只發訊息
# 以前直接拿 |nll_q - nll_q2| 當判準：旗艦型 c（d = 2，5 點）差 0.3 而估計值只移 0.024 SE，誤報。
# 沒有 H（se = FALSE）或 H 不正定時退回舊判準。tol = 0.1（對數概似單位）：LRT 1 個自由度臨界值 1.92 的零頭；
# shift_tol = 0.1 SE：區間端點移動不到 SE 的十分之一，不改變推論
# RQMC（d ≥ 5）：q 是總點數 K，換成另一組打亂的 2K 點，所以位移與 logLik 的差都含 MC 誤差。logLik 的 MC 誤差在
# K = 512 時約 0.4 到 0.7（TE183），沒有 H 時不拿它當不穩定的判準，只發訊息
# q2 = 2q，但每單位節點數超過 20000 時降到 q2^d <= 20000 的最大值（d = 4 時 11 點，d = 5 時 7 點）
quad_stability_check <- function(prog, adaptive, par_hat, nll_fit, qi, H = NULL, g_hat = NULL,
                                 tol = 0.1, shift_tol = 0.1) {
  if (is.null(qi) || !qi$rule %in% c("product", "stroud7", "is") || !is.finite(nll_fit)) return(NULL)
  d <- qi$d_u
  # 非乘積的規則（只有測試用的 Stroud）拿預設點數的乘積規則來比
  is_rq <- identical(qi$rule, "is")
  q <- if (qi$rule %in% c("product", "is")) as.integer(qi$points) else as.integer(default_quad_points(d))
  q2 <- 2L * q
  while (!is_rq && q2^d > 20000 && q2 > q + 1L) q2 <- q2 - 1L
  if (q2 <= q) return(NULL)
  at <- function(pts, grad = FALSE, new_seed = FALSE, u_start = NULL) {
    # 檢查物件只在 par_hat 求值幾次，錄 tape 的成本收不回來，一律直譯（TE137：型 c 11.2 → 8.5 s，數值相同；
    # 不走 linpred 時兩者一樣快，TE136）
    # 通用 AD 路徑（jaba.torch.sead）不適用：直譯時它每次求值都在 R 裡重解眾數，grm、N 500 整個擬合 285 s 有 264 s
    # 花在這個檢查（TE234）
    if (!isTRUE(getOption("jaba.torch.sead"))) {
      old_jit <- options(jaba.torch.jit = FALSE)
      on.exit(options(old_jit), add = TRUE)
    }
    if (new_seed) {
      old_seed <- options(jaba.torch.is_seed = getOption("jaba.torch.is_seed", 20261217L) + 7919L)
      on.exit(options(old_seed), add = TRUE)
    }
    ob <- suppressMessages(objective_from_prog(prog, points = pts, adaptive = adaptive))
    inner_mode_set(ob, u_start)
    # 新物件的內層 laplace() 值從 0 起（torch_laplace_prog.R 的 cache$u），θ 的中心若直接凍結在那裡就放錯地方，
    # 檢查會誤報（第十輪 M_B：擬合值 46481.1979，換新中心 10 點 46483.1674，20 點 46481.2022）。
    # 先像擬合一樣把中心換到 par_hat 的眾數上，換到不再移動（同 lq_attach_unit_ll 的迴圈）
    # 通用 AD 路徑由 C++ 引擎求值時，每次求值自己解眾數，不需要先換中心（換中心走的是 R 版的找眾數，很慢）
    nll_cpp <- NULL
    if (isTRUE(getOption("jaba.torch.sead"))) {
      v <- tryCatch(as.numeric(ob$fn(par_hat)), error = function(e) NA_real_)
      if (identical(ob$env$sead_state$engine, "cpp") && is.finite(v)) nll_cpp <- v
    }
    if (is.null(nll_cpp) && is.function(ob$refresh_centers)) {
      for (r in seq_len(20L)) {
        sh <- tryCatch(as.numeric(ob$refresh_centers(par_hat))[1], error = function(e) NA_real_)
        if (!is.finite(sh) || sh < 1e-8) break
      }
    }
    nll <- nll_cpp %||% tryCatch(as.numeric(ob$fn(par_hat)), error = function(e) NA_real_)
    gr <- if (grad) tryCatch(as.numeric(ob$gr(par_hat)), error = function(e) NULL) else NULL
    list(nll = nll, gr = gr, u = inner_mode_get(ob))
  }
  use_shift <- !is.null(H) && length(par_hat) > 0L && all(is.finite(H))
  r_q <- at(q)
  # q 點那次從 0 找 ψ 的眾數，擬合停在別的眾數時 nll_q 會不同；2q 點接著從那個眾數出發
  r_q2 <- at(q2, grad = use_shift, new_seed = is_rq, u_start = r_q$u)
  nll_q <- r_q$nll
  nll_q2 <- r_q2$nll
  shift_se <- NA_real_
  shift <- NULL
  if (use_shift && length(r_q2$gr) == length(par_hat) && all(is.finite(r_q2$gr))) {
    g0 <- if (length(g_hat) == length(par_hat) && all(is.finite(g_hat))) g_hat else 0
    V <- tryCatch(solve(H), error = function(e) NULL)
    if (!is.null(V) && all(is.finite(diag(V))) && all(diag(V) > 0)) {
      shift <- stats::setNames(-as.numeric(V %*% (r_q2$gr - g0)), names(par_hat))
      shift_se <- max(abs(shift) / sqrt(diag(V)))
    }
  }
  fresh_ok <- is.finite(nll_q) && is.finite(nll_q2) && abs(nll_fit - nll_q) <= tol
  loglik_ok <- is.finite(nll_q) && is.finite(nll_q2) && abs(nll_q - nll_q2) <= tol
  criterion <- if (is.finite(shift_se)) "shift" else "nll"
  ok <- fresh_ok && (if (criterion == "shift") shift_se <= shift_tol else loglik_ok || (is_rq && is.finite(nll_q2)))
  list(ok = ok, criterion = criterion, rule = qi$rule, q = q, q2 = q2, nll_fit = nll_fit, nll_q = nll_q, nll_2q = nll_q2,
    diff_q_fit = nll_q - nll_fit, diff_2q_q = nll_q2 - nll_q, shift = shift, shift_se = shift_se,
    loglik_ok = loglik_ok, tol = tol, shift_tol = shift_tol)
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
  # 通用 AD 路徑、θ 是 1 維：C++ 的 "hess" 模式（對 p 再微分一次）比 2d 次梯度的中央差分快約 2 倍（TE229）。
  # 多維時二階圖太大，反而慢（TE220），仍用差分。用一個方向的梯度差分抽查，不合就退回差分
  st <- obj$env$sead_state
  if (!is.null(st) && identical(st$engine, "cpp") && identical(obj$env$sead_d_u, 1L) && length(par) > 0L) {
    H <- tryCatch({
      y <- st$run("hess", tt(unname(as.numeric(par))))
      if (is.null(y)) NULL else as.matrix(y[[1L]]$cpu())
    }, error = function(e) NULL)
    if (!is.null(H) && all(is.finite(H))) {
      v <- rep(c(1, -1), length.out = length(par)) / sqrt(length(par))
      h <- 1e-5 * max(1, max(abs(par)))
      fd <- (obj$gr(par + h * v) - obj$gr(par - h * v)) / (2 * h)
      hv <- as.numeric(H %*% v)
      if (all(is.finite(fd)) && max(abs(hv - fd)) <= tol * max(1, max(abs(fd)))) return(H)
    }
    return(NULL)
  }
  # 分塊累加時不建整張圖的二階圖（記憶體），改用梯度的中央差分
  if (isTRUE(obj$env$theta_chunked)) return(NULL)
  # 列由 C++ 核心算時梯度很便宜，而二階圖每個「列 × 節點」約要 2 KB（1 維 2PL、N 20000：1.7 → 10.5 GB，TE191）。
  # 大到 1e5 格以上就用差分（GRM、N 2000、20 題：整個擬合 28 → 14 s，SE 相對差 5e-7，TE193）
  if (isTRUE(obj$env$theta_linpred) && obj$env$quad_info$Q * sum(obj$env$unit_n_obs) >= 1e5) return(NULL)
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

# lkj_corr() 的相關矩陣（F7，12-15 科學組）：R 是 R_cpc 的決定性函數，report 與 summary_orig 原本只給 R_cpc
# （u = (z + 1) / 2，不是相關係數），fit$report$R 還會靠 $ 的部分比對拿到 R_cpc。公式同 jaba.ir 的 dsl_lkj：
# z = 2 plogis(x) − 1，L[r, c] = z[r, c] sqrt(1 − Σ_{m<c} L[r, m]²)，L[r, r] = sqrt(1 − Σ_{m<r} L[r, m]²)，R = L Lᵀ
lkj_vars <- function(model) {
  if (!inherits(model, "jaba_dsl")) return(list())
  stmts <- as.list(model$expr)
  if (length(stmts) > 0L && identical(stmts[[1]], as.name("{"))) stmts <- stmts[-1]
  out <- list()
  for (s in stmts) {
    if (!(is.call(s) && identical(s[[1]], as.name("~")) && length(s) == 3L && is.name(s[[2]]))) next
    r <- cut_peel(s[[3]])$dist
    if (is.call(r) && identical(r[[1]], as.name("lkj_corr"))) out[[as.character(s[[2]])]] <- TRUE
  }
  names(out)
}

# x：logit 尺度的 R_cpc（torch 張量，長度 K(K − 1)/2，先列後欄）→ 下三角相關（同樣順序）與整個 R
lkj_corr_t <- function(x) {
  M <- as.integer(x$numel())
  K <- as.integer(round((1 + sqrt(1 + 8 * M)) / 2))
  pairs <- which(lower.tri(diag(K)), arr.ind = TRUE)
  pairs <- pairs[order(pairs[, 1], pairs[, 2]), , drop = FALSE]
  z <- torch::torch_sigmoid(x) * 2 - 1
  L <- vector("list", K * K)
  at <- function(r, c) (r - 1L) * K + c
  for (r in seq_len(K)) {
    acc <- NULL
    for (c in seq_len(r)) {
      if (r == 1L) {
        L[[at(r, c)]] <- tt(1)
      } else if (c == r) {
        L[[at(r, c)]] <- torch::torch_sqrt(-acc + 1) # 張量在左：R 純量在左會把 0 維張量升成 float32
      } else {
        zz <- z[which(pairs[, 1] == r & pairs[, 2] == c)]
        L[[at(r, c)]] <- if (c == 1L) zz else zz * torch::torch_sqrt(-acc + 1) # 張量在左：R 純量在左會把 0 維張量升成 float32
      }
      if (c < r) acc <- if (is.null(acc)) L[[at(r, c)]]^2 else acc + L[[at(r, c)]]^2
    }
  }
  r_vec <- torch::torch_stack(lapply(seq_len(M), function(m) {
    rr <- pairs[m, 1]
    cc <- pairs[m, 2]
    Reduce(`+`, lapply(seq_len(cc), function(k) L[[at(rr, k)]] * L[[at(cc, k)]]))$reshape(1L)
  }))$reshape(c(-1L))
  list(r = r_vec, pairs = pairs, K = K)
}

lkj_corr_num <- function(x) {
  o <- lkj_corr_t(tt(as.numeric(x)))
  r <- as.numeric(o$r)
  R <- diag(o$K)
  R[o$pairs] <- r
  R[o$pairs[, 2:1, drop = FALSE]] <- r
  list(r = r, R = R, pairs = o$pairs)
}

# summary_orig 的相關列：一般方法用 delta 法（Jacobian 由 AD 算），區間在 atanh 尺度上建；ELGM 用格點加權
lkj_summary_rows <- function(model, par_hat, vcov_mat, x_nodes = NULL, w_nodes = NULL) {
  rows <- list()
  for (v in lkj_vars(model)) {
    idx <- which(names(par_hat) == paste0(v, "_cpc"))
    if (length(idx) == 0L) next
    x <- as.numeric(par_hat[idx])
    o <- lkj_corr_num(x)
    lbl <- sprintf("%s[%d,%d]", v, o$pairs[, 1], o$pairs[, 2])
    if (!is.null(x_nodes) && !is.null(w_nodes)) {
      rn <- t(apply(x_nodes[, idx, drop = FALSE], 1, function(xx) lkj_corr_num(xx)$r))
      if (length(idx) == 1L) rn <- matrix(rn, ncol = 1L)
      m_o <- colSums(w_nodes * rn)
      sd_o <- sqrt(pmax(colSums(w_nodes * (rn - rep(m_o, each = nrow(rn)))^2), 0))
      ctr <- m_o
    } else {
      x_t <- tt(x)$requires_grad_(TRUE)
      r_t <- lkj_corr_t(x_t)$r
      J <- t(vapply(seq_along(o$r), function(m) {
        as.numeric(torch::autograd_grad(r_t[m], x_t, retain_graph = TRUE)[[1L]])
      }, numeric(length(idx))))
      if (length(idx) == 1L) J <- matrix(J, nrow = 1L)
      V <- if (!is.null(vcov_mat)) vcov_mat[idx, idx, drop = FALSE] else NULL
      sd_o <- if (!is.null(V) && all(is.finite(V))) sqrt(pmax(diag(J %*% V %*% t(J)), 0)) else rep(NA_real_, length(o$r))
      m_o <- o$r
      ctr <- o$r
    }
    zc <- atanh(pmin(pmax(ctr, -1 + 1e-12), 1 - 1e-12))
    zs <- sd_o / (1 - ctr^2)
    rows[[length(rows) + 1L]] <- data.frame(par = lbl, transform = "lkj_corr", mean = m_o, sd = sd_o,
      q025 = tanh(zc - stats::qnorm(0.975) * zs), q500 = ctr, q975 = tanh(zc + stats::qnorm(0.975) * zs),
      stringsAsFactors = FALSE)
  }
  if (length(rows) == 0L) NULL else do.call(rbind, rows)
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

# 純 Laplace（沒有 integrate()）的 backend 標籤：依通用 Laplace 偵測到的結構
torch_laplace_backend <- function(o) {
  li <- o$laplace_inner
  lab <- if (isTRUE(li$is_schur)) "torch_laplace_schur" else if (isTRUE(li$is_block)) "torch_laplace_block" else "torch_laplace_dense"
  if (is.environment(o$env)) o$env$backend <- lab
  o
}
