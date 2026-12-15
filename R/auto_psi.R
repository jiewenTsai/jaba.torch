# auto-psi（12-15 科學組原型；TD68 使用者決定照 INLA 慣例）：method = "elgm" 時把「固定效果」放進潛在場 ψ
# （等同加 |> laplace()），外層 φ 只留超參數。三條規則就是潛在高斯模式（LGM）對潛在場的定義，全部成立才移：
#   (i)   先驗是 normal(...) 或 flat()，引數裡沒有任何參數（只有常數與資料）；沒有寫 |> laplace()／integrate()／vi()
#   (ii)  不出現在其他參數的先驗或決定式（<-）裡
#   (iii) 只出現在觀測值的線性預測子引數（logit、probit、mu、mean、log、eta）裡，而且是線性的：
#         把 v、v[...] 換成符號 .V、其他 x[...] 換成新符號後，D(expr, ".V") 不含 .V
# ELGM 的摘要對移進 ψ 的參數用格點上條件眾數與條件 SD 的混合（auto_psi_mixture）
AUTO_PSI_LP_ARGS <- c("logit", "probit", "mu", "mean", "log", "eta", "cloglog")

auto_psi_stmts <- function(model) {
  ex <- model$expr
  if (!is.call(ex) || !identical(ex[[1L]], as.name("{"))) return(NULL)
  as.list(ex)[-1L]
}

auto_psi_candidates <- function(model, data) {
  st <- auto_psi_stmts(model)
  if (is.null(st)) return(character())
  dnames <- names(data)
  is_tilde <- vapply(st, \(s) is.call(s) && identical(s[[1L]], as.name("~")) && is.name(s[[2L]]), logical(1))
  is_det <- vapply(st, \(s) is.call(s) && (identical(s[[1L]], as.name("<-")) || identical(s[[1L]], as.name("="))), logical(1))
  lhs <- vapply(st, \(s) if (is.call(s) && length(s) >= 2L && is.name(s[[2L]])) as.character(s[[2L]]) else NA_character_, character(1))
  obs <- is_tilde & lhs %in% dnames
  par_idx <- which(is_tilde & !obs)
  params <- c(lhs[par_idx], lhs[is_det])
  out <- character()
  for (i in par_idx) {
    v <- lhs[i]
    rhs <- st[[i]][[3L]]
    if (!is.call(rhs)) next
    fn <- as.character(rhs[[1L]])
    if (!fn %in% c("normal", "flat")) next # 已有 laplace()／integrate()／vi()／T() 等都不是 normal 外層呼叫
    if (any(all.vars(rhs) %in% params)) next # (i) 先驗引數不含參數
    # (ii) 不在其他參數的先驗或決定式裡
    others <- setdiff(c(par_idx, which(is_det)), i)
    if (any(vapply(others, \(j) v %in% all.vars(st[[j]][[3L]]), logical(1)))) next
    # (iii) 只在觀測值的線性預測子引數裡、線性
    in_obs <- which(obs & vapply(st, \(s) is.call(s) && length(s) >= 3L && v %in% all.vars(s[[3L]]), logical(1)))
    if (length(in_obs) == 0L) next
    ok <- TRUE
    for (j in in_obs) {
      lik <- st[[j]][[3L]]
      if (!is.call(lik)) { ok <- FALSE; break }
      a <- as.list(lik)[-1L]
      an <- names(a) %||% rep("", length(a))
      for (k in seq_along(a)) {
        if (!v %in% all.vars(a[[k]])) next
        if (!an[k] %in% AUTO_PSI_LP_ARGS || !auto_psi_linear(a[[k]], v)) { ok <- FALSE; break }
      }
      if (!ok) break
    }
    if (ok) out <- c(out, v)
  }
  out
}

# 線性檢查：v 與 v[...] 換成 .V，其他索引 x[...] 換成新符號，D() 後不含 .V 就是線性
auto_psi_linear <- function(e, v) {
  cnt <- 0L
  sub <- function(x) {
    if (is.name(x)) return(if (identical(as.character(x), v)) as.name(".V") else x)
    if (!is.call(x)) return(x)
    if (identical(x[[1L]], as.name("["))) {
      if (is.name(x[[2L]]) && identical(as.character(x[[2L]]), v)) return(as.name(".V"))
      cnt <<- cnt + 1L
      return(as.name(paste0(".I", cnt)))
    }
    as.call(lapply(as.list(x), sub))
  }
  e2 <- sub(e)
  d1 <- tryCatch(stats::D(e2, ".V"), error = function(err) NULL)
  !is.null(d1) && !".V" %in% all.vars(d1)
}

auto_psi_rewrite <- function(model, moved) {
  ex <- model$expr
  for (i in seq_along(ex)[-1L]) {
    s <- ex[[i]]
    if (is.call(s) && identical(s[[1L]], as.name("~")) && is.name(s[[2L]]) && as.character(s[[2L]]) %in% moved) {
      s[[3L]] <- as.call(list(as.name("laplace"), s[[3L]]))
      ex[[i]] <- s
    }
  }
  model$expr <- ex
  model
}

# 格點上條件眾數與條件 SD 的混合：平均 Σw m、變異 Σw (s² + m²) − 平均²；分位數解混合常態的 CDF
# report_rows：cores > 1 時由 ELGM 的工作行程平行算各格點的 report（elgm_worker_pool），否則主行程逐點算
auto_psi_mixture <- function(obj, x_mat, w_post, moved, report_rows = NULL) {
  reps <- if (is.function(report_rows)) report_rows(x_mat, moved) else
    lapply(seq_len(nrow(x_mat)), \(i) obj$report(unname(as.numeric(x_mat[i, ]))))
  rows <- list()
  nodes <- list()
  for (v in moved) {
    # 條件中心用三階 TMC 平均（report 有就用，否則眾數）：眾數混合在 logit 模型會讓平均偏約 0.1 SD（CCREM 的 mu）
    M <- do.call(cbind, lapply(reps, \(r) as.numeric(if (isTRUE(getOption("jaba.torch.auto_psi_tmc", TRUE)) && !is.null(r$tmc_mean[[v]])) r$tmc_mean[[v]] else r$mode[[v]])))
    S <- do.call(cbind, lapply(reps, \(r) as.numeric(r$sd[[v]])))
    if (is.null(M) || length(M) == 0L) next
    mu <- as.numeric(M %*% w_post)
    va <- as.numeric((M^2 + S^2) %*% w_post) - mu^2
    sdv <- ifelse(va > 0, sqrt(va), NA_real_)
    qf <- function(j, p) {
      cdf <- function(z) sum(w_post * stats::pnorm(z, M[j, ], S[j, ])) - p
      lo <- mu[j] - 10 * (sdv[j] %|na|% 1); hi <- mu[j] + 10 * (sdv[j] %|na|% 1)
      tryCatch(stats::uniroot(cdf, c(lo, hi))$root, error = function(e) NA_real_)
    }
    nm <- if (nrow(M) == 1L) v else paste0(v, "[", seq_len(nrow(M)), "]")
    nodes[[v]] <- list(par = nm, M = M, S = S)
    rows[[v]] <- data.frame(par = nm, mean = mu, sd = sdv,
      q025 = vapply(seq_len(nrow(M)), qf, numeric(1), p = 0.025),
      q500 = vapply(seq_len(nrow(M)), qf, numeric(1), p = 0.5),
      q975 = vapply(seq_len(nrow(M)), qf, numeric(1), p = 0.975), stringsAsFactors = FALSE)
  }
  try(obj$report(unname(as.numeric(x_mat[1L, ]))), silent = TRUE)
  out <- do.call(rbind, rows)
  if (!is.null(out)) attr(out, "nodes") <- nodes
  out
}

# torch_draws() 用：在格點列 idx 上，從條件常態 N(M, S) 抽移進 ψ 的參數（每一列一個抽樣）
auto_psi_draw <- function(nodes, idx) {
  cols <- lapply(nodes, function(nd) {
    m <- nd$M[, idx, drop = FALSE]
    s <- nd$S[, idx, drop = FALSE]
    z <- m + s * matrix(stats::rnorm(length(m)), nrow = nrow(m))
    out <- t(z)
    colnames(out) <- nd$par
    out
  })
  do.call(cbind, cols)
}

`%|na|%` <- function(a, b) if (is.na(a)) b else a

# |> outer()（TD68、TD69）：使用者把一個參數明確留在外層 φ，ELGM 的 INLA 慣例不會把它放進潛在場。
# jaba.ir 不認得 outer()，所以進 jaba.ir 之前先拿掉（dsl_strip_outer），被標的名稱另外記下（dsl_outer_vars）
DSL_PIPE_WRAPPERS <- c("outer", "laplace", "integrate", "quadrature", "grid", "enumerate", "vi", "cut", "fix")
dsl_outer_strip_rhs <- function(rhs) {
  if (!is.call(rhs)) return(rhs)
  if (identical(rhs[[1L]], as.name("outer"))) return(dsl_outer_strip_rhs(rhs[[2L]]))
  if (length(rhs) >= 2L && is.name(rhs[[1L]]) && as.character(rhs[[1L]]) %in% DSL_PIPE_WRAPPERS) {
    rhs[[2L]] <- dsl_outer_strip_rhs(rhs[[2L]])
  }
  rhs
}
dsl_outer_has <- function(rhs) {
  while (is.call(rhs) && is.name(rhs[[1L]]) && as.character(rhs[[1L]]) %in% DSL_PIPE_WRAPPERS) {
    if (identical(rhs[[1L]], as.name("outer"))) return(TRUE)
    if (length(rhs) < 2L) return(FALSE)
    rhs <- rhs[[2L]]
  }
  FALSE
}
dsl_outer_vars <- function(model) {
  st <- auto_psi_stmts(model)
  if (is.null(st)) return(character())
  out <- vapply(st, \(s) if (is.call(s) && identical(s[[1L]], as.name("~")) && is.name(s[[2L]]) &&
    dsl_outer_has(s[[3L]])) as.character(s[[2L]]) else NA_character_, character(1))
  out[!is.na(out)]
}
dsl_strip_outer <- function(model) {
  if (!inherits(model, "jaba_dsl")) return(model)
  ex <- model$expr
  if (!is.call(ex) || !identical(ex[[1L]], as.name("{"))) return(model)
  for (i in seq_along(ex)[-1L]) {
    s <- ex[[i]]
    if (is.call(s) && identical(s[[1L]], as.name("~")) && length(s) >= 3L) {
      s[[3L]] <- dsl_outer_strip_rhs(s[[3L]])
      ex[[i]] <- s
    }
  }
  model$expr <- ex
  model
}
