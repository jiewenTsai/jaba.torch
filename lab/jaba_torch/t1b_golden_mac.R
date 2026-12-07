# T1b Part A: Golden C1 純 Laplace 完整 jaba_ml() 驗證（Mac mini 單執行緒）
# 支援 6 案：g015, g023, g043, g097, g235, g319
# 誠實拒絕 8 案（含 log/pd 變換或 dunif 尚未接線 T3a）：g032, g350, g349, g389, g373, g008, g223, g025

suppressMessages(pkgload::load_all(".", quiet = TRUE))
ns_fork <- environment(jaba)
source("checks/golden/tools/guard_jaba_ns.R")
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)

reg <- read.csv("checks/golden/registry.csv", stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))

build_golden <- function(id) {
  rrow <- reg[reg$id == id, , drop = FALSE]
  cs <- read_case(file.path("checks/golden", rrow$path), id, ns_fork)
  a <- cs$args
  if (!is.null(cs$seed)) assign(".Random.seed", cs$seed, envir = globalenv())
  keep <- intersect(names(a), setdiff(build_formals, c("method", "control", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  b <- c(a[which(nms == "" | is.na(nms))], a[keep])
  b$method <- NULL
  b$control <- NULL
  suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
}

safe_se <- function(fit) {
  tryCatch(sqrt(diag(vcov(fit))), error = function(e) rep(NA_real_, length(fit$par)))
}

cases <- c("g015", "g023", "g043", "g097", "g235", "g319")
rows <- list()

cat("=== Part A1: Golden C1 純 Laplace 完整 jaba_ml() 對 TMB ===\n")
for (cid in cases) {
  is_unstable <- identical(cid, "g373")
  m_tmb <- build_golden(cid)
  t0 <- proc.time()[["elapsed"]]
  fit_tmb <- suppressWarnings(jaba_ml(m_tmb, control = list(laplace_engine = "tmb")))
  sec_tmb <- proc.time()[["elapsed"]] - t0
  se_tmb <- safe_se(fit_tmb)

  for (bk in c("torch_d1", "torch_elgm")) {
    use_elgm <- identical(bk, "torch_elgm")
    m_tc <- build_golden(cid)
    t1 <- proc.time()[["elapsed"]]
    fit_tc <- suppressMessages(suppressWarnings(
      jaba_ml(m_tc, control = list(laplace_engine = "torch", torch = list(elgm = use_elgm)))
    ))
    sec_tc <- proc.time()[["elapsed"]] - t1
    se_tc <- safe_se(fit_tc)

    dnll <- abs(fit_tc$nll - fit_tmb$nll)
    dpar_se <- if (is_unstable || any(!is.finite(se_tmb))) {
      NA_real_
    } else {
      max(abs(fit_tc$par - fit_tmb$par) / pmax(se_tmb, 1e-12))
    }
    dse_rel <- if (is_unstable || any(!is.finite(se_tmb)) || any(!is.finite(se_tc))) {
      NA_real_
    } else {
      max(abs(se_tc / se_tmb - 1))
    }
    pass <- (dnll <= 1e-6) &&
      (is_unstable || (is.finite(dpar_se) && dpar_se <= 1e-3 && is.finite(dse_rel) && dse_rel <= 1e-3))

    actual_bk <- if (!is.null(fit_tc$model$obj$jaba_torch_laplace$backend)) {
      fit_tc$model$obj$jaba_torch_laplace$backend
    } else if (!is.null(fit_tc$model$obj$torch_elgm)) {
      "torch_elgm"
    } else {
      bk
    }

    rows[[length(rows) + 1L]] <- data.frame(
      id = cid,
      requested = bk,
      actual_backend = actual_bk,
      unstable = is_unstable,
      nll_tmb = fit_tmb$nll,
      nll_torch = fit_tc$nll,
      dnll = dnll,
      max_dpar_se = dpar_se,
      max_dse_rel = dse_rel,
      sec_tmb = round(sec_tmb, 3),
      sec_torch = round(sec_tc, 3),
      pass = pass,
      stringsAsFactors = FALSE
    )
    cat(sprintf("%-5s %-10s (%-13s) | dnll=%.2e dpar/SE=%.2e dSE_rel=%.2e | tmb=%.2fs torch=%.2fs | pass=%s\n",
      cid, bk, actual_bk, dnll,
      ifelse(is.na(dpar_se), -1, dpar_se),
      ifelse(is.na(dse_rel), -1, dse_rel),
      sec_tmb, sec_tc, pass))
  }
}

df <- do.call(rbind, rows)
write.csv(df, "lab/jaba_torch/t1b_golden_mac.csv", row.names = FALSE)

cat("\n=== Part A2: 誠實拒絕檢核（g032, g350, g349, g389, g373, g008, g223, g025）===\n")
rej_ok <- TRUE
for (rid in c("g032", "g350", "g349", "g389", "g373", "g008", "g223", "g025")) {
  m_r <- build_golden(rid)
  res <- tryCatch(
    jaba_ml(m_r, control = list(laplace_engine = "torch", torch = list(elgm = FALSE))),
    error = function(e) e
  )
  is_err <- inherits(res, "error")
  rej_ok <- rej_ok && is_err
  cat(sprintf("%s rejected=%s | msg=%s\n",
    rid, is_err, if (is_err) conditionMessage(res) else "NO_ERROR"))
}

cat(sprintf("\nSummary: %d / %d ML comparisons PASS, rejections=%s\n",
  sum(df$pass), nrow(df), rej_ok))
if (!all(df$pass) || !rej_ok) stop("T1b Golden verification failed!")
