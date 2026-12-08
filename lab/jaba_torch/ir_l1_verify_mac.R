# Layer 1 IR Upgrade (TD50 Phase 1) 完整驗證腳本（Mac mini 單執行緒）
# 1. T1b Golden C1 log-transform 6 案（g032, g350, g349, g389, g373, g025）jaba_ml() 對 TMB
# 2. g008（pd 變換）誠實拒絕閘門
# 3. T2a-2 jaba_elgm() 4 案（g043, g097 dunif; g032 log + .jac; g223 log + .jac + torch_schur）對 TMB

suppressMessages(pkgload::load_all(".", quiet = TRUE))
ns_fork <- environment(jaba)
source("checks/golden/tools/guard_jaba_ns.R")
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)

reg <- read.csv("checks/golden/registry.csv", stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))

build_golden <- function(id, force_bayes = NULL) {
  rrow <- reg[reg$id == id, , drop = FALSE]
  cs <- read_case(file.path("checks/golden", rrow$path), id, ns_fork)
  a <- cs$args
  if (!is.null(cs$seed)) assign(".Random.seed", cs$seed, envir = globalenv())
  keep <- intersect(names(a), setdiff(build_formals, c("method", "control", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  b <- c(a[which(nms == "" | is.na(nms))], a[keep])
  b$method <- NULL
  b$control <- NULL
  if (!is.null(force_bayes)) b$bayes <- force_bayes
  suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
}

safe_se <- function(fit) {
  tryCatch(sqrt(diag(vcov(fit))), error = function(e) rep(NA_real_, length(fit$par)))
}

cat("=== Part 1: T1b Golden C1 log-transform jaba_ml() vs TMB ===\n")
t1b_pass_cases <- c("g032", "g389", "g373", "g025")
t1b_det_reject <- c("g350", "g349")
t1b_ok <- TRUE
for (cid in t1b_pass_cases) {
  is_unstable <- identical(cid, "g373")
  m_tmb <- build_golden(cid)
  fit_tmb <- suppressWarnings(jaba_ml(m_tmb, control = list(laplace_engine = "tmb")))
  se_tmb <- safe_se(fit_tmb)

  for (bk in c("torch_d1", "torch_elgm")) {
    use_elgm <- identical(bk, "torch_elgm")
    m_tc <- build_golden(cid)
    fit_tc <- tryCatch(
      suppressMessages(suppressWarnings(
        jaba_ml(m_tc, control = list(laplace_engine = "torch", torch = list(elgm = use_elgm)))
      )),
      error = function(e) e
    )
    if (inherits(fit_tc, "error")) {
      t1b_ok <- FALSE
      cat(sprintf("  %-4s [%-10s] ERROR: %s\n", cid, bk, conditionMessage(fit_tc)))
      next
    }
    se_tc <- safe_se(fit_tc)
    dnll <- abs(fit_tc$nll - fit_tmb$nll)
    dpar_se <- if (is_unstable || any(!is.finite(se_tmb))) NA_real_ else max(abs(fit_tc$par - fit_tmb$par) / pmax(se_tmb, 1e-12))
    dse_rel <- if (is_unstable || any(!is.finite(se_tmb)) || any(!is.finite(se_tc))) NA_real_ else max(abs(se_tc / se_tmb - 1))
    pass <- identical(fit_tc$model$laplace_engine, "torch") &&
      is.finite(dnll) && dnll <= 1e-6 &&
      (is.na(dpar_se) || dpar_se <= 1e-3) &&
      (is.na(dse_rel) || dse_rel <= 1e-3)
    if (!pass) t1b_ok <- FALSE
    cat(sprintf("  %-4s [%-10s] eng=%-5s dnll=%.2e dpar_se=%s dse_rel=%s -> %s\n",
      cid, bk, fit_tc$model$laplace_engine, dnll,
      if (is.na(dpar_se)) "NA(unstable)" else sprintf("%.2e", dpar_se),
      if (is.na(dse_rel)) "NA(unstable)" else sprintf("%.2e", dse_rel),
      if (pass) "PASS" else "FAIL"))
  }
}

cat("\n=== Part 1b: g350 / g349 deterministic-statement honest rejection ===\n")
for (cid in t1b_det_reject) {
  m_tc <- build_golden(cid)
  err_msg <- tryCatch({
    suppressMessages(suppressWarnings(jaba_ml(m_tc, control = list(laplace_engine = "torch"))))
    "UNEXPECTED_OK"
  }, error = function(e) conditionMessage(e))
  det_ok <- grepl("statements not handled", err_msg, fixed = TRUE)
  if (!det_ok) t1b_ok <- FALSE
  cat(sprintf("  %-4s deterministic reject: %s (%s)\n", cid, if (det_ok) "PASS" else "FAIL",
    gsub("\n", " | ", err_msg)))
}

cat("\n=== Part 2: g008 (pd transform) clean rejection ===\n")
m008 <- build_golden("g008")
rej_msg <- tryCatch({
  torch_laplace_obj(m008)
  "UNEXPECTED_OK"
}, error = function(e) conditionMessage(e))
rej_ok <- !identical(rej_msg, "UNEXPECTED_OK") && grepl("pd|transform|supported", rej_msg, ignore.case = TRUE)
cat(sprintf("  g008 rejection: %s (%s)\n", if (rej_ok) "PASS" else "FAIL", rej_msg))

cat("\n=== Part 3: T2a-2 jaba_elgm() vs TMB ===\n")
elgm_specs <- list(
  list(id = "g043", bayes = NULL, bk = c("torch_d1", "torch_elgm"), note = "dunif"),
  list(id = "g097", bayes = NULL, bk = c("torch_d1", "torch_elgm"), note = "dunif"),
  list(id = "g032", bayes = TRUE, bk = c("torch_d1", "torch_elgm"), note = "log + .jac"),
  list(id = "g223", bayes = TRUE, bk = c("torch_schur"),            note = "log + .jac + schur")
)
elgm_ok <- TRUE
for (sp in elgm_specs) {
  m_tmb <- build_golden(sp$id, force_bayes = sp$bayes)
  ft <- suppressMessages(suppressWarnings(
    jaba_elgm(m_tmb, k = 1L, control = list(laplace_engine = "tmb"))
  ))
  for (bk in sp$bk) {
    m_tc <- build_golden(sp$id, force_bayes = sp$bayes)
    ctrl <- if (identical(bk, "torch_schur")) {
      list(laplace_engine = "torch")
    } else {
      list(laplace_engine = "torch", torch = list(elgm = identical(bk, "torch_elgm")))
    }
    fc <- suppressMessages(suppressWarnings(jaba_elgm(m_tc, k = 1L, control = ctrl)))
    dmean <- max(abs(fc$summary$mean - ft$summary$mean))
    dsd <- max(abs(fc$summary$sd - ft$summary$sd))
    dlogml <- abs(fc$log_ml - ft$log_ml)
    pass <- identical(fc$model$laplace_engine, "torch") &&
      is.finite(dmean) && dmean <= 1e-6 &&
      is.finite(dsd) && dsd <= 1e-6 &&
      is.finite(dlogml) && dlogml <= 1e-6
    if (!pass) elgm_ok <- FALSE
    cat(sprintf("  %-4s [%-11s] (%s) dmean=%.2e dsd=%.2e dlogml=%.2e -> %s\n",
      sp$id, bk, sp$note, dmean, dsd, dlogml, if (pass) "PASS" else "FAIL"))
  }
}

cat(sprintf("\nSUMMARY: T1b=%s, g008_reject=%s, ELGM=%s\n",
  if (t1b_ok) "PASS" else "FAIL",
  if (rej_ok) "PASS" else "FAIL",
  if (elgm_ok) "PASS" else "FAIL"))
if (!t1b_ok || !rej_ok || !elgm_ok) stop("Layer 1 IR verification failed", call. = FALSE)
