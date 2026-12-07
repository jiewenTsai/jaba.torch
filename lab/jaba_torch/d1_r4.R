# D1 R4（eng_D1 §3、§3.1）：指定 torch 時該報錯的地方都報錯、寫出原因，沒有一案回數字或默默用 TMB。
# 用法：bash run.sh d1_r4.R（JABA_SRC：分叉版）
# 1. 範圍外 31 案（d1_cases.csv 的 scope = out）：jaba_ml(..., control = torch)
# 2. g289（sandwich）、g293（md）：在第一步之前報錯（記時間）；g238 用預設 se（auto）也報錯
# 3. 不經過 ml_one() 主路徑的入口：weights（c1 型與 SEM）、blavaan、jaba_elgm()、jaba_mcmc()、n_starts、jaba_pbmi()
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
# TE28：readRDS 會載入已安裝的 jaba、蓋掉分叉版的 S3 方法（SE 被污染）；每讀一案就登記回去
ns_fork <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
source(file.path(root, "tests/testthat/helper-torch.R"))
options(jaba.internal_bugs = TRUE, jaba.torch_trace = TRUE)
torch::torch_set_num_threads(1L)
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
cs <- utils::read.csv(file.path(root, "lab/jaba_torch/d1_cases.csv"), stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))
build_args <- function(a) {
  keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  b <- c(a[which(nms == "" | is.na(nms))], a[keep])
  b$bayes <- NULL
  b
}
ml_torch_args <- function(case) {
  a <- case$args
  m0 <- if (is.null(a$method)) NA_character_ else match_method(a$method)
  if (is.na(m0) || m0 != "ml") a <- build_args(a)
  a$method <- "ml"
  ctrl <- a$control %||% list()
  ctrl$laplace_engine <- "torch"
  a$control <- ctrl
  a
}
n_torch <- function() length(torch_state$stats)
rows <- list()
record <- function(what, expr, expect_error = TRUE) {
  n0 <- n_torch()
  t0 <- proc.time()[["elapsed"]]
  r <- tryCatch(suppressWarnings(suppressMessages(expr)), error = function(e) e)
  sec <- proc.time()[["elapsed"]] - t0
  err <- inherits(r, "error")
  eng <- if (!err && is.list(r)) r$laplace_engine %||% NA_character_ else NA_character_
  ok <- if (expect_error) err else !err && identical(eng, "torch")
  msg <- if (err) conditionMessage(r) else sprintf("returned a fit, laplace_engine %s", eng)
  rows[[length(rows) + 1]] <<- data.frame(what = what, expect_error = expect_error, error = err, ok = ok,
    torch_objects = n_torch() - n0, sec = sec, message = substr(gsub("\n", " ", msg), 1, 300))
  cat(sprintf("%-40s %-4s err %-5s torch obj %d %6.1f s  %s\n", what, if (ok) "ok" else "FAIL", err, n_torch() - n0, sec,
    substr(gsub("\n", " ", msg), 1, 200)))
  invisible(r)
}

# 1. 範圍外
for (id in cs$id[cs$scope == "out"]) {
  case <- read_case(file.path(gdir, reg$path[reg$id == id]), id, ns_fork)
  record(sprintf("%s out of scope (%s)", id, substr(cs$why[cs$id == id], 1, 20)), {
    if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
    do.call(jaba_build_code, ml_torch_args(case), quote = TRUE)
  })
}
# 2. cut 的 se
for (id in c("g289", "g293", "g238")) {
  case <- read_case(file.path(gdir, reg$path[reg$id == id]), id, ns_fork)
  record(sprintf("%s cut se as written (default for g238)", id), {
    if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
    do.call(jaba_build_code, ml_torch_args(case), quote = TRUE)
  })
}
# 3. 其他入口
ctrl <- list(laplace_engine = "torch")
dat_c1 <- c1_data(100)
m_c1 <- jaba(c1_model(), dat_c1)
record("weights, c1 model (adaptive)", jaba_ml(m_c1, weights = rep(1, 100), control = ctrl))
dat_sem <- sem_data(60)
m_sem <- jaba(sem_model(), dat_sem)
record("weights, SEM (pure Laplace)", jaba_ml(m_sem, weights = rep(1, 60), control = ctrl))
if (requireNamespace("blavaan", quietly = TRUE)) {
  mb <- jaba(blavaan2bugs("visual =~ x1 + x2 + x3\n textual =~ x4 + x5 + x6\n x1 ~~ x4",
    data = lavaan::HolzingerSwineford1939, fun = "bcfa"))
  record("blavaan with residual covariance", jaba_ml(mb, control = ctrl))
}
record("jaba_elgm on pure Laplace", jaba_elgm(m_sem, control = ctrl))
record("jaba_mcmc on pure Laplace", jaba_mcmc(m_sem, control = ctrl, iter = 50))
ft <- record("jaba_ml torch (reference for below)", jaba_ml(m_sem, control = ctrl), expect_error = FALSE)
record("jaba_elgm(fit_torch$model) without control", jaba_elgm(ft$model))
record("jaba_vi(fit_torch$model)", jaba_vi(ft$model))
record("jaba_casewise(fit_torch)", jaba_casewise(ft))
record("simulate(fit_torch)", simulate(ft))
record("n_starts = 3 (each start through ml_one)", jaba_ml(m_sem, control = ctrl, n_starts = 3), expect_error = FALSE)
cat("torch objects built by n_starts = 3:", rows[[length(rows)]]$torch_objects, "(4 expected: 3 starts + the refit)\n")
case <- read_case(file.path(gdir, reg$path[reg$id == "g238"]), "g238", ns_fork)
a <- ml_torch_args(case)
a[[1]]$expr <- (function(x) {
  f <- function(y) {
    if (!is.call(y)) return(y)
    if (identical(y[[1]], as.name("cut"))) y$se <- "corrected"
    for (i in seq_along(y)[-1]) if (!is.null(y[[i]])) y[[i]] <- f(y[[i]])
    y
  }
  f(x)
})(a[[1]]$expr)
fc <- record("g238 cut ML torch, se = corrected", {
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  do.call(jaba_build_code, a, quote = TRUE)
}, expect_error = FALSE)
if (!inherits(fc, "error")) record("jaba_pbmi(cut torch fit)", jaba_pbmi(fc, n_boot = 3))
out <- do.call(rbind, rows)
utils::write.csv(out, file.path(root, "lab/jaba_torch/d1_r4.csv"), row.names = FALSE)
cat(sprintf("R4: %d of %d as expected; returned numbers where an error was expected: %d\n", sum(out$ok), nrow(out),
  sum(out$expect_error & !out$error)))
