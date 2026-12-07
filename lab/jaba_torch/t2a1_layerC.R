# T2a-1 層 C（研究組 prep_T1b_T2a §2.1、P-T2a-9；eng_T2a1.md E5）：torch 不該介入或要拒絕的案。
# 每案建兩次新的模式，一次不指定引擎（RTMB），一次 control = list(laplace_engine = "torch")，比結果是否逐位相同；
# 並和研究組 a5f2cd6 的 elgm_ref 比。用法：JABA_SRC=<jaba.torch 根目錄> bash run.sh t2a1_layerC.R <case,...>
Sys.setenv(NOT_CRAN = "true")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
snap <- file.path(root, "checks/golden/jaba_a5f2cd6")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC"), quiet = TRUE))
cat("namespace:", environmentName(environment(jaba)), "\n")
# BUGS 前端移除之後（TD-O、TD-P）：golden 案多是 BUGS 碼，打開內部入口；build 引數從 jaba_build_code() 取
options(jaba.internal_bugs = TRUE)
ns_jaba <- environment(jaba)
build_formals <- names(formals(if (exists("jaba_build_code", envir = ns_jaba)) get("jaba_build_code", envir = ns_jaba) else jaba))
reg <- utils::read.csv(file.path(root, "checks/golden/registry.csv"), stringsAsFactors = FALSE)
ref_dir <- file.path(root, "lab/research/review/prepG/elgm_ref")
# 以下三個建模函數照抄研究組 prepG/elgm_ref.R 與 a5f2cd6 的 bench/elgm/common.R（common.R 會 load_all 快照，所以不 source）
build_args <- function(a) {
  keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  unnamed <- which(nms == "" | is.na(nms))
  b <- c(a[unnamed], a[keep])
  b$bayes <- NULL
  b
}
golden_model <- function(id, bayes = TRUE) {
  r <- reg[reg$id == id, ]
  case <- readRDS(file.path(root, "checks/golden", r$path))
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  a <- build_args(case$args)
  a$bayes <- bayes
  suppressWarnings(suppressMessages(do.call(jaba, a, quote = TRUE)))
}
bench_eight <- function() {
  src <- readLines(file.path(snap, "tests/testthat/test-l3-latent.R"))
  env <- new.env()
  eval(parse(text = src[1:grep("^test_that", src)[1] - 1]), env)
  dat <- env$eight_schools()
  jaba(env$eight_code, dat, bayes = TRUE)
}
bench_2pl <- function(bayes = TRUE) {
  twopl <- jaba_model({
    a ~ lognormal(0, 1, dim = n_item)
    b ~ normal(0, 5, dim = n_item)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]))
  })
  set.seed(2)
  n <- 3000
  j <- 8
  th <- rnorm(n)
  a <- runif(j, 0.7, 2)
  b <- rnorm(j)
  yy <- matrix(rbinom(n * j, 1, plogis(outer(th, b, "-") * rep(a, each = n))), n)
  dat <- list(y = as.vector(yy), person = rep(seq_len(n), j), item = rep(seq_len(j), each = n), n = n, n_item = j)
  jaba(twopl, data = dat, bayes = bayes)
}
torch_ctrl <- list(laplace_engine = "torch", torch = list(chunks = 4, threads = 1))
run_one <- function(cs, ctrl) {
  set.seed(11)
  t0 <- proc.time()[["elapsed"]]
  out <- tryCatch(suppressWarnings(switch(cs,
    eight = jaba_elgm(bench_eight(), control = ctrl),
    g400 = jaba_elgm(golden_model("g400"), control = ctrl),
    g189 = jaba_elgm(golden_model("g189"), control = ctrl),
    twopl_ml = jaba_ml(bench_2pl(FALSE), control = ctrl),
    twopl_k1 = jaba_elgm(bench_2pl(TRUE), k = 1, control = ctrl),
    g289 = {
      case <- readRDS(file.path(root, "checks/golden", reg$path[reg$id == "g289"]))
      do.call(jaba, c(case$args, list(control = ctrl)), quote = TRUE)
    }
  )), error = function(e) e)
  sec <- proc.time()[["elapsed"]] - t0
  if (inherits(out, "error")) return(list(error = conditionMessage(out), sec = sec))
  val <- if (inherits(out, "jaba_fit")) list(nll = out$nll, par = out$par, engine = out$laplace_engine) else
    list(log_ml = out$log_ml, summary = out$summary, mode = out$mode)
  c(val, list(sec = sec))
}
cases <- strsplit(commandArgs(TRUE)[1], ",")[[1]]
res <- list()
for (cs in cases) {
  a <- run_one(cs, list())
  b <- run_one(cs, torch_ctrl)
  strip <- function(x) x[setdiff(names(x), "sec")]
  same <- identical(strip(a), strip(b))
  ref_file <- file.path(ref_dir, paste0(cs, ".rds"))
  vs_ref <- if (file.exists(ref_file) && is.null(a$error)) {
    r <- readRDS(ref_file)
    sprintf("vs a5f2cd6: log_ml identical %s, summary identical %s", identical(r$log_ml, a$log_ml),
      identical(r$summary, a$summary))
  } else ""
  cat(sprintf("%-9s RTMB: %s (%.1f s) | torch: %s (%.1f s) | identical: %s %s\n", cs,
    a$error %||% format(a$log_ml %||% a$nll, digits = 16), a$sec, b$error %||% format(b$log_ml %||% b$nll, digits = 16),
    b$sec, same, vs_ref))
  res[[cs]] <- list(rtmb = a, torch = b, identical = same)
}
saveRDS(res, sprintf("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/t2a1_layerC_%s.rds",
  paste(cases, collapse = "_")))
