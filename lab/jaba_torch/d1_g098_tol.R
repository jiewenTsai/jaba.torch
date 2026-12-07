# R1 的 g098：第一個探測點 gr 絕對差 7.4e-5（kill 門檻 1e-6）。內層停止條件 1e-8 與 1e-12 各算一次 torch 的 gr，
# 看差異是不是內層停止條件造成的。用法：bash run.sh d1_g098_tol.R（JABA_SRC：分叉版）
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
ns_fork <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
case <- read_case(file.path(gdir, reg$path[reg$id == "g098"]), "g098", ns_fork)
a <- case$args
keep <- intersect(names(a), setdiff(names(formals(jaba_build_code)), c("method", "...")))
nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
a <- c(a[which(nms == "" | is.na(nms))], a[keep])
a$bayes <- NULL
if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
m <- suppressMessages(do.call(jaba_build_code, a, quote = TRUE))
p <- m$obj$par
g_tmb <- as.numeric(m$obj$gr(p))
o <- torch_laplace_obj(m, p)
for (tol in c(1e-8, 1e-10, 1e-12)) {
  o2 <- torch_laplace_obj(m, p)
  g_t <- o2$with_tol(tol, as.numeric(o2$gr(p)))
  cat(sprintf("inner tol %.0e: max |gr torch - gr tmb| %.3g; max |gr tmb| %.3g; fn rel %.3g\n", tol, max(abs(g_t - g_tmb)),
    max(abs(g_tmb)), abs(o2$with_tol(tol, o2$fn(p)) - m$obj$fn(p)) / abs(m$obj$fn(p))))
}
cat("k", o$jaba_torch_laplace$k, "units", o$jaba_torch_laplace$n_unit, "max dim", o$jaba_torch_laplace$max_dim, "\n")
cat("test:", reg$test[reg$id == "g098"], "\n")
