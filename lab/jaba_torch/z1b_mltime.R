# 任務 Z1 審查第 3 項：為什麼 1 批的 ML（387–395 s）比 8 批（183 s）慢，fn+gr 卻快 3 倍。
# 同 d1_r6.R 的合成 SEM（N 用引數，預設 10000；R6 舊量測：8 批 ML 71.7 s、1 批 149 s），各批數做一次 jaba_ml，
# 記 torch_stats（fn、gr 次數與秒數、內層次數、Newton 步數、Hessian 次數）並用 Rprof 看 ML 時間花在哪。
# 任務 Z1b（eng_Z1b §2）：從研究組 lab/research/review/taskZ1/z1_mltime.R 複製。改動：套件位置用 JABA_SRC，
# chunks 可寫 auto（不給 control$torch），另印批數。用法：JABA_SRC=<src> Rscript z1b_mltime.R <N> <chunks|auto>
args <- commandArgs(trailingOnly = TRUE)
n <- as.integer(args[1])
nch_arg <- args[2]
nch <- if (nch_arg == "auto") NA_integer_ else as.integer(nch_arg)
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC"), quiet = TRUE))
set.seed(20261207)
lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
nu <- c(0, 0.2, -0.1, 0.1, 0, 0.3)
sig <- c(0.6, 0.7, 0.5, 0.6, 0.8, 0.5)
f1 <- c(1, 1, 1, 0, 0, 0)
eta1 <- rnorm(n)
eta2 <- 0.4 * eta1 + rnorm(n)
ind <- rep(1:6, each = n)
person <- rep(seq_len(n), 6)
y <- nu[ind] + lam[ind] * (f1[ind] * eta1[person] + (1 - f1[ind]) * eta2[person]) + rnorm(6 * n, 0, sig[ind])
dat <- list(y = y, person = person, ind = ind, f1 = f1, f2 = 1 - f1, n = n, n_ind = 6)
m <- jaba_model({
  nu ~ normal(0, 10, dim = n_ind)
  lambda ~ normal(0, 10, dim = n_ind)
  sigma ~ half_normal(10, dim = n_ind)
  beta ~ normal(0, 10)
  eta1 ~ normal(0, 1, dim = n) |> laplace()
  eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
  y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
})
b <- suppressMessages(jaba(m, data = dat))
torch::torch_set_num_threads(1L)
pf <- tempfile()
Rprof(pf, interval = 0.02)
t0 <- proc.time()[[3]]
fit <- jaba_ml(b, control = c(list(laplace_engine = "torch"), if (!is.na(nch)) list(torch = list(chunks = nch))))
sec_ml <- proc.time()[[3]] - t0
Rprof(NULL)
st <- fit$model$obj$torch_stats
cat(sprintf(paste0("src %s used_chunks %d | "), basename(Sys.getenv("JABA_SRC")), fit$model$obj$jaba_torch_laplace$n_chunk))
cat(sprintf(paste0("N %d chunks %s | ML %.1f s | n_fn %d sec_fn %.1f | n_gr %d sec_gr %.1f | n_inner %d n_newton %d ",
  "n_hess %d n_stall %d | evals %s | nll %.10f nu %.2e\n"), n, nch_arg, sec_ml, st$n_fn, st$sec_fn, st$n_gr, st$sec_gr,
  st$n_inner, st$n_newton, st$n_hess, st$n_stall_stop, paste(fit$opt$evaluations, collapse = "/"), fit$nll,
  fit$opt$polish$nu))
it <- st$itrace
if (length(it) > 0) {
  itm <- do.call(rbind, lapply(it, \(x) unlist(x)[intersect(names(unlist(x)), c("steps", "n_floor", "gmax", "sec"))]))
  cat("itrace columns:", paste(colnames(itm), collapse = " "), " rows", nrow(itm), "\n")
  if ("steps" %in% colnames(itm)) print(table(itm[, "steps"]))
}
sp <- summaryRprof(pf)$by.total
keep <- c("\"jaba_ml\"", "\"inner\"", "\"inner_chunk\"", "\"chunk_fgh\"", "\"chunk_f\"", "\"newton_dir_batch\"",
  "\"fit$model$obj$fn\"", "\"obj$fn\"", "\"obj$gr\"", "\"fn\"", "\"gr\"", "\"newton_polish\"", "\"nlminb\"",
  "\"autograd_grad\"", "\"gc\"", "\"scaled_hessian\"", "\"newton_check\"", "\"ml_polish\"")
print(sp[rownames(sp) %in% keep, c("total.time", "total.pct")])
print(head(summaryRprof(pf)$by.self[, c("self.time", "self.pct")], 12))
