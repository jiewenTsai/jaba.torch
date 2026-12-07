# 搬進 R/ 之後的固定中心檢查（TD12）：套件內的 torch 引擎在 RTMB 匯出的固定中心下算 fn、gr，和 RTMB 參考值比，
# 也和原型的 t1final 數字比（要逐位或 1e-15 內相同）。
# 用法：JABA_SRC=<jaba.torch 根目錄> bash run.sh pkg_check.R <ref_dir> <direct|dispatch> <chunks> <tag>
#   direct：直接呼叫 torch_louis_obj()（commit 1，還沒接線）；dispatch：model$laplace_engine = "torch"，走 adaptive_obj()
args <- commandArgs(trailingOnly = TRUE)
ref_dir <- args[1]
how <- args[2]
n_chunk <- as.integer(args[3])
tag <- args[4]
dat_csv <- read.csv(file.path(ref_dir, "data.csv"))
Sys.setenv(NP = max(dat_csv$person), NI = max(dat_csv$item))
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
stopifnot(all(dat_csv$y == dat$y), all(dat_csv$person == dat$person), all(dat_csv$item == dat$item))
cat("namespace:", environmentName(environment(jaba)), "\n")
torch::torch_set_num_threads(1L)
cen <- read.csv(file.path(ref_dir, "centre.csv"))
ref <- read.csv(file.path(ref_dir, "r_ref.csv"))
model <- jaba(tppcm_random, dat)
p_hat <- ref$p[ref$point == "p0"]
names(p_hat) <- names(model$obj$par)
model$sr_units <- sr_unit_info(model)
o <- if (how == "direct") {
  lap <- model$obj
  lap$fn(p_hat)
  lp <- eng_last_par(lap)
  rnd <- eng_random_index(lap)
  hess <- eng_inner_hessian(lap, lp)
  start <- eng_par_list(lap, p_hat)
  pos <- unlist(lapply(model$layers$sr, \(v) which(names(lp)[rnd] == v)))
  torch_louis_obj(model, p_hat, 10, lap, lp, hess, start, pos, lp[rnd][pos], n_chunk = n_chunk)
} else {
  model$laplace_engine <- "torch"
  model$torch_control <- list(chunks = n_chunk)
  adaptive_obj(model, p_hat, 10)
}
cat("backend:", o$jaba_louis$backend, " chunks:", o$jaba_louis$n_chunk, "\n")
o$set_centre(cen$mode, Matrix::Diagonal(x = cen$h))
out <- list()
for (lab in c("p0", "p1")) {
  p <- if (lab == "p0") p_hat else p_hat + 0.05
  f <- o$fn(p)
  g <- as.vector(o$gr(p))
  rr <- ref[ref$point == lab, ]
  out[[lab]] <- list(fn = f, g = g)
  cat(sprintf("%s fn %.17g fn_rel %.3g gr_abs_max %.4g\n", lab, f, abs(f - rr$fn[1]) / abs(rr$fn[1]),
    max(abs(g - rr$gr))))
}
st <- o$torch_stats
cat(sprintf("n_newton %d n_hess %d n_stall_stop %d\n", st$n_newton, st$n_hess, st$n_stall_stop))
saveRDS(out, sprintf("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/pkg_check_%s.rds", tag))
