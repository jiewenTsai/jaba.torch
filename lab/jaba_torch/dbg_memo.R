# TE06 §3.2：浮點極限停止的 ψ 寫進 memo$psi，下一次求解變慢。2000 × 20，照 ml_big_torch_diag 的前 24 個外層點
# 依序呼叫 fn（同一個物件、建物件時的中心，不是 ML 裡的中心），記每次求解的步數與 Hessian 數。
# 用法：Rscript dbg_memo.R <memo_floor: 0|1> <ridge: diag|max|max_abs> <tag>
args <- commandArgs(trailingOnly = TRUE)
memo_floor <- args[1] == "1"
ridge <- args[2]
tag <- args[3]
Sys.setenv(NP = "2000", NI = "20")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
it <- readRDS("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/itrace_big_diag.rds")
model <- jaba(tppcm_random, dat)
p0 <- model$obj$par
o <- jt_adaptive_obj(model, p0, 10, 8)
options(jt.memo_floor = memo_floor, jt.ridge = ridge)
st <- o$jt_stats
rows <- lapply(seq_len(24), \(i) {
  p <- stats::setNames(it[i, -(1:3)], names(p0))
  n0 <- c(st$n_newton, st$n_hess, st$n_stall_stop)
  t0 <- proc.time()[[3]]
  f <- o$fn(p)
  d <- c(st$n_newton, st$n_hess, st$n_stall_stop) - n0
  data.frame(i = i, steps_ml = it[i, "steps"], steps = d[1], hess = d[2], floor = d[3], fn = f,
    sec = proc.time()[[3]] - t0, sigma_b = p[["sigma_b"]], sigma_a = p[["sigma_a"]])
})
res <- do.call(rbind, rows)
print(res, digits = 6)
cat(sprintf("%s: total steps %d, Hessians %d, floor stops %d, sec %.1f\n", tag, sum(res$steps), sum(res$hess),
  sum(res$floor), sum(res$sec)))
saveRDS(res, sprintf("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/dbg_memo_%s.rds", tag))
