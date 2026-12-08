# smoke_gvem.R：同一份論文資料，jaba_gvem()（公開介面）對純 torch GVAQ（proto.R），都不載入 RTMB
# 用法：Rscript smoke_gvem.R <cell>
suppressMessages({
  pkgload::load_all("../../../jaba.ir", quiet = TRUE)
  pkgload::load_all("../../../torchkit", quiet = TRUE)
  pkgload::load_all("../..", quiet = TRUE)
})
torch::torch_set_num_threads(1L)
source("mgrm_dsl.R")
source("../gvaq_torch/proto.R")

args <- commandArgs(trailingOnly = TRUE)
cell <- if (length(args) >= 1) as.integer(args[1]) else 4L
cond <- design_v3()[cell, ]
tr <- make_truth(cond$K, cond$rho, cond$cell)
dat <- gen_data(tr, cond$N, seed = 20261209 + 1000 * cell + 1)   # 同 sim.R 的 rep 1

t0 <- Sys.time()
fit_g <- jaba_gvem(mgrm_model(), dsl_data(dat), inits = mgrm_inits(dat))
sec_g <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
fit_q <- fit_torch_va(dat, "gvaq", start_x(dat))

is_a <- fit_g$summary$par == "a"
a_g <- exp(fit_g$summary$mean[is_a])
se_g <- a_g * fit_g$summary$sd[is_a]
r_g <- fit_g$report$Rho %||% fit_g$report$Rho_cpc
cat(sprintf("cell %d (K %d, N %d, %s)\n", cell, cond$K, cond$N, cond$rho))
cat(sprintf("jaba_gvem : conv %d, rule %s, %d iters, ELBO %.4f, %.1f s\n", fit_g$convergence, fit_g$variational$rule,
            length(fit_g$elbo_trace), fit_g$elbo, sec_g))
cat(sprintf("torch GVAQ: maxgrad %.1e, %d iters, ELBO %.4f, %.1f s\n", fit_q$maxgrad, fit_q$iter, fit_q$objective, fit_q$seconds))
cat(sprintf("n a = %d | max |a_gvem - a_gvaq| = %.4f | MAE vs truth: gvem %.4f, gvaq %.4f\n",
            sum(is_a), max(abs(a_g - fit_q$a)), mean(abs(a_g - tr$a)), mean(abs(fit_q$a - tr$a))))
cat(sprintf("SE ratio gvem / gvaq: median %.3f, range %.3f to %.3f\n",
            median(se_g / fit_q$se_a), min(se_g / fit_q$se_a), max(se_g / fit_q$se_a)))
print(names(fit_g$report))
