# bench_fast.R：比較純 torch GVAQ 原始全 Newton（proto.R）與加速版聯合 L-BFGS-B（proto_fast.R），單核
suppressMessages(library(torch))
torch_set_num_threads(1L)
source("../gvaq_torch/proto_fast.R")
source("mgrm_dsl.R")

design <- design_v3()

bench_cell <- function(cell) {
  cond <- design[cell, ]
  tr <- make_truth(cond$K, cond$rho, cond$cell)
  dat <- gen_data(tr, cond$N, seed = 20261209 + 1000 * cell + 1)
  x0 <- start_x(dat)

  f_base <- fit_torch_va(dat, "gvaq", x0)
  f_lbfgs <- fit_torch_va_lbfgs(dat, "gvaq", x0)

  d_elbo <- abs(f_lbfgs$objective - f_base$objective) / abs(f_base$objective)
  d_a <- max(abs(f_lbfgs$a - f_base$a))
  d_se <- max(abs(f_lbfgs$se_a - f_base$se_a) / f_base$se_a)
  sp <- f_base$seconds / f_lbfgs$seconds

  cat(sprintf("Cell %d (K=%d, N=%d, %s):\n", cell, cond$K, cond$N, cond$rho))
  cat(sprintf("  base_newt: %6.2fs (1.00x) | iter %2d             | maxgrad %.1e | ELBO %.4f\n",
              f_base$seconds, f_base$iter, f_base$maxgrad, f_base$objective))
  cat(sprintf("  lbfgs    : %6.2fs (%.2fx) | opt %5.2fs + polish %d | maxgrad %.1e | dELBO %.1e | da %.1e | dSE %.1e\n",
              f_lbfgs$seconds, sp, f_lbfgs$opt_sec, f_lbfgs$polish_iter,
              f_lbfgs$maxgrad, d_elbo, d_a, d_se))
}

for (cell in c(4L, 1L, 3L)) bench_cell(cell)
