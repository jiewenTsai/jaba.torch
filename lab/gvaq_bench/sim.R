# sim.R：純 torch GVAQ 模擬。一個行程跑一個情境的一段重複，每次存一個 rds，已存在就跳過（可續跑）
# 用法：Rscript sim.R <cell> <rep_from> <rep_to>
suppressMessages(library(torch))
torch_set_num_threads(1L)
source("../gvaq_torch/proto_fast.R")
source("mgrm_dsl.R")

args <- commandArgs(trailingOnly = TRUE)
cell <- as.integer(args[1])
reps <- seq(as.integer(args[2]), as.integer(args[3]))
out_dir <- file.path("results", sprintf("cell%d", cell))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cond <- design_v3()[cell, ]
tr <- make_truth(cond$K, cond$rho, cond$cell)
for (rep in reps) {
  f_out <- file.path(out_dir, sprintf("rep%03d.rds", rep))
  if (file.exists(f_out)) next
  dat <- gen_data(tr, cond$N, seed = 20261209 + 1000 * cell + rep)
  fit <- tryCatch(fit_torch_va_lbfgs(dat, "gvaq", start_x(dat)), error = function(e) list(error = conditionMessage(e)))
  res <- list(cell = cell, rep = rep, a = fit$a, se_a = fit$se_a, maxgrad = fit$maxgrad, iter = fit$iter,
              min_eig = fit$min_eig, max_eig = fit$max_eig, objective = fit$objective, seconds = fit$seconds,
              error = fit$error)
  saveRDS(res, f_out)
  rm(fit, dat)
  gc()
}
