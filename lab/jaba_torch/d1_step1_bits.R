# D1 步驟 1：torch_prepare()、torch_evaluator() 一般化前後，求積模式的 fn、gr 要逐位相同。
# TPPCM 400 × 10 固定中心（tests/testthat/fixtures/tppcm400.rds），p0 與 p0 + 0.05，chunks 4 與 1。
# 用法：bash run.sh d1_step1_bits.R <out.rds>
out <- commandArgs(trailingOnly = TRUE)[1]
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
suppressMessages(pkgload::load_all(root, quiet = TRUE))
source(file.path(root, "tests/testthat/helper-torch.R"))
torch::torch_set_num_threads(1L)
fx <- readRDS(file.path(root, "tests/testthat/fixtures/tppcm400.rds"))
m <- jaba(tppcm_model(), tppcm_data(400, 10))
p0 <- stats::setNames(fx$ref$p[fx$ref$point == "p0"], names(m$obj$par))
res <- list()
for (ch in c(4, 1)) {
  o <- dispatch_obj(m, "torch", p0, torch = list(chunks = ch))
  o$set_centre(fx$centre$mode, Matrix::Diagonal(x = fx$centre$h))
  for (lab in c("p0", "p1")) {
    p <- if (lab == "p0") p0 else p0 + 0.05
    res[[sprintf("c%d_%s", ch, lab)]] <- list(fn = o$fn(p), gr = as.vector(o$gr(p)))
  }
}
saveRDS(res, out)
for (nm in names(res)) cat(sprintf("%s fn %s gr1 %s\n", nm, sprintf("%.17g", res[[nm]]$fn), sprintf("%.17g", res[[nm]]$gr[1])))
if (length(commandArgs(trailingOnly = TRUE)) >= 2) {
  ref <- readRDS(commandArgs(trailingOnly = TRUE)[2])
  same <- vapply(names(ref), \(nm) identical(ref[[nm]], res[[nm]]), logical(1))
  cat("bit-identical to", commandArgs(trailingOnly = TRUE)[2], ":", paste(names(same), same, collapse = ", "), "\n")
}
