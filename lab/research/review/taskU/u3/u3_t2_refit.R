# 任務 U3 第 3 點：T2 測試裡「從 fit$model 重估」的 par 差 1e-5，用 SE 單位重看。
# 同 test-torch-control.R 的設定（TPPCM 80 × 5，torch chunks = 2），對 tmb 與 louis：
# fa = 從 torch 的 fit$model 重估，fb = 從同引擎的 fit$model 重估，fr = 新建。各自的 Newton decrement，
# 以及兩點差距的 SE 單位 sqrt(δᵀ H δ)
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
suppressMessages(pkgload::load_all(root, quiet = TRUE, helpers = FALSE))
source(file.path(root, "tests/testthat/helper-torch.R"))
ns <- environment(jaba_ml)
torch::torch_set_num_threads(1L)
dat <- tppcm_data(80, 5)
ft <- suppressMessages(jaba_ml(jaba(tppcm_model(), dat), control = list(laplace_engine = "torch", torch = list(chunks = 2))))
nu_at <- function(fit, p) {
  obj <- fit$model$obj
  h <- get("outer_hessian", ns)(obj, p, seq_along(p))
  list(nu = get("newton_decrement", ns)(as.numeric(obj$gr(p)), h), h = h)
}
for (eng in c("tmb", "louis")) {
  fr <- suppressMessages(jaba_ml(jaba(tppcm_model(), dat), control = list(laplace_engine = eng)))
  fa <- suppressMessages(jaba_ml(ft$model, control = list(laplace_engine = eng)))
  fb <- suppressMessages(jaba_ml(fr$model, control = list(laplace_engine = eng)))
  ref <- nu_at(fr, fr$par)
  se_dist <- \(p, q) sqrt(as.numeric(t(p - q) %*% ref$h %*% (p - q)))
  cat(sprintf("%-5s nu(fr) %.2g  nu(fa) %.2g  nu(fb) %.2g | max|par diff| fa-fb %.2g fa-fr %.2g fb-fr %.2g | SE-dist fa-fb %.2g fa-fr %.2g fb-fr %.2g | nll fa-fb %.2g  conv %s %s %s\n",
    eng, ref$nu, nu_at(fa, fa$par)$nu, nu_at(fb, fb$par)$nu,
    max(abs(fa$par - fb$par)), max(abs(fa$par - fr$par)), max(abs(fb$par - fr$par)),
    se_dist(fa$par, fb$par), se_dist(fa$par, fr$par), se_dist(fb$par, fr$par), abs(fa$nll - fb$nll),
    fr$convergence, fa$convergence, fb$convergence))
}
