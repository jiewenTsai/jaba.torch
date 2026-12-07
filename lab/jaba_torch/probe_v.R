# TD05 第 1 條：伴隨梯度的 v 要不要含 ∂ψJ。真值 = 內層收斂到 |g| < 1e-12 時的 gr（兩種寫法在精確眾數相同）。
# 再把 ψ 擾動成 |g| ≈ 1e-8（ψ̃ = ψ* + H⁻¹e），比較原型寫法（含 ∂ψJ）與 jaba 寫法（不含）離真值多遠。
# 也比 RTMB 參考值（jaba 寫法、內層 1e-8）離真值多遠。400 × 10，固定中心同 t1_check.R
ref_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax"
dat_csv <- read.csv(file.path(ref_dir, "data.csv"))
Sys.setenv(NP = max(dat_csv$person), NI = max(dat_csv$item))
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
cen <- read.csv(file.path(ref_dir, "centre.csv"))
ref <- read.csv(file.path(ref_dir, "r_ref.csv"))
model <- jaba(tppcm_random, dat)
p_hat <- ref$p[ref$point == "p0"]
names(p_hat) <- names(model$obj$par)
o <- jt_adaptive_obj(model, p_hat, 10, 4)
o$set_centre(cen$mode, Matrix::Diagonal(x = cen$h))
e <- environment(o$fn)
set.seed(1)
res <- list()
for (lab in c("p0", "p1")) {
  p <- if (lab == "p0") p_hat else p_hat + 0.05
  options(jt.inner_tol = 1e-12)
  e$memo$key <- NULL
  f_true <- o$fn(p)
  st <- e$memo$st
  g_true <- as.vector(o$gr(p))
  options(jt.v_noJ = TRUE)
  g_true_j <- as.vector(o$gr(p))
  options(jt.v_noJ = FALSE, jt.inner_tol = 1e-8)
  ph <- e$phi_t(p)
  g_star <- max(abs(e$grad_psi(st$psi, ph)$g))
  rr <- ref[ref$point == lab, ]
  cat(sprintf("%s: |g| at ψ* %.2e; formulas at ψ* differ by %.2e; RTMB ref - truth: fn %.2e, gr %.2e\n", lab, g_star,
    max(abs(g_true - g_true_j)), rr$fn[1] - f_true, max(abs(rr$gr - g_true))))
  for (r in 1:5) {
    ee <- runif(e$k, -1, 1) * 1e-8
    psi_t <- st$psi + solve(st$h, ee)
    gj <- e$grad_psi(psi_t, ph)
    e$memo$key <- as.numeric(p)
    e$memo$st <- list(ok = TRUE, psi = psi_t, j = gj$j, h = e$hess_total(psi_t, ph), it = 0L)
    f_pert <- o$fn(p)
    g_proto <- as.vector(o$gr(p))
    options(jt.v_noJ = TRUE)
    g_jaba <- as.vector(o$gr(p))
    options(jt.v_noJ = FALSE)
    res[[length(res) + 1]] <- data.frame(point = lab, rep = r, g_max = max(abs(gj$g)), fn_err = f_pert - f_true,
      err_proto = max(abs(g_proto - g_true)), err_jaba = max(abs(g_jaba - g_true)))
  }
}
res <- do.call(rbind, res)
print(res, digits = 3)
saveRDS(res, "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/probe_v.rds")
