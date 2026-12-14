# TE83：用 lumos 重寫 IS-Laplace 的內層，並試「凍結提議」只用一階 AD
# 用法：Rscript te83.R <D> <K>
a <- commandArgs(TRUE); D_ <- a[1]; K_ <- as.integer(a[2])
commandArgs <- function(...) c(D_, "is", K_, "1", "1")
# defs.R = mirt_aghq_vs_is.R 第 1 行到 grad_at（sed -n '1,/^grad_at/p'）
source("defs.R")
suppressMessages(library(lumos))
L <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261214/repos/jaba.torch/lab/jaba_torch/iwae_20261214"
ref <- readRDS(file.path(L, sprintf("ref_mirt_D%d_d1.rds", D)))

# (1) lumos 版 gh_of：一次 vmap 出 [N,D,D]
gh_of_lumos <- function(phi, z, graph = TRUE) {
  z2 <- z$detach()$squeeze(2)$requires_grad_(TRUE)
  fsum <- function(x) log_joint(phi, x$unsqueeze(2))$sum()
  g <- .lumos_g(fsum, z2)
  H <- lumos_unit_hessian(fsum, create_graph = graph)(z2)
  list(g = g, H = H)
}
.lumos_g <- function(fsum, z2) autograd_grad(fsum(z2), z2, create_graph = TRUE)[[1]]
gh_of_loop <- gh_of

set.seed(1); x <- matrix(rnorm(K_ * D), K_, D)
f_is <- make_quad(x, rep(-log(K_), K_))
timeit <- function(expr_f, reps = 3) { expr_f(); t0 <- proc.time()[3]; for (i in 1:reps) r <- expr_f(); list(r = r, sec = (proc.time()[3] - t0) / reps) }
val_grad <- function() { phi <- set_flat(new_phi(), ref$v); l <- f_is(phi); l$backward(); c(as.numeric(l), flat(lapply(phi, \(p) p$grad))) }

gh_of <- gh_of_loop;  A <- timeit(val_grad)
gh_of <- gh_of_lumos; B <- timeit(val_grad)
cat(sprintf("D=%d K=%d  value+grad: loop %.3f s  lumos %.3f s  max|diff| %.2e\n", D, K_, A$sec, B$sec, max(abs(A$r - B$r))))

# (2) 凍結提議：μ、C 不帶梯度（只要一階 AD），每輪外層重新放點，固定點迭代
make_frozen <- function(x, lw) {
  xt <- torch_tensor(x, dtype = dt)$unsqueeze(1)
  lphi <- torch_tensor(-0.5 * rowSums(x^2) - 0.5 * D * log(2 * pi), dtype = dt)$unsqueeze(1)
  lwt <- torch_tensor(lw, dtype = dt)$unsqueeze(1)
  function(phi_now) {
    q <- mode_curv(lapply(phi_now, \(p) p$detach()))
    p <- place(lapply(q, \(t) t$detach()), xt); zf <- p$z$detach(); ldj <- p$ldj$detach()
    function(phi) torch_sum(torch_logsumexp(log_joint(phi, zf) - lphi + ldj + lwt, 2))
  }
}
gh_of <- gh_of_loop
fr <- make_frozen(x, rep(-log(K_), K_))
# 梯度比較：在參照點，凍結 vs 可微提議
phi <- set_flat(new_phi(), ref$v); l <- fr(phi)(phi); l$backward(); g_fr <- flat(lapply(phi, \(p) p$grad))
gscale <- 1 / ref$se
cat(sprintf("  at ref: value diff %.2e  max|grad diff|*SE %.3f\n", as.numeric(l) - B$r[1], max(abs((g_fr - B$r[-1]) * ref$se))))
# 擬合：可微提議（原版）對 凍結提議固定點
phi <- new_phi(); r_d <- fit(phi, f_is); v_d <- flat(phi)
phi <- new_phi(); t0 <- proc.time()[3]; ev <- 0L
for (it in 1:30) { f <- fr(phi); old <- flat(phi); r <- fit(phi, f); ev <- ev + r$evals; if (max(abs(flat(phi) - old) / ref$se) < 1e-3) break }
v_f <- flat(phi); sec_f <- proc.time()[3] - t0
cat(sprintf("  fit differentiable: %.1f s %d evals max_z %.3f | frozen fixed-point: %.1f s %d evals %d rounds max_z %.3f | d-vs-f %.3f SE\n",
  r_d$sec, r_d$evals, max(abs(v_d - ref$v) / ref$se), sec_f, ev, it, max(abs(v_f - ref$v) / ref$se), max(abs(v_f - v_d) / ref$se)))
