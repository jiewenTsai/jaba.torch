# float32 對 float64：louis_torch.R 的函數（前 158 行）在 ψ̂(p0) 的時間與數值
# 用法：Rscript torch_dtype.R <f32|f64>
args <- commandArgs(trailingOnly = TRUE)
src <- readLines("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/anvl/louis_torch.R")[1:158]
src <- sub("dt <- torch_float64()", sprintf("dt <- %s", if (args[1] == "f32") "torch_float32()" else "torch_float64()"),
  src, fixed = TRUE)
src <- sub("^tag <- .*", "tag <- 'dtype'", src)
src <- sub("^n_threads <- .*", "n_threads <- 1L", src)
eval(parse(text = src))
stopifnot(d$u_exp$dtype == dt)
p_hat <- ref$p[ref$point == "p0"]
psi0 <- c(psi_p0$log_a, psi_p0$b)
med <- function(f, k = 15) {
  f()
  tt_s <- numeric(k)
  for (i in seq_len(k)) {
    t0 <- proc.time()[[3]]
    f()
    tt_s[i] <- proc.time()[[3]] - t0
  }
  median(tt_s)
}
# 一次 Newton 的零件：J 與梯度、Louis Hessian（不留圖）
newton_parts <- function() {
  ph <- phi_t(p_hat)
  ps <- psi_t(psi0)
  j <- obj_j(ps$la, ps$b, ph)
  g <- autograd_grad(j, list(ps$la, ps$b))
  hh <- h_louis(ps$la, ps$b, ph, graph = FALSE)
  list(j = as.numeric(j), g = as.numeric(flat(g[[1]], g[[2]])), h = as.matrix(hh$detach()))
}
# fn + gr 在固定 ψ（不跑 Newton）：三階項的成本
fn_gr_fixed <- function() {
  ph <- phi_t(p_hat, grad = TRUE)
  ps <- psi_t(psi0)
  hh <- h_louis(ps$la, ps$b, ph, graph = TRUE)
  j <- obj_j(ps$la, ps$b, ph)
  l_val <- j + log_det_chol(hh) * tt(0.5)
  gl <- autograd_grad(l_val, list(ps$la, ps$b, ph$mu_a, ph$s_a, ph$mu_b, ph$s_b))
  c(as.numeric(l_val), as.numeric(gl[[3]]), as.numeric(gl[[4]]), as.numeric(gl[[5]]), as.numeric(gl[[6]]))
}
np <- newton_parts()
fg <- fn_gr_fixed()
out <- list(dtype = args[1], t_newton_parts = med(newton_parts), t_fn_gr_fixed = med(fn_gr_fixed),
  j = np$j, g_max = max(abs(np$g)), h = np$h, fg = fg)
saveRDS(out, sprintf("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/anvl/dtype_%s.rds", args[1]))
cat(sprintf("%s newton_parts %.4f s, fn_gr_fixed %.4f s, J %.10f, max|g| %.3e\n", args[1], out$t_newton_parts,
  out$t_fn_gr_fixed, out$j, out$g_max))
