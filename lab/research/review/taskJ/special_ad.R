# 任務 J2：R torch 0.17 的特殊函數能不能做一階、二階 autograd
# 每個函數 f(p)（p 是一個純量參數，其他固定）：
#   d1 = autograd 一階 對 中央差分（值）；d2 = autograd 二階（create_graph）對 中央差分（一階）
library(torch)
sp <- function(nm) getFromNamespace(paste0("torch_special_", nm), "torch")
t64 <- function(v) torch_tensor(v, dtype = torch_float64(), requires_grad = TRUE)
check <- function(label, f, p0, h = 1e-5) {
  res <- tryCatch({
    p <- t64(p0)
    y <- f(p)
    g <- autograd_grad(y, p, create_graph = TRUE)[[1]]
    g2 <- autograd_grad(g, p)[[1]]
    val <- function(v) as.numeric(f(torch_tensor(v, dtype = torch_float64())))
    gr <- function(v) {
      q <- t64(v)
      as.numeric(autograd_grad(f(q), q)[[1]])
    }
    fd1 <- (val(p0 + h) - val(p0 - h)) / (2 * h)
    fd2 <- (gr(p0 + h) - gr(p0 - h)) / (2 * h)
    sprintf("ok   d1 rel %.1e  d2 rel %.1e", abs(as.numeric(g) - fd1) / max(1, abs(fd1)),
      abs(as.numeric(g2) - fd2) / max(1, abs(fd2)))
  }, error = function(e) paste("FAIL", substr(gsub("\n", " ", conditionMessage(e)), 1, 90)))
  cat(sprintf("%-38s %s\n", label, res))
}
x <- 3
check("lgamma(shape)", \(p) torch_lgamma(p), 2.3)
check("digamma(shape)", \(p) torch_digamma(p), 2.3)
check("polygamma(1, shape)", \(p) torch_polygamma(1, p), 2.3)
check("mvlgamma(df, p = 3)", \(p) torch_mvlgamma(p, 3), 5.2)
check("special_log_ndtr(eta) at -1", \(p) sp("log_ndtr")(p), -1)
check("special_log_ndtr(eta) at -30", \(p) sp("log_ndtr")(p), -30)
check("special_ndtr(eta)", \(p) sp("ndtr")(p), 0.4)
check("special_ndtri(p)", \(p) sp("ndtri")(p), 0.3)
check("logaddexp(0, eta)", \(p) torch_logaddexp(torch_zeros_like(p), p), 1.2)
check("logsumexp(c(eta, 2eta, 0))", \(p) torch_logsumexp(torch_stack(list(p, 2 * p, p * 0)), 1), 0.7)
check("log1mexp: log(-expm1(-exp(eta)))", \(p) torch_log(-torch_expm1(-torch_exp(p))), -0.5)
check("nnf_logsigmoid(eta)", \(p) nnf_logsigmoid(p), 0.8)
check("asinh/sinh (shash core)", \(p) torch_sinh(0.7 * torch_asinh(p) - 0.2), 0.9)
check("erfc(x)", \(p) torch_erfc(p), 0.6)
check("special_xlogy(x, p)", \(p) sp("xlogy")(torch_tensor(x, dtype = torch_float64()), p), 0.4)
check("special_i0e(kappa)", \(p) sp("i0e")(p), 1.5)
check("igamma: wrt x", \(p) torch_tensor(2.5, dtype = torch_float64())$igamma(p), 1.7)
check("igamma: wrt shape a", \(p) p$igamma(torch_tensor(1.7, dtype = torch_float64())), 2.5)
check("special_gammainc: wrt shape a", \(p) sp("gammainc")(p, torch_tensor(1.7, dtype = torch_float64())), 2.5)
check("special_gammainc: wrt x", \(p) sp("gammainc")(torch_tensor(2.5, dtype = torch_float64()), p), 1.7)
check("special_zeta(s, q)", \(p) sp("zeta")(p, torch_tensor(1.5, dtype = torch_float64())), 2.5)
check("abs (dald) at 0.3, times p", \(p) p * torch_abs(p - 0.0), 0.3)
check("cholesky + logdet (2x2, entry)", \(p) {
  q <- p$squeeze()
  m <- torch_stack(list(torch_stack(list(q, q * 0 + 0.3)), torch_stack(list(q * 0 + 0.3, q * 0 + 1.1))))
  torch_log(torch_diag(linalg_cholesky(m)))$sum() * 2  # 2 * x$sum() 會變單精度（prep §1.3 的陷阱）
}, 1.4)
cat("exported? ", vapply(c("torch_special_log_ndtr", "torch_special_gammainc", "torch_igamma", "torch_xlogy"),
  \(n) n %in% getNamespaceExports("torch"), logical(1)), "\n")
