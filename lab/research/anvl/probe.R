# anvl capability probe: f64, Hessian (forward over reverse), third order (gradient of log det H)
# Test function: one PCM row log-likelihood in 6 parameters (log_a 1..3, b 1..3), the block
# louis differentiates per person x node x item.
.libPaths(c(Sys.getenv("JT_RLIB", "/home/jw/R/x86_64-pc-linux-gnu-library/4.5"), .libPaths()))
Sys.setenv(R_USER_CACHE_DIR = "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/anvl/cache")
library(anvl)

if (!pjrt::plugins_downloaded()) {
  pjrt::install_pjrt(cuda = FALSE)
}

u_val <- 0.3
y_val <- 2L
th_val <- c(0.1, -0.2, 0.3, -0.5, 0.2, 0.8)

# plain R version, the reference for numDeriv
row_ll_r <- function(th) {
  a <- exp(th[1:3])
  eta <- a * (u_val - th[4:6])
  logits <- c(0, cumsum(eta))
  logits[y_val + 1L] - log(sum(exp(logits)))
}

# anvl version: cumsum by a lower-triangular matrix, the observed category by a one-hot dot product
low_tri <- rbind(0, lower.tri(diag(3), diag = TRUE) * 1)
one_hot <- as.numeric(seq_len(4) == y_val + 1L)

row_ll_nv <- function(th) {
  la <- nv_subset(th, 1:3)
  b <- nv_subset(th, 4:6)
  a <- exp(la)
  eta <- a * (u_val - b)
  logits <- nv_matmul(nv_array(low_tri), nv_reshape(eta, c(3L, 1L)))
  logits <- nv_reshape(logits, 4L)
  m <- nv_max(logits)
  lse <- m + log(nv_sum(exp(logits - m)))
  nv_sum(nv_array(one_hot) * logits) - lse
}

res <- list()
with_default_dtypes(c(float = "f64"), {
  th <- nv_array(th_val)
  res$dtype <- as.character(dtype(th))

  # 1. value and gradient
  f_val <- jit(row_ll_nv)
  res$value <- as_array(f_val(th))
  g_fun <- jit(function(th) gradient(row_ll_nv)(th)[[1]])
  res$grad <- as_array(g_fun(th))

  # 2. Hessian: forward over reverse, one column per unit vector, vectorized over the columns
  grad_th <- function(th) gradient(row_ll_nv)(th)[[1]]
  hvp <- function(th, v) pushforward(grad_th, th)(v)
  hess_fun <- jit(function(th, eye) vectorize(hvp, in_axes = list(v = 1L), out_axes = 1L)(th, eye))
  res$hess <- tryCatch(as_array(hess_fun(th, nv_eye(6L))), error = function(e) conditionMessage(e))

  # 3. third order: gradient of log det(-H(th) + I) with respect to th
  logdet_h <- function(th) {
    hh <- vectorize(hvp, in_axes = list(v = 1L), out_axes = 1L)(th, nv_eye(6L))
    nv_determinant(nv_eye(6L) - hh, logarithm = TRUE)$modulus
  }
  res$logdet <- tryCatch(as_array(jit(logdet_h)(th)), error = function(e) conditionMessage(e))
  g3_fun <- jit(function(th) gradient(logdet_h)(th)[[1]])
  res$grad_logdet <- tryCatch(as_array(g3_fun(th)), error = function(e) conditionMessage(e))
})

# references
hess_r <- numDeriv::hessian(row_ll_r, th_val)
logdet_r <- function(th) {
  determinant(diag(6) - numDeriv::hessian(row_ll_r, th), logarithm = TRUE)$modulus[1]
}
cat("dtype:", res$dtype, "\n")
cat("value diff:", abs(res$value - row_ll_r(th_val)), "\n")
cat("grad max diff:", max(abs(res$grad - numDeriv::grad(row_ll_r, th_val))), "\n")
if (is.numeric(res$hess)) {
  cat("hess max diff:", max(abs(res$hess - hess_r)), "\n")
} else {
  cat("hess error:", res$hess, "\n")
}
if (is.numeric(res$logdet)) {
  cat("logdet diff:", abs(res$logdet - logdet_r(th_val)), "\n")
} else {
  cat("logdet error:", res$logdet, "\n")
}
if (is.numeric(res$grad_logdet)) {
  g3_ref <- numDeriv::grad(logdet_r, th_val, method.args = list(eps = 1e-3, d = 1e-3))
  cat("third-order grad max diff:", max(abs(res$grad_logdet - g3_ref)), "\n")
  print(rbind(anvl = res$grad_logdet, numDeriv = g3_ref))
} else {
  cat("third-order error:", res$grad_logdet, "\n")
}
