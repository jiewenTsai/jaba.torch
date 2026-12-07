# anvl probe, version 4: log_a and b as separate arguments (no subset, so no scatter),
# no matmul, no max. Hessian by forward over reverse, third order by reverse over that.
.libPaths(c(Sys.getenv("JT_RLIB", "/home/jw/R/x86_64-pc-linux-gnu-library/4.5"), .libPaths()))
Sys.setenv(R_USER_CACHE_DIR = "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/anvl/cache")
library(anvl)

u_val <- 0.3
y_val <- 2L
th_val <- c(0.1, -0.2, 0.3, -0.5, 0.2, 0.8)

row_ll_r <- function(th) {
  a <- exp(th[1:3])
  eta <- a * (u_val - th[4:6])
  logits <- c(0, cumsum(eta))
  logits[y_val + 1L] - log(sum(exp(logits)))
}

one_hot <- as.numeric(seq_len(4) == y_val + 1L)

row_ll_nv <- function(la, b) {
  a <- exp(la)
  eta <- a * (u_val - b)
  logits <- nv_concatenate(nv_fill(0, 1L), nv_cumsum(eta))
  lse <- log(nv_sum(exp(logits)))
  nv_sum(nv_array(one_hot) * logits) - lse
}

# gradient as one 6-vector
grad_both <- function(la, b) {
  g <- gradient(row_ll_nv)(la, b)
  nv_concatenate(g[[1]], g[[2]])
}
# Hessian-vector product with the tangent split into (va, vb)
hvp <- function(la, b, va, vb) pushforward(grad_both, la, b)(va, vb)
# full Hessian: one product per column of the 6 x 6 identity, vectorized over the columns
hess_nv <- function(la, b, eye_a, eye_b) {
  vectorize(hvp, in_axes = list(va = 2L, vb = 2L), out_axes = 2L)(la, b, eye_a, eye_b)
}

res <- list()
with_default_dtypes(c(float = "f64"), {
  la <- nv_array(th_val[1:3])
  b <- nv_array(th_val[4:6])
  eye6 <- diag(6)
  eye_a <- nv_array(eye6[1:3, ])
  eye_b <- nv_array(eye6[4:6, ])
  res$dtype <- as.character(dtype(la))
  res$value <- as_array(jit(row_ll_nv)(la, b))
  res$grad <- as_array(jit(grad_both)(la, b))
  res$hess <- tryCatch(as_array(jit(hess_nv)(la, b, eye_a, eye_b)), error = function(e) conditionMessage(e))

  logdet_h <- function(la, b, eye_a, eye_b) {
    hh <- hess_nv(la, b, eye_a, eye_b)
    2 * nv_sum(log(nv_extract_diag(nv_chol(nv_eye(6L) - hh, lower = TRUE))))
  }
  res$logdet <- tryCatch(as_array(jit(logdet_h)(la, b, eye_a, eye_b)), error = function(e) conditionMessage(e))
  g3 <- function(la, b, eye_a, eye_b) {
    g <- gradient(logdet_h, wrt = c("la", "b"))(la, b, eye_a, eye_b)
    nv_concatenate(g[[1]], g[[2]])
  }
  res$grad_logdet <- tryCatch(as_array(jit(g3)(la, b, eye_a, eye_b)), error = function(e) conditionMessage(e))
})

hess_r <- numDeriv::hessian(row_ll_r, th_val)
logdet_r <- function(th) {
  determinant(diag(6) - numDeriv::hessian(row_ll_r, th), logarithm = TRUE)$modulus[1]
}
cat("dtype:", res$dtype, "\n")
cat("value diff:", abs(res$value - row_ll_r(th_val)), "\n")
cat("grad max diff:", max(abs(res$grad - numDeriv::grad(row_ll_r, th_val))), "\n")
if (is.numeric(res$hess)) cat("hess max diff:", max(abs(res$hess - hess_r)), "\n") else cat("hess error:", res$hess, "\n")
if (is.numeric(res$logdet)) cat("logdet diff:", abs(res$logdet - logdet_r(th_val)), "\n") else cat("logdet error:", res$logdet, "\n")
if (is.numeric(res$grad_logdet)) {
  g3_ref <- numDeriv::grad(logdet_r, th_val, method.args = list(eps = 1e-3, d = 1e-3))
  cat("third-order grad max diff:", max(abs(res$grad_logdet - g3_ref)), "\n")
  print(rbind(anvl = res$grad_logdet, numDeriv = g3_ref))
} else {
  cat("third-order error:", res$grad_logdet, "\n")
}
