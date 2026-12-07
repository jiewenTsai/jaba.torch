# 熱點迴圈：AOTI 對照 R torch eager（同樣固定 6 步）與 eager 加每步收斂檢查
mode <- commandArgs(TRUE)[1]
n <- as.integer(commandArgs(TRUE)[2])
j <- 20L
set.seed(1)
a <- matrix(runif(j * 2) + 0.5, j, 2)
b <- rnorm(j)
th_true <- matrix(rnorm(n * 2), n, 2)
y <- matrix(rbinom(n * j, 1, plogis(th_true %*% t(a) + rep(b, each = n))), n, j) * 1
vmhwm <- function() as.numeric(gsub("[^0-9]", "", grep("VmHWM", readLines("/proc/self/status"), value = TRUE))) / 1024^2

if (mode == "aoti") {
  tl <- "/home/jw/R/x86_64-pc-linux-gnu-library/4.5/torch"
  Sys.setenv(
    PKG_CXXFLAGS = paste0("-std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I", tl, "/include -I", tl, "/include/torch/csrc/api/include"),
    PKG_LIBS = paste0("-L", tl, "/lib -ltorch_cpu -ltorch -lc10 -Wl,-rpath,", tl, "/lib")
  )
  Rcpp::sourceCpp("/tmp/claude-1000/s/212431275679/scratchpad/aoti/newton_shim.cpp", cacheDir = "/tmp/claude-1000/s/212431275679/scratchpad/aoti/cache")
  nt_load("/tmp/claude-1000/s/212431275679/scratchpad/aoti/newton.pt2", y)
  f <- function(aa, bb) nt_run(aa, bb)
} else {
  library(torch)
  torch_set_num_threads(1L)
  yt <- torch_tensor(y, dtype = torch_float64())
  eye <- torch_eye(2, dtype = torch_float64())
  f <- function(aa, bb) {
    at <- torch_tensor(aa, dtype = torch_float64())$clone()
    bt <- torch_tensor(bb, dtype = torch_float64())
    th <- torch_zeros(n, 2, dtype = torch_float64())
    for (k in 1:6) {
      eta <- torch_matmul(th, at$t()) + bt
      p <- torch_sigmoid(eta)
      g <- torch_matmul(yt - p, at) - th
      h <- torch_einsum("nj,jd,je->nde", list(p * (1 - p), at, at)) + eye
      step <- linalg_solve(h, g)
      th <- th + step
      if (mode == "eager_check" && as.numeric(step$abs()$max()) < 1e-10) break
    }
    eta <- torch_matmul(th, at$t()) + bt
    p <- torch_sigmoid(eta)
    h <- torch_einsum("nj,jd,je->nde", list(p * (1 - p), at, at)) + eye
    ll <- (yt * nnf_logsigmoid(eta) + (1 - yt) * nnf_logsigmoid(-eta))$sum(2)
    lap <- -(ll - 0.5 * (th^2)$sum(2) - 0.5 * torch_logdet(h))$sum()
    list(lap = as.numeric(lap), th1 = as.numeric(th[, 1]$sum()))
  }
}
r <- f(a, b)
reps <- if (n <= 10000) 100 else 20
tm <- system.time(for (i in seq_len(reps)) f(a + i * 1e-6, b))[["elapsed"]] / reps * 1000
cat(sprintf("mode %-11s N %6d lap %.10f th1 %.8f  time %.3f ms  peak %.3f GB\n", mode, n, r$lap, r$th1, tm, vmhwm()))
