# AOTI（Python 編、R 載入）對照 R torch eager：數值一致性、每次 fn+gr 時間、峰值記憶體
tl <- "/home/jw/R/x86_64-pc-linux-gnu-library/4.5/torch"
Sys.setenv(
  PKG_CXXFLAGS = paste0("-std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I", tl, "/include -I", tl, "/include/torch/csrc/api/include"),
  PKG_LIBS = paste0("-L", tl, "/lib -ltorch_cpu -ltorch -lc10 -Wl,-rpath,", tl, "/lib")
)
t0 <- Sys.time()
Rcpp::sourceCpp("/tmp/claude-1000/s/212431275679/scratchpad/aoti/aoti_shim.cpp", cacheDir = "/tmp/claude-1000/s/212431275679/scratchpad/aoti/cache")
cat("shim compile", format(Sys.time() - t0), "\n")

mode <- commandArgs(TRUE)[1]
n <- as.integer(commandArgs(TRUE)[2])
j <- 20L
q <- 21L
set.seed(1)
gh <- statmod::gauss.quad.prob(q, "normal")
y <- matrix(rbinom(n * j, 1, 0.5), n, j) * 1
par <- c(rep(1.2, j), rep(0, j))
vmhwm <- function() as.numeric(sub("kB", "", grep("VmHWM", readLines("/proc/self/status"), value = TRUE) |> sub(pattern = "VmHWM:\\s*", replacement = ""))) / 1024^2

if (mode == "aoti") {
  aoti_load("/tmp/claude-1000/s/212431275679/scratchpad/aoti/twopl.pt2")
  aoti_set_data(y, gh$nodes, log(gh$weights))
  f <- function(p) aoti_fngr(p)
} else {
  library(torch)
  torch_set_num_threads(1L)
  yt <- torch_tensor(y, dtype = torch_float64())
  nd <- torch_tensor(gh$nodes, dtype = torch_float64())
  lw <- torch_tensor(log(gh$weights), dtype = torch_float64())
  f <- function(p) {
    pt <- torch_tensor(p, dtype = torch_float64(), requires_grad = TRUE)
    a <- pt[1:j]
    b <- pt[(j + 1):(2 * j)]
    eta <- nd$unsqueeze(2) * a$unsqueeze(1) + b$unsqueeze(1)
    ll <- torch_matmul(yt, nnf_logsigmoid(eta)$t()) + torch_matmul(1 - yt, nnf_logsigmoid(-eta)$t())
    v <- -torch_logsumexp(ll + lw$unsqueeze(1), dim = 2)$sum()
    g <- autograd_grad(v, pt)[[1]]
    list(fn = as.numeric(v), gr = as.numeric(g))
  }
}
r <- f(par)
saveRDS(r, sprintf("/tmp/claude-1000/s/212431275679/scratchpad/aoti/res_%s_%d.rds", mode, n))
reps <- if (n <= 10000) 200 else 20
tm <- system.time(for (i in seq_len(reps)) f(par + i * 1e-6))[["elapsed"]] / reps * 1000
cat(sprintf("mode %s N %d fn %.10f  fn+gr %.3f ms  peak %.3f GB\n", mode, n, r$fn, tm, vmhwm()))
