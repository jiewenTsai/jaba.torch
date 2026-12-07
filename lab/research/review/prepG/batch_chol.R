# 任務 G：R torch 的批次 Cholesky —— 有沒有、能不能反傳、多快（計時只在核 6，單執行緒）
suppressPackageStartupMessages(library(torch))
torch_set_num_threads(1)
cat("torch", as.character(packageVersion("torch")), "\n")
cat("has linalg_cholesky", exists("linalg_cholesky"), " linalg_cholesky_ex", exists("linalg_cholesky_ex"),
  " linalg_slogdet", exists("linalg_slogdet"), " torch_cholesky_solve", exists("torch_cholesky_solve"),
  " linalg_solve_triangular", exists("linalg_solve_triangular"), "\n")
set.seed(1)
torch_manual_seed(1)
mk <- function(b, d) {
  x <- torch_randn(b, d, d + 2, dtype = torch_float64())
  torch_matmul(x, x$transpose(2, 3)) + torch_eye(d, dtype = torch_float64())
}
# 1. 正確性：批次 logdet 與梯度，對照 base R 逐塊
b <- 50
d <- 3
a <- mk(b, d)$requires_grad_(TRUE)
l <- linalg_cholesky(a)
ld <- 2 * torch_log(torch_diagonal(l, dim1 = 2, dim2 = 3))$sum()
ld$backward()
a_r <- as_array(a$detach())
ld_r <- sum(vapply(seq_len(b), \(i) as.numeric(determinant(a_r[i, , ], logarithm = TRUE)$modulus), numeric(1)))
g_r <- aperm(simplify2array(lapply(seq_len(b), \(i) solve(a_r[i, , ]))), c(3, 1, 2))
g_t <- as_array(a$grad)
# torch 對對稱矩陣的 cholesky 梯度只用下三角（PyTorch 慣例），對稱化後再比
g_sym <- (g_t + aperm(g_t, c(1, 3, 2))) / 2
cat(sprintf("logdet 差 %.2e；梯度差（對稱化後）%.2e；原始梯度差 %.2e\n", abs(ld$item() - ld_r), max(abs(g_sym - g_r)),
  max(abs(g_t - g_r))))
# 2. 二階：對 logdet 的梯度再反傳一次（adjoint 的 ∂/∂φ 需要 create_graph）
a2 <- mk(20, 2)$requires_grad_(TRUE)
l2 <- linalg_cholesky(a2)
ld2 <- 2 * torch_log(torch_diagonal(l2, dim1 = 2, dim2 = 3))$sum()
g2 <- autograd_grad(ld2, a2, create_graph = TRUE)[[1]]
s2 <- (g2 * g2)$sum()
h2 <- autograd_grad(s2, a2)[[1]]
cat("二階反傳 OK，finite:", all(is.finite(as_array(h2))), "\n")
# 3. 不正定的塊：cholesky_ex 逐塊回 info，不會整批丟錯
a3 <- mk(5, 2)
a3[3, , ] <- torch_tensor(matrix(c(1, 2, 2, 1), 2), dtype = torch_float64())
r3 <- linalg_cholesky_ex(a3)
cat("cholesky_ex info:", as_array(r3$info), "\n")
err <- tryCatch({ linalg_cholesky(a3); "沒有丟錯" }, error = \(e) "linalg_cholesky 整批丟錯")
cat(err, "\n")
# 4. 速度：批次 vs 逐塊迴圈（torch）vs 稠密 k × k（torch）vs base R 逐塊
tm <- function(f, n = 5) {
  f()
  t0 <- proc.time()[["elapsed"]]
  for (i in seq_len(n)) f()
  (proc.time()[["elapsed"]] - t0) / n
}
res <- list()
for (b in c(2000, 20000)) for (d in c(1, 2, 3, 6)) {
  a <- mk(b, d)
  rhs <- torch_randn(b, d, 1, dtype = torch_float64())
  t_batch <- tm(\() {
    l <- linalg_cholesky(a)
    x <- torch_cholesky_solve(rhs, l)
    ld <- 2 * torch_log(torch_diagonal(l, dim1 = 2, dim2 = 3))$sum()
    ld$item()
  })
  # 帶反傳（logdet 對 A 的梯度）
  t_grad <- tm(\() {
    aa <- a$clone()$requires_grad_(TRUE)
    l <- linalg_cholesky(aa)
    ld <- 2 * torch_log(torch_diagonal(l, dim1 = 2, dim2 = 3))$sum()
    ld$backward()
    aa$grad$sum()$item()
  })
  t_loop <- if (b <= 2000) tm(\() for (i in seq_len(b)) linalg_cholesky(a[i, , ]), n = 1) else NA
  a_r <- as_array(a)
  t_base <- tm(\() for (i in seq_len(b)) chol(a_r[i, , ]), n = 1)
  k <- b * d
  t_dense <- if (k <= 6000) {
    dd <- torch_block_diag(lapply(seq_len(b), \(i) a[i, , ]))
    tm(\() linalg_cholesky(dd), n = 1)
  } else NA
  res[[length(res) + 1]] <- data.frame(blocks = b, d = d, k = k, batch_s = t_batch, batch_grad_s = t_grad,
    torch_loop_s = t_loop, base_loop_s = t_base, dense_kxk_s = t_dense)
  print(tail(res[[length(res)]], 1))
}
out <- do.call(rbind, res)
print(signif(out, 3))
saveRDS(out, "batch_chol.rds")
