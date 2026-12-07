# 任務 Z1b-fix（Mac mini）：單獨調查 pcm K=5 N=10000 為何增量高達 ~428 MB（比 Linux 213 MB 多一倍）
# 支援兩種模式：
# - stage <0..4>：分段建構與求值（搭配外層 /usr/bin/time -l 量每一階段的真實峰值 RSS）
#   0 = 建 jaba() + gc()
#   1 = 0 + torch_laplace_obj(..., n_chunk = 1L)
#   2 = 1 + 1 次 o$fn(p1)（內層 Newton，無 graph = TRUE）
#   3 = 2 + 1 次 o$gr(p1)（外層隱函數微分，graph = TRUE）
#   4 = 3 + 第 2 次 o$fn(p2) + o$gr(p2)
# - pure_dpcm：不經 jaba()/TMB，直接用純 torch 跑 60000 列 × K=5 的 dpcm_cols 一階+二階+外層反傳，
#   單獨量 torch 0.16.3 的 dpcm_cols 計算圖峰值增量。
# 用法：Rscript z1b_fix_pcm_diag_mac.R <stage0|stage1|stage2|stage3|stage4|pure_dpcm>
args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args) >= 1) args[1] else "stage4"

root <- Sys.getenv("JABA_SRC", getwd())
suppressMessages(pkgload::load_all(root, quiet = TRUE))
torch::torch_set_num_threads(1L)

get_rss_mb <- function() {
  as.numeric(ps::ps_memory_info()[["rss"]]) / 1e6
}

if (mode == "pure_dpcm") {
  invisible(gc())
  rss0 <- get_rss_mb()
  n <- 10000L
  J <- 6L
  k_cat <- 5L
  set.seed(1)
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  th_init <- rnorm(n)
  dl <- matrix(rnorm(J * (k_cat - 1L)), J)
  y <- vapply(seq_len(nrow(g)), \(r) {
    s <- c(0, cumsum(th_init[g$person[r]] - dl[g$item[r], ]))
    sample.int(k_cat, 1L, prob = exp(s - max(s)))
  }, integer(1))
  p_idx <- torch::torch_tensor(as.integer(g$person), dtype = torch::torch_long())$clone()
  i_idx <- torch::torch_tensor(as.integer(g$item), dtype = torch::torch_long())$clone()
  y_t <- torch::torch_tensor(as.integer(y), dtype = torch::torch_long())$clone()
  invisible(gc())
  rss_data <- get_rss_mb()

  # 模擬一次 chunk_fgh(graph = TRUE) + 外層反傳（與 R/torch_core.R t_pcm_core 相同運算）
  b_t <- torch::torch_tensor(rep(0, n), dtype = torch::torch_float64())$clone()$requires_grad_(TRUE)
  delta_t <- torch::torch_tensor(as.numeric(dl), dtype = torch::torch_float64())$clone()$requires_grad_(TRUE)
  delta_m <- delta_t$reshape(c(J, k_cat - 1L))
  eta <- b_t$index_select(1L, p_idx)
  z <- list(eta * 0)
  for (k in seq_len(k_cat - 1L)) {
    ck <- delta_m[, k]$index_select(1L, i_idx)
    z[[k + 1L]] <- z[[k]] + (eta - ck)
  }
  zz <- torch::torch_stack(torch::torch_broadcast_tensors(z), dim = -1L)
  lse <- torch::torch_logsumexp(zz, dim = -1L)
  ll <- torch::torch_gather(zz, -1L, y_t$unsqueeze(-1L))$squeeze(-1L) - lse
  tot <- torch::torch_sum(ll) - 0.5 * torch::torch_sum(b_t^2)
  rss_fwd <- get_rss_mb()

  g1 <- torch::autograd_grad(tot, list(b_t), create_graph = TRUE)[[1]]
  rss_g1 <- get_rss_mb()

  h1 <- -torch::autograd_grad(torch::torch_sum(g1), list(b_t), retain_graph = TRUE, create_graph = TRUE)[[1]]
  rss_h1 <- get_rss_mb()

  half_ld <- 0.5 * torch::torch_sum(torch::torch_log(h1))
  a <- torch::autograd_grad(half_ld, list(b_t), retain_graph = TRUE)[[1]]
  w <- (a / h1$detach())$detach()
  s_c <- -tot + half_ld + torch::torch_sum(g1 * w)
  gp <- torch::autograd_grad(s_c, list(delta_t))[[1]]
  rss_end <- get_rss_mb()

  cat(sprintf(
    "MODE=pure_dpcm RSS0_MB=%.1f RSS_DATA_MB=%.1f RSS_FWD_MB=%.1f RSS_G1_MB=%.1f RSS_H1_MB=%.1f RSS_END_MB=%.1f\n",
    rss0, rss_data, rss_fwd, rss_g1, rss_h1, rss_end
  ))
  quit(save = "no")
}

# stage0..stage4
n <- 10000L
J <- 6L
k_cat <- 5L
set.seed(1)
th <- rnorm(n)
g <- expand.grid(person = seq_len(n), item = seq_len(J))
dl <- matrix(rnorm(J * (k_cat - 1L)), J)
y <- vapply(seq_len(nrow(g)), \(r) {
  s <- c(0, cumsum(th[g$person[r]] - dl[g$item[r], ]))
  sample.int(k_cat, 1L, prob = exp(s - max(s)))
}, integer(1))
dat <- list(y = y, person = g$person, item = g$item, n = n, J = J, K = k_cat)
m <- jaba_model({
  delta ~ normal(0, 3, dim = c(J, K - 1))
  theta ~ normal(0, 1, dim = n) |> laplace()
  y ~ partial_credit(theta[person], delta[item, ])
})

rss_pre_jaba <- get_rss_mb()
b <- suppressMessages(jaba(m, data = dat))
rss_post_jaba <- get_rss_mb()
p <- b$obj$par
invisible(gc())
rss0 <- get_rss_mb()

if (mode == "stage0") {
  cat(sprintf("MODE=stage0 RSS_PRE_MB=%.1f RSS_POST_JABA_MB=%.1f RSS0_MB=%.1f\n", rss_pre_jaba, rss_post_jaba, rss0))
  quit(save = "no")
}

o <- torch_laplace_obj(b, p, n_chunk = 1L)
rss1 <- get_rss_mb()
if (mode == "stage1") {
  cat(sprintf("MODE=stage1 RSS0_MB=%.1f RSS_BUILD_MB=%.1f\n", rss0, rss1))
  quit(save = "no")
}

f1 <- o$fn(p + 0.001)
rss2 <- get_rss_mb()
st <- environment(o$fn)$stats
if (mode == "stage2") {
  cat(sprintf("MODE=stage2 RSS0_MB=%.1f RSS_FN1_MB=%.1f N_NEWTON=%d N_HESS=%d N_SUB=%d\n",
    rss0, rss2, st$n_newton, st$n_hess, st$n_sub))
  quit(save = "no")
}

g1 <- o$gr(p + 0.001)
rss3 <- get_rss_mb()
if (mode == "stage3") {
  cat(sprintf("MODE=stage3 RSS0_MB=%.1f RSS_GR1_MB=%.1f N_NEWTON=%d N_HESS=%d N_SUB=%d\n",
    rss0, rss3, st$n_newton, st$n_hess, st$n_sub))
  quit(save = "no")
}

f2 <- o$fn(p + 0.002)
g2 <- o$gr(p + 0.002)
rss4 <- get_rss_mb()
invisible(gc())
rss4_gc <- get_rss_mb()
cat(sprintf(
  "MODE=stage4 RSS0_MB=%.1f RSS_BUILD_MB=%.1f RSS_FN1_MB=%.1f RSS_GR1_MB=%.1f RSS_END_MB=%.1f RSS_END_GC_MB=%.1f N_NEWTON=%d N_HESS=%d N_SUB=%d\n",
  rss0, rss1, rss2, rss3, rss4, rss4_gc, st$n_newton, st$n_hess, st$n_sub
))
