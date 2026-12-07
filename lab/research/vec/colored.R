# 研究線：t2 與加權 Hessian 的「區塊座標 y + 手動著色 + 純量輸出」寫法，能不能讓 vectorize 有用。
# 手寫 PCM 列（400 人 × 10 題、10 節點），y = 60 個區塊元素（每題 6 個：3 個 log_a 偏移、3 個 b 偏移）。
# 三種做法，各自量「走過 10 個節點」的時間：
#   sub：louis 現在的做法。加權 Hessian 用 tp_wh（梯度磁帶的 subgraph 稀疏 Jacobian，60 個輸出）；
#        t2 用共用 z 的逐列磁帶 tp_tau → jacfun（每列一個輸出）
#   col_plain / col_vec：G = ∇g（純量輸出，一次反向），HV_k = ∇(V_k·G)（著色方向，6 次），
#        T = Σ_k M_k·HV_k = Σ_b tr(W_b H_bb)，t2 = ∇T（純量輸出，一次反向）。col_vec 錄帶時開 vectorize
#   all_vec：同 col_vec，但 10 個節點放進同一條磁帶（不再逐節點 force.update）
# 用法：Rscript colored.R <arm>
library(RTMB)
arm <- commandArgs(trailingOnly = TRUE)[1]
# sub_lsa：sub 但 log-sum-exp 用 RTMB::logspace_add（jaba 的 logit_pick() 的寫法）
use_lsa <- arm == "sub_lsa"
use_abs <- arm == "sub_abs"
tag <- arm
if (use_lsa || use_abs) arm <- "sub"
# 穩定、不用 atomic 的兩兩 log-sum-exp：max(a, b) + log1p(exp(-|a - b|))，max 用 (a + b + |a - b|) / 2
lse2 <- function(a, b) {
  d <- abs(a - b)
  (a + b + d) / 2 + log1p(exp(-d))
}
jax_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax"
out_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/vec"
dat <- read.csv(file.path(jax_dir, "data.csv"))
cen <- read.csv(file.path(jax_dir, "centre.csv"))
gh <- read.csv(file.path(jax_dir, "gh.csv"))
psi <- read.csv(file.path(jax_dir, "psi_p0.csv"))
n_p <- 400L
n_i <- 10L
n_t <- nrow(gh)
n_r <- n_p * n_i
n_y <- 6L * n_i
u_mat <- cen$mode + outer(1 / sqrt(cen$h), gh$nodes)
la <- matrix(psi$log_a, n_i, 3)
b <- matrix(psi$b, n_i, 3)
y_mat <- matrix(0L, n_p, n_i)
y_mat[cbind(dat$person, dat$item)] <- dat$y
set.seed(1)
w_mat <- matrix(runif(n_r * n_t, 0.5, 1.5) / n_t, n_r, n_t)
w_blk <- lapply(seq_len(n_i), \(i) crossprod(matrix(rnorm(36), 6)) / 6 + diag(6))
m_k <- lapply(1:6, \(k) unlist(lapply(w_blk, \(wb) wb[, k])))
v_k <- lapply(1:6, \(k) as.numeric(rep(1:6, n_i) == k))
y0 <- numeric(n_y)
le <- new.env()
le$t <- 1L
le$flip <- FALSE
yin <- function() {
  le$flip <- !le$flip
  if (le$flip) y0 else y0 + 1e-300
}
mem_mb <- function() as.numeric(sub(".*:\\s+(\\d+) kB", "\\1", grep("VmRSS", readLines("/proc/self/status"), value = TRUE))) / 1024

# 第 i 題的列（長度 = 該題的人數 × 節點數），z 是那一題的 6 個偏移（AD 純量）
item_rows <- function(z, i, u, yy) {
  e1 <- exp(la[i, 1] + z[1]) * (u - b[i, 1] - z[4])
  e2 <- exp(la[i, 2] + z[2]) * (u - b[i, 2] - z[5])
  e3 <- exp(la[i, 3] + z[3]) * (u - b[i, 3] - z[6])
  c2 <- e1 + e2
  c3 <- c2 + e3
  lse <- if (use_lsa) {
    Reduce(logspace_add, list(0 * e1, e1, c2, c3))
  } else if (use_abs) {
    Reduce(lse2, list(0 * e1, e1, c2, c3))
  } else {
    log(1 + exp(e1) + exp(c2) + exp(c3))
  }
  (yy == 2) * e1 + (yy == 3) * c2 + (yy == 4) * c3 - lse
}
# 一個節點的加權和 g(y) = Σ_r w_rt ℓ_rt(y)（節點與權重用 DataEval 換）
g_node <- function(y) {
  s <- 0
  for (i in seq_len(n_i)) {
    u <- DataEval(function(d) u_mat[, le$t], y[1])
    w <- local({
      ii <- i
      DataEval(function(d) w_mat[(ii - 1) * n_p + seq_len(n_p), le$t], y[1])
    })
    s <- s + sum(w * item_rows(y[(i - 1) * 6 + 1:6], i, u, y_mat[, i]))
  }
  s
}
# 所有節點一起（每題 n_p × n_t 列）
g_all <- function(y) {
  s <- 0
  for (i in seq_len(n_i)) {
    w <- as.vector(w_mat[(i - 1) * n_p + seq_len(n_p), ])
    s <- s + sum(w * item_rows(y[(i - 1) * 6 + 1:6], i, as.vector(u_mat), rep(y_mat[, i], n_t)))
  }
  s
}
med <- function(f, k = 7) {
  tt <- numeric(k)
  for (j in seq_len(k)) {
    t0 <- proc.time()[[3]]
    f()
    tt[j] <- proc.time()[[3]] - t0
  }
  list(med = median(tt), all = tt)
}

t_build <- proc.time()[[3]]
if (arm == "sub") {
  # 加權 Hessian：tp_wh = 梯度磁帶的 subgraph 稀疏 Jacobian
  tp_wh <- MakeTape(g_node, y0)$jacfun()$jacfun(sparse = TRUE)
  # 逐列：共用 z（每題同一組 6 個偏移）
  le$omega <- matrix(0, n_r, 36)
  f_loc <- function(z) {
    u <- DataEval(function(d) u_mat[, le$t], z[1])
    do.call(c, lapply(seq_len(n_i), \(i) item_rows(z, i, u, y_mat[, i])))
  }
  tp_l <- MakeTape(f_loc, numeric(6))
  tp_j <- tp_l$jacfun()
  tp_h <- tp_j$jacfun()
  tp_t2 <- MakeTape(function(z) {
    hm <- DataEval(function(d) le$omega, z[1])
    rowSums(matrix(tp_h(z), n_r, 36) * hm)
  }, numeric(6))$jacfun()
  w_rows <- do.call(rbind, lapply(seq_len(n_i), \(i) matrix(as.vector(w_blk[[i]]), n_p, 36, byrow = TRUE)))
  hess_sweep <- function() {
    h <- matrix(0, n_y, n_y)
    for (t in seq_len(n_t)) {
      le$t <- t
      tp_wh$force.update()
      h <- h + as.matrix(tp_wh(yin()))
    }
    h
  }
  s_sweep <- function() {
    for (t in seq_len(n_t)) {
      le$t <- t
      tp_l$force.update(); tp_j$force.update(); tp_h$force.update()
      tp_h(numeric(6))
    }
  }
  t2_sweep <- function() {
    t2 <- numeric(n_y)
    for (t in seq_len(n_t)) {
      le$t <- t
      le$omega <- w_mat[, t] * w_rows
      tp_t2$force.update()
      t2m <- matrix(tp_t2(numeric(6)), n_r, 6)
      agg <- rowsum(t2m, rep(seq_len(n_i), each = n_p))
      t2 <- t2 + as.vector(t(agg))
    }
    t2
  }
  build_s <- proc.time()[[3]] - t_build
  res <- list(hess = med(hess_sweep), s_rows = med(s_sweep), t2 = med(t2_sweep))
  h_val <- hess_sweep()
  t2_val <- t2_sweep()
} else {
  vec <- arm %in% c("col_vec", "all_vec")
  if (vec) TapeConfig(vectorize = "enable")
  g_fun <- if (arm == "all_vec") g_all else g_node
  tp_gg <- MakeTape(g_fun, y0)$jacfun()
  tp_hv <- lapply(1:6, \(k) MakeTape(function(y) sum(v_k[[k]] * tp_gg(y)), y0)$jacfun())
  tp_t2 <- MakeTape(function(y) {
    s <- 0
    for (k in 1:6) s <- s + sum(m_k[[k]] * tp_hv[[k]](y))
    s
  }, y0)$jacfun()
  TapeConfig(vectorize = "disable")
  nodes <- if (arm == "all_vec") 1L else seq_len(n_t)
  upd <- function(t) {
    le$t <- t
    if (arm != "all_vec") for (tp in c(list(tp_gg, tp_t2), tp_hv)) tp$force.update()
  }
  hess_sweep <- function() {
    h <- matrix(0, n_y, n_y)
    for (t in nodes) {
      upd(t)
      yy <- yin()
      hc <- vapply(1:6, \(k) tp_hv[[k]](yy), numeric(n_y))
      for (k in 1:6) {
        sel <- which(v_k[[k]] == 1)
        for (s in sel) {
          blk <- (s - 1) %/% 6
          h[blk * 6 + 1:6, s] <- h[blk * 6 + 1:6, s] + hc[blk * 6 + 1:6, k]
        }
      }
    }
    h
  }
  t2_sweep <- function() {
    t2 <- numeric(n_y)
    for (t in nodes) {
      upd(t)
      t2 <- t2 + tp_t2(yin())
    }
    t2
  }
  build_s <- proc.time()[[3]] - t_build
  res <- list(hess = med(hess_sweep), t2 = med(t2_sweep))
  h_val <- hess_sweep()
  t2_val <- t2_sweep()
}
out <- list(arm = arm, build_s = build_s, mem_mb = mem_mb(),
  times = vapply(res, `[[`, numeric(1), "med"))
str(out)
saveRDS(c(out, list(h = h_val, t2 = t2_val)), file.path(out_dir, sprintf("col_%s.rds", tag)))
