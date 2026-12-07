# louis 目標函數的 torch 版，按人分批累加（精確，不是隨機 mini-batch）。
# 對數概似、Louis Hessian、ψ 梯度都是各人相加；log det 的導數用固定的 W = H⁻¹：
# ∂ log det H = tr(W ∂H) = Σ_c ∂ tr(W H_c)，每批只對自己那段反傳。外層 φ 只出現在先驗，交叉項不用跑資料。
# 用法：Rscript louis_torch_chunk.R <tag> <threads>；環境變數 DATA_DIR、CHUNKS、TAN（1 = 原本的 one-hot 選欄）、GC_MB
library(torch)

args <- commandArgs(trailingOnly = TRUE)
tag <- if (length(args) > 0) args[1] else "run"
n_threads <- if (length(args) > 1) as.integer(args[2]) else 1L
torch_set_num_threads(n_threads)
data_dir <- Sys.getenv("DATA_DIR")
n_chunk <- as.integer(Sys.getenv("CHUNKS", "1"))
use_tan <- Sys.getenv("TAN", "0") == "1"
gc_mb <- Sys.getenv("GC_MB", "")
if (nzchar(gc_mb)) options(torch.threshold_call_gc = as.integer(gc_mb))

status_kb <- function(key) {
  ln <- grep(paste0("^", key, ":"), readLines("/proc/self/status"), value = TRUE)
  as.numeric(gsub("[^0-9]", "", ln))
}
reset_hwm <- function() try(writeLines("5", "/proc/self/clear_refs"), silent = TRUE)
hwm_gb <- function() status_kb("VmHWM") / 1e6

dat <- read.csv(file.path(data_dir, "data.csv"))
cen <- read.csv(file.path(data_dir, "centre.csv"))
gh <- read.csv(file.path(data_dir, "gh.csv"))
ref <- read.csv(file.path(data_dir, "r_ref.csv"))
psi_p0 <- read.csv(file.path(data_dir, "psi_p0.csv"))

n_p <- max(dat$person)
n_t <- nrow(gh)
n_i <- max(dat$item)
n_s <- 3L
n_k <- 2L * n_i * n_s
dt <- torch_float64()
tt <- function(x) torch_tensor(x, dtype = dt)

y_mat <- matrix(0L, n_p, n_i)
y_mat[cbind(dat$person, dat$item)] <- dat$y
u_mat <- cen$mode + outer(1 / sqrt(cen$h), gh$nodes)
log_c <- log(gh$weights) - dnorm(gh$nodes, log = TRUE)
log2pi <- log(2 * pi)
mask_a <- tt(diag(rep(c(1, 0), each = n_k / 2)))
mask_b <- tt(diag(rep(c(0, 1), each = n_k / 2)))
perm <- as.vector(t(matrix(seq_len(n_k), 6L, n_i)))

# 一批人的資料張量
make_d <- function(idx) {
  np_c <- length(idx)
  dims4 <- c(np_c, n_t, n_i, n_s)
  u_c <- u_mat[idx, , drop = FALSE]
  y_c <- y_mat[idx, , drop = FALSE]
  y_oh <- array(0, c(np_c, n_t, n_i, 4L))
  for (cat_k in 1:4) {
    y_oh[, , , cat_k] <- array(y_c == cat_k, c(np_c, n_i, n_t)) |> aperm(c(1, 3, 2))
  }
  d <- list(
    dims4 = dims4,
    u_exp = tt(array(u_c, dims4)),
    y_oh = tt(y_oh),
    base_pt = tt(dnorm(u_c, log = TRUE) + matrix(log_c, np_c, n_t, byrow = TRUE)),
    log_det_u = tt(-0.5 * log(cen$h[idx])),
    zero_col = torch_zeros(c(np_c, n_t, n_i, 1L), dtype = dt)
  )
  if (use_tan) {
    d$tan <- lapply(1:6, function(cc) {
      x <- array(0, c(np_c, n_t, n_i, 6L))
      x[, , , cc] <- 1
      tt(x)
    })
  }
  d
}
chunk_id <- if (n_chunk == 1) rep(1L, n_p) else cut(seq_len(n_p), n_chunk, labels = FALSE)
reset_hwm()
dl <- lapply(seq_len(n_chunk), \(cc) make_d(which(chunk_id == cc)))
data_gb <- hwm_gb()

lnorm <- function(x, m, s) -0.5 * ((x - m) / s)^2 - torch_log(s) - 0.5 * log2pi
expand <- function(x, dc) x$view(c(1L, 1L, n_i, n_s))$expand(dc$dims4)

rows_ll <- function(la_e, b_e, dc) {
  eta <- torch_exp(la_e) * (dc$u_exp - b_e)
  logits <- torch_cat(list(dc$zero_col, torch_cumsum(eta, dim = 4L)), dim = 4L)
  obs <- torch_sum(dc$y_oh * logits, dim = 4L)
  obs - torch_logsumexp(logits, dim = 4L)
}

# 一批的負對數概似（不含先驗）
j_like <- function(la, b, dc) {
  ll_pt <- torch_sum(rows_ll(expand(la, dc), expand(b, dc), dc), dim = 3L)
  -torch_sum(dc$log_det_u + torch_logsumexp(ll_pt + dc$base_pt, dim = 2L))
}
j_prior <- function(la, b, ph) {
  mu_b_mat <- ph$mu_b$view(c(1L, n_s))$expand(c(n_i, n_s))
  -(torch_sum(lnorm(la, ph$mu_a, ph$s_a)) + torch_sum(lnorm(b, mu_b_mat, ph$s_b)))
}
prior_h <- function(ph) mask_a / ph$s_a^2 + mask_b / ph$s_b^2
sym <- function(h) (h + h$t()) / 2

# 一批的 Louis Hessian（不含先驗，未對稱化）
h_like <- function(la, b, dc, graph) {
  la_e <- expand(la, dc)
  b_e <- expand(b, dc)
  ll_rows <- rows_ll(la_e, b_e, dc)
  a_pt <- torch_sum(ll_rows, dim = 3L) + dc$base_pt
  pi_pt <- nnf_softmax(a_pt, dim = 2L)
  g <- autograd_grad(torch_sum(ll_rows), list(la_e, b_e), create_graph = TRUE)
  d_rows <- torch_cat(g, dim = 4L)
  s_cols <- lapply(1:6, function(cc) {
    target <- if (use_tan) torch_sum(d_rows * dc$tan[[cc]]) else torch_sum(d_rows[, , , cc])
    hv <- autograd_grad(target, list(la_e, b_e), create_graph = graph, retain_graph = TRUE)
    torch_cat(hv, dim = 4L)$unsqueeze(5L)
  })
  s_rows <- torch_cat(s_cols, dim = 5L)
  b_blocks <- torch_einsum("pt,pticd->icd", list(pi_pt, s_rows))
  b_mat <- torch_block_diag(lapply(seq_len(n_i), function(i) b_blocks[i, , ]))
  b_mat <- b_mat[perm, perm]
  g_bar <- torch_einsum("pt,ptic->pic", list(pi_pt, d_rows))
  d_c <- d_rows - g_bar$unsqueeze(2L)
  d_mat <- d_c$permute(c(1L, 2L, 4L, 3L))$reshape(c(-1L, n_k))
  w <- pi_pt$reshape(c(-1L, 1L))
  c_mat <- torch_matmul((d_mat * w)$t(), d_mat)
  -b_mat - c_mat
}

phi_t <- function(p, grad = FALSE) {
  list(mu_a = tt(p[1])$requires_grad_(grad), s_a = tt(p[2])$requires_grad_(grad),
       mu_b = tt(p[3:5])$requires_grad_(grad), s_b = tt(p[6])$requires_grad_(grad))
}
psi_t <- function(psi) {
  list(la = tt(matrix(psi[seq_len(n_k / 2)], n_i, n_s))$requires_grad_(TRUE),
       b = tt(matrix(psi[n_k / 2 + seq_len(n_k / 2)], n_i, n_s))$requires_grad_(TRUE))
}
flat <- function(la, b) torch_cat(list(la$t()$reshape(-1), b$t()$reshape(-1)))

# 對 ψ 的梯度：各批的概似加先驗
grad_psi <- function(ps, ph) {
  g <- numeric(n_k)
  for (dc in dl) {
    gl <- autograd_grad(j_like(ps$la, ps$b, dc), list(ps$la, ps$b))
    g <- g + as.numeric(flat(gl[[1]], gl[[2]]))
  }
  gp <- autograd_grad(j_prior(ps$la, ps$b, ph), list(ps$la, ps$b))
  g + as.numeric(flat(gp[[1]], gp[[2]]))
}
# 完整 Hessian（數值）與 J（數值）
hess_j <- function(ps, ph) {
  hh <- torch_zeros(c(n_k, n_k), dtype = dt)
  jj <- 0
  for (dc in dl) {
    hh <- hh + h_like(ps$la, ps$b, dc, graph = FALSE)$detach()
    jj <- jj + with_no_grad(as.numeric(j_like(ps$la, ps$b, dc)))
  }
  jj <- jj + with_no_grad(as.numeric(j_prior(ps$la, ps$b, ph)))
  list(h = sym(hh + prior_h(ph)), j = jj)
}

newton <- function(psi, p, tol = 1e-8, max_it = 50L) {
  ph <- phi_t(p)
  it <- 0L
  repeat {
    ps <- psi_t(psi)
    g <- grad_psi(ps, ph)
    if (max(abs(g)) < tol || it >= max_it) break
    hh <- as.matrix(hess_j(ps, ph)$h)
    psi <- psi - solve(hh, g)
    it <- it + 1L
  }
  list(psi = psi, it = it)
}

log_det_chol <- function(hh) torch_sum(2 * torch_log(torch_diagonal(linalg_cholesky(hh))))

fn_gr <- function(psi0, p) {
  nt <- newton(psi0, p)
  ph0 <- phi_t(p)
  ps <- psi_t(nt$psi)
  hj <- hess_j(ps, ph0)
  ld <- as.numeric(log_det_chol(hj$h))
  f <- hj$j + 0.5 * ld - n_k / 2 * log2pi
  w_mat <- linalg_inv(hj$h)
  # ∂L/∂ψ：各批 j_like + ½ tr(W H_c)
  l_psi <- numeric(n_k)
  for (dc in dl) {
    s_c <- j_like(ps$la, ps$b, dc) + tt(0.5) * torch_sum(w_mat * h_like(ps$la, ps$b, dc, graph = TRUE))
    gl <- autograd_grad(s_c, list(ps$la, ps$b))
    l_psi <- l_psi + as.numeric(flat(gl[[1]], gl[[2]]))
  }
  # 先驗部分：對 ψ 和 φ
  ph <- phi_t(p, grad = TRUE)
  ps2 <- psi_t(nt$psi)
  s_p <- j_prior(ps2$la, ps2$b, ph) + tt(0.5) * torch_sum(w_mat * prior_h(ph))
  gp <- autograd_grad(s_p, list(ps2$la, ps2$b, ph$mu_a, ph$s_a, ph$mu_b, ph$s_b))
  l_psi <- l_psi + as.numeric(flat(gp[[1]], gp[[2]]))
  l_phi <- c(as.numeric(gp[[3]]), as.numeric(gp[[4]]), as.numeric(gp[[5]]), as.numeric(gp[[6]]))
  v <- solve(as.matrix(hj$h), l_psi)
  # 交叉項 ∂/∂φ (∇_ψ J · v)：只有先驗含 φ
  ph3 <- phi_t(p, grad = TRUE)
  ps3 <- psi_t(nt$psi)
  g2 <- autograd_grad(j_prior(ps3$la, ps3$b, ph3), list(ps3$la, ps3$b), create_graph = TRUE)
  cr <- autograd_grad(torch_sum(flat(g2[[1]], g2[[2]]) * tt(v)), list(ph3$mu_a, ph3$s_a, ph3$mu_b, ph3$s_b))
  c_phi <- c(as.numeric(cr[[1]]), as.numeric(cr[[2]]), as.numeric(cr[[3]]), as.numeric(cr[[4]]))
  list(f = f, gr = l_phi - c_phi, psi = nt$psi, it = nt$it, ld = ld, j = hj$j)
}

fn_only <- function(psi0, p) {
  nt <- newton(psi0, p)
  ph <- phi_t(p)
  ps <- psi_t(nt$psi)
  hj <- hess_j(ps, ph)
  ld <- as.numeric(log_det_chol(hj$h))
  list(f = hj$j + 0.5 * ld - n_k / 2 * log2pi, j = hj$j, ld = ld, psi = nt$psi, it = nt$it)
}

out <- list(tag = tag, torch = as.character(packageVersion("torch")), threads = n_threads, chunks = n_chunk,
  tan = use_tan, gc_mb = gc_mb, data_peak_gb = data_gb)
p_hat <- ref$p[ref$point == "p0"]
psi0 <- c(psi_p0$log_a, psi_p0$b)
for (lab in c("p0", "p1")) {
  p <- if (lab == "p0") p_hat else p_hat + 0.05
  r <- fn_gr(psi0, p)
  rr <- ref[ref$point == lab, ]
  out[[paste0("val_", lab)]] <- c(fn_rel = abs(r$f - rr$fn[1]) / abs(rr$fn[1]), gr_abs_max = max(abs(r$gr - rr$gr)),
    newton_it = r$it)
}
psi_prev <- fn_gr(psi0, p_hat)$psi
reset_hwm()
times <- numeric(5)
for (k in 1:5) {
  t0 <- proc.time()[[3]]
  r <- fn_gr(psi_prev, p_hat + 0.01 * k)
  times[k] <- proc.time()[[3]] - t0
  psi_prev <- r$psi
}
out$fn_gr_peak_gb <- hwm_gb()
out$fresh_fn_gr_s <- times
out$fresh_fn_gr_median_s <- median(times)
reset_hwm()
times <- numeric(5)
for (k in 1:5) {
  t0 <- proc.time()[[3]]
  r <- fn_only(psi_prev, p_hat - 0.01 * k)
  times[k] <- proc.time()[[3]] - t0
  psi_prev <- r$psi
}
out$fn_only_peak_gb <- hwm_gb()
out$fresh_fn_only_s <- times
out$fresh_fn_only_median_s <- median(times)
str(out)
saveRDS(out, file.path(data_dir, sprintf("chunk_%s.rds", tag)))
