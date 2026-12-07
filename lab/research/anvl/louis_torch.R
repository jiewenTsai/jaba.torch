# louis objective in R torch (eager libtorch, no compilation), the same algorithm as louis_jax.py's
# Louis-structured version and louis_anvl.R. Centre fixed at the exported moment centre, 10 nodes.
# Usage: Rscript louis_torch.R <tag> <threads>
library(torch)

args <- commandArgs(trailingOnly = TRUE)
tag <- if (length(args) > 0) args[1] else "run"
n_threads <- if (length(args) > 1) as.integer(args[2]) else 1L
torch_set_num_threads(n_threads)
jax_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax"
out_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/anvl"

dat <- read.csv(file.path(jax_dir, "data.csv"))
cen <- read.csv(file.path(jax_dir, "centre.csv"))
gh <- read.csv(file.path(jax_dir, "gh.csv"))
ref <- read.csv(file.path(jax_dir, "r_ref.csv"))
psi_p0 <- read.csv(file.path(jax_dir, "psi_p0.csv"))

n_p <- 400L
n_t <- nrow(gh)
n_i <- 10L
n_s <- 3L
n_k <- 2L * n_i * n_s
dt <- torch_float64()
tt <- function(x) torch_tensor(x, dtype = dt)

y_mat <- matrix(0L, n_p, n_i)
y_mat[cbind(dat$person, dat$item)] <- dat$y
u_mat <- cen$mode + outer(1 / sqrt(cen$h), gh$nodes)
log_c <- log(gh$weights) - dnorm(gh$nodes, log = TRUE)
dims4 <- c(n_p, n_t, n_i, n_s)
y_oh <- array(0, c(n_p, n_t, n_i, 4L))
for (cat_k in 1:4) {
  y_oh[, , , cat_k] <- array(y_mat == cat_k, c(n_p, n_i, n_t)) |> aperm(c(1, 3, 2))
}
d <- list(
  u_exp = tt(array(u_mat, dims4)),
  y_oh = tt(y_oh),
  base_pt = tt(dnorm(u_mat, log = TRUE) + matrix(log_c, n_p, n_t, byrow = TRUE)),
  log_det_u = tt(-0.5 * log(cen$h)),
  zero_col = torch_zeros(c(n_p, n_t, n_i, 1L), dtype = dt),
  mask_a = tt(diag(rep(c(1, 0), each = n_k / 2))),
  mask_b = tt(diag(rep(c(0, 1), each = n_k / 2)))
)
d$tan <- lapply(1:6, function(cc) {
  x <- array(0, c(n_p, n_t, n_i, 6L))
  x[, , , cc] <- 1
  tt(x)
})
log2pi <- log(2 * pi)

lnorm <- function(x, m, s) -0.5 * ((x - m) / s)^2 - torch_log(s) - 0.5 * log2pi
expand <- function(x) x$view(c(1L, 1L, n_i, n_s))$expand(dims4)

rows_ll <- function(la_e, b_e) {
  eta <- torch_exp(la_e) * (d$u_exp - b_e)
  logits <- torch_cat(list(d$zero_col, torch_cumsum(eta, dim = 4L)), dim = 4L)
  obs <- torch_sum(d$y_oh * logits, dim = 4L)
  obs - torch_logsumexp(logits, dim = 4L)
}

obj_j <- function(la, b, ph) {
  ll_pt <- torch_sum(rows_ll(expand(la), expand(b)), dim = 3L)
  loglik <- torch_sum(d$log_det_u + torch_logsumexp(ll_pt + d$base_pt, dim = 2L))
  mu_b_mat <- ph$mu_b$view(c(1L, n_s))$expand(c(n_i, n_s))
  prior <- torch_sum(lnorm(la, ph$mu_a, ph$s_a)) + torch_sum(lnorm(b, mu_b_mat, ph$s_b))
  -loglik - prior
}

# Louis Hessian; graph = TRUE keeps the graph for a later derivative (third order)
h_louis <- function(la, b, ph, graph) {
  la_e <- expand(la)
  b_e <- expand(b)
  ll_rows <- rows_ll(la_e, b_e)
  a_pt <- torch_sum(ll_rows, dim = 3L) + d$base_pt
  pi_pt <- nnf_softmax(a_pt, dim = 2L)
  g <- autograd_grad(torch_sum(ll_rows), list(la_e, b_e), create_graph = TRUE)
  d_rows <- torch_cat(g, dim = 4L)
  s_cols <- lapply(1:6, function(cc) {
    hv <- autograd_grad(torch_sum(d_rows * d$tan[[cc]]), list(la_e, b_e), create_graph = graph, retain_graph = TRUE)
    torch_cat(hv, dim = 4L)$unsqueeze(5L)
  })
  s_rows <- torch_cat(s_cols, dim = 5L)
  b_blocks <- torch_einsum("pt,pticd->icd", list(pi_pt, s_rows))
  b_mat <- torch_block_diag(lapply(seq_len(n_i), function(i) b_blocks[i, , ]))
  # reorder from item-major blocks (i, c) to psi order (c, i), as R's as.vector of [I, 6]
  perm <- as.vector(t(matrix(seq_len(n_k), 6L, n_i)))
  b_mat <- b_mat[perm, perm]
  g_bar <- torch_einsum("pt,ptic->pic", list(pi_pt, d_rows))
  d_c <- d_rows - g_bar$unsqueeze(2L)
  d_mat <- d_c$permute(c(1L, 2L, 4L, 3L))$reshape(c(n_p * n_t, n_k))
  w <- pi_pt$reshape(c(n_p * n_t, 1L))
  c_mat <- torch_matmul((d_mat * w)$t(), d_mat)
  prior_h <- d$mask_a / ph$s_a^2 + d$mask_b / ph$s_b^2
  hh <- -b_mat - c_mat + prior_h
  (hh + hh$t()) / 2
}

# the 2 sits on the 1-d diagonal: an R scalar times a 0-d float64 tensor gives float32 in R torch
log_det_chol <- function(hh) torch_sum(2 * torch_log(torch_diagonal(linalg_cholesky(hh))))

phi_t <- function(p, grad = FALSE) {
  list(mu_a = tt(p[1])$requires_grad_(grad), s_a = tt(p[2])$requires_grad_(grad),
       mu_b = tt(p[3:5])$requires_grad_(grad), s_b = tt(p[6])$requires_grad_(grad))
}
psi_t <- function(psi) {
  list(la = tt(matrix(psi[1:30], n_i, n_s))$requires_grad_(TRUE),
       b = tt(matrix(psi[31:60], n_i, n_s))$requires_grad_(TRUE))
}
flat <- function(la, b) torch_cat(list(la$t()$reshape(-1), b$t()$reshape(-1)))

newton <- function(psi, p, tol = 1e-8, max_it = 50L) {
  ph <- phi_t(p)
  it <- 0L
  repeat {
    ps <- psi_t(psi)
    j <- obj_j(ps$la, ps$b, ph)
    g_l <- autograd_grad(j, list(ps$la, ps$b))
    g <- as.numeric(flat(g_l[[1]], g_l[[2]]))
    if (max(abs(g)) < tol || it >= max_it) break
    hh <- as.matrix(h_louis(ps$la, ps$b, ph, graph = FALSE)$detach())
    psi <- psi - solve(hh, g)
    it <- it + 1L
  }
  list(psi = psi, it = it)
}

fn_gr <- function(psi0, p) {
  nt <- newton(psi0, p)
  ph <- phi_t(p, grad = TRUE)
  ps <- psi_t(nt$psi)
  hh <- h_louis(ps$la, ps$b, ph, graph = TRUE)
  j <- obj_j(ps$la, ps$b, ph)
  l_val <- j + log_det_chol(hh) * tt(0.5)
  f <- as.numeric(l_val) - n_k / 2 * log2pi
  gl <- autograd_grad(l_val, list(ps$la, ps$b, ph$mu_a, ph$s_a, ph$mu_b, ph$s_b))
  l_psi <- flat(gl[[1]], gl[[2]])
  v <- linalg_solve(hh$detach(), l_psi$detach())
  # second evaluation of J for the cross term, with fresh leaves
  ph2 <- phi_t(p, grad = TRUE)
  ps2 <- psi_t(nt$psi)
  j2 <- obj_j(ps2$la, ps2$b, ph2)
  g2 <- autograd_grad(j2, list(ps2$la, ps2$b), create_graph = TRUE)
  cr <- autograd_grad(torch_sum(flat(g2[[1]], g2[[2]]) * v), list(ph2$mu_a, ph2$s_a, ph2$mu_b, ph2$s_b))
  l_phi <- c(as.numeric(gl[[3]]), as.numeric(gl[[4]]), as.numeric(gl[[5]]), as.numeric(gl[[6]]))
  c_phi <- c(as.numeric(cr[[1]]), as.numeric(cr[[2]]), as.numeric(cr[[3]]), as.numeric(cr[[4]]))
  list(f = f, gr = l_phi - c_phi, psi = nt$psi, it = nt$it)
}

fn_only <- function(psi0, p) {
  nt <- newton(psi0, p)
  ph <- phi_t(p)
  ps <- psi_t(nt$psi)
  hh <- h_louis(ps$la, ps$b, ph, graph = FALSE)$detach()
  j <- as.numeric(obj_j(ps$la, ps$b, ph))
  ld <- as.numeric(log_det_chol(hh))
  list(f = j + 0.5 * ld - n_k / 2 * log2pi, j = j, ld = ld, psi = nt$psi, it = nt$it)
}

out <- list(tag = tag, torch = as.character(packageVersion("torch")), threads = n_threads)
p_hat <- ref$p[ref$point == "p0"]
psi0 <- c(psi_p0$log_a, psi_p0$b)
t0 <- proc.time()[[3]]
first_fn <- fn_only(psi0, p_hat)
out$first_fn_only_s <- proc.time()[[3]] - t0
r0 <- ref[ref$point == "p0", ]
out$check_p0 <- c(j_torch = first_fn$j, j_R = r0$J[1], ld_torch = first_fn$ld, ld_R = r0$logdet[1])
for (lab in c("p0", "p1")) {
  p <- if (lab == "p0") p_hat else p_hat + 0.05
  r <- fn_gr(psi0, p)
  rr <- ref[ref$point == lab, ]
  out[[paste0("val_", lab)]] <- c(
    fn_rel = abs(r$f - rr$fn[1]) / abs(rr$fn[1]),
    gr_rel_max = max(abs(r$gr - rr$gr)) / max(max(abs(rr$gr)), 1e-12),
    gr_abs_max = max(abs(r$gr - rr$gr)), newton_it = r$it
  )
}
psi_prev <- fn_gr(psi0, p_hat)$psi
times <- numeric(5)
its <- integer(5)
for (k in 1:5) {
  t0 <- proc.time()[[3]]
  r <- fn_gr(psi_prev, p_hat + 0.01 * k)
  times[k] <- proc.time()[[3]] - t0
  psi_prev <- r$psi
  its[k] <- r$it
}
out$fresh_fn_gr_s <- times
out$fresh_fn_gr_median_s <- median(times)
out$fresh_newton_it <- its
times <- numeric(5)
for (k in 1:5) {
  t0 <- proc.time()[[3]]
  r <- fn_only(psi_prev, p_hat - 0.01 * k)
  times[k] <- proc.time()[[3]] - t0
  psi_prev <- r$psi
}
out$fresh_fn_only_s <- times
out$fresh_fn_only_median_s <- median(times)
str(out)
saveRDS(out, file.path(out_dir, sprintf("torch_%s.rds", tag)))
