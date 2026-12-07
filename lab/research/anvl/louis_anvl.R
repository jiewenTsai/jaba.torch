# louis objective in anvl (R -> XLA), the same algorithm as louis_jax.py's Louis-structured version.
# Centre fixed at the moment centre exported by r_export.R, 10 nodes.
# Usage: Rscript louis_anvl.R <tag>
# Workarounds for rules anvl does not have yet (2026-12-07, anvl 0.6.0.9000):
# - no forward rule for dot_general, max, scatter: the forward-mode layer (row Hessians) uses only
#   elementwise ops, cumsum, concatenate and sums; log_a and b are separate arguments (no subset)
# - no pullback rule for lu: log det by Cholesky
.libPaths(c(Sys.getenv("JT_RLIB", "/home/jw/R/x86_64-pc-linux-gnu-library/4.5"), .libPaths()))
Sys.setenv(R_USER_CACHE_DIR = "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/anvl/cache")
library(anvl)

args <- commandArgs(trailingOnly = TRUE)
tag <- if (length(args) > 0) args[1] else "run"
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

# ---- constant arrays (plain R, sent once as jit arguments) ----
y_mat <- matrix(0L, n_p, n_i)
y_mat[cbind(dat$person, dat$item)] <- dat$y
u_mat <- cen$mode + outer(1 / sqrt(cen$h), gh$nodes)
log_c <- log(gh$weights) - dnorm(gh$nodes, log = TRUE)
log_det_u <- -0.5 * log(cen$h)

dims4 <- c(n_p, n_t, n_i, n_s)
u_exp <- array(u_mat, dims4)
y_oh <- array(0, c(n_p, n_t, n_i, 4L))
for (cat_k in 1:4) {
  y_oh[, , , cat_k] <- array(y_mat == cat_k, c(n_p, n_i, n_t)) |> aperm(c(1, 3, 2))
}
base_pt <- dnorm(u_mat, log = TRUE) + matrix(log_c, n_p, n_t, byrow = TRUE)
# tangent c: coordinate c of every row (c 1..3 log_a steps, 4..6 b steps)
tan_a <- lapply(1:6, function(cc) {
  x <- array(0, dims4)
  if (cc <= 3) x[, , , cc] <- 1
  x
})
tan_b <- lapply(1:6, function(cc) {
  x <- array(0, dims4)
  if (cc > 3) x[, , , cc - 3] <- 1
  x
})
delta <- array(0, c(n_i, 6L, n_i, 6L))
for (i in seq_len(n_i)) delta[i, , i, ] <- 1
mask_a <- diag(rep(c(1, 0), each = n_k / 2))
mask_b <- diag(rep(c(0, 1), each = n_k / 2))
log2pi <- log(2 * pi)

# ---- model pieces (traced inside jit) ----
lnorm <- function(x, m, s) -0.5 * ((x - m) / s)^2 - log(s) - 0.5 * log2pi

expand <- function(x) nv_broadcast_to(nv_reshape(x, c(1L, 1L, n_i, n_s)), dims4)

# row log-likelihoods [P, T, I] from expanded parameters [P, T, I, S]
rows_ll <- function(la_e, b_e, d) {
  eta <- exp(la_e) * (d$u_exp - b_e)
  logits <- nv_concatenate(nv_fill(0, c(n_p, n_t, n_i, 1L)), nv_cumsum(eta, axis = 4L), axis = 4L)
  lse <- log(nv_sum(exp(logits), axes = 4L))
  obs <- nv_sum(d$y_oh * logits, axes = 4L)
  obs - lse
}

sum_rows <- function(la_e, b_e, d) nv_sum(rows_ll(la_e, b_e, d))

grad_rows <- function(la_e, b_e, d) {
  g <- gradient(sum_rows, wrt = c("la_e", "b_e"))(la_e, b_e, d)
  nv_concatenate(g[[1]], g[[2]], axis = 4L)
}

log_sum_exp_t <- function(a_pt) {
  m <- nv_max(a_pt, axes = 2L, drop = FALSE)
  nv_reshape(m, n_p) + log(nv_sum(exp(a_pt - nv_broadcast_to(m, c(n_p, n_t))), axes = 2L))
}

loglik <- function(la, b, d) {
  ll_pt <- nv_sum(rows_ll(expand(la), expand(b), d), axes = 3L)
  nv_sum(d$log_det_u + log_sum_exp_t(ll_pt + d$base_pt))
}

prior_psi <- function(la, b, mu_a, s_a, mu_b, s_b) {
  mu_b_mat <- nv_broadcast_to(nv_reshape(mu_b, c(1L, n_s)), c(n_i, n_s))
  nv_sum(lnorm(la, mu_a, s_a)) + nv_sum(lnorm(b, mu_b_mat, s_b))
}

obj_j <- function(la, b, mu_a, s_a, mu_b, s_b, d) {
  -loglik(la, b, d) - prior_psi(la, b, mu_a, s_a, mu_b, s_b)
}

g_psi <- function(la, b, mu_a, s_a, mu_b, s_b, d) {
  g <- gradient(obj_j, wrt = c("la", "b"))(la, b, mu_a, s_a, mu_b, s_b, d)
  nv_reshape(nv_concatenate(g[[1]], g[[2]], axis = 2L), n_k)
}

h_louis <- function(la, b, mu_a, s_a, mu_b, s_b, d) {
  la_e <- expand(la)
  b_e <- expand(b)
  ll_rows <- rows_ll(la_e, b_e, d)
  a_pt <- nv_sum(ll_rows, axes = 3L) + d$base_pt
  m <- nv_max(a_pt, axes = 2L, drop = FALSE)
  w_pt <- exp(a_pt - nv_broadcast_to(m, c(n_p, n_t)))
  pi_pt <- w_pt / nv_broadcast_to(nv_sum(w_pt, axes = 2L, drop = FALSE), c(n_p, n_t))
  # D: row gradients [P, T, I, 6]
  d_rows <- grad_rows(la_e, b_e, d)
  # row Hessians: column c of every row's 6 x 6 block, by forward over reverse
  pf <- pushforward(grad_rows, la_e, b_e, d)
  s_cols <- lapply(1:6, function(cc) {
    nv_reshape(pf(d$tan_a[[cc]], d$tan_b[[cc]], NULL), c(n_p, n_t, n_i, 6L, 1L))
  })
  s_rows <- nv_concatenate(s_cols[[1]], s_cols[[2]], s_cols[[3]], s_cols[[4]], s_cols[[5]], s_cols[[6]], axis = 5L)
  pi5 <- nv_broadcast_to(nv_reshape(pi_pt, c(n_p, n_t, 1L, 1L, 1L)), c(n_p, n_t, n_i, 6L, 6L))
  b_blocks <- nv_sum(pi5 * s_rows, axes = c(1L, 2L))
  b_full <- nv_broadcast_to(nv_reshape(b_blocks, c(n_i, 6L, 1L, 6L)), c(n_i, 6L, n_i, 6L)) * d$delta
  b_mat <- nv_reshape(b_full, c(n_k, n_k))
  # C: pi-weighted covariance of the row-gradient sums
  pi4 <- nv_broadcast_to(nv_reshape(pi_pt, c(n_p, n_t, 1L, 1L)), c(n_p, n_t, n_i, 6L))
  g_bar <- nv_sum(pi4 * d_rows, axes = 2L, drop = FALSE)
  d_c <- d_rows - nv_broadcast_to(g_bar, c(n_p, n_t, n_i, 6L))
  d_mat <- nv_reshape(d_c, c(n_p * n_t, n_k))
  w_vec <- nv_broadcast_to(nv_reshape(pi_pt, c(n_p * n_t, 1L)), c(n_p * n_t, n_k))
  c_mat <- nv_crossprod(d_mat * w_vec, d_mat)
  prior_h <- d$mask_a / s_a^2 + d$mask_b / s_b^2
  hh <- -b_mat - c_mat + prior_h
  (hh + nv_transpose(hh)) / 2
}

log_det_chol <- function(hh) 2 * nv_sum(log(nv_extract_diag(nv_chol(hh, lower = TRUE))))

obj_l <- function(la, b, mu_a, s_a, mu_b, s_b, d) {
  obj_j(la, b, mu_a, s_a, mu_b, s_b, d) + 0.5 * log_det_chol(h_louis(la, b, mu_a, s_a, mu_b, s_b, d))
}

# ---- compiled entry points ----
newton_parts <- jit(function(la, b, mu_a, s_a, mu_b, s_b, d) {
  list(g = g_psi(la, b, mu_a, s_a, mu_b, s_b, d), h = h_louis(la, b, mu_a, s_a, mu_b, s_b, d))
})

fn_only_c <- jit(function(la, b, mu_a, s_a, mu_b, s_b, d) {
  hh <- h_louis(la, b, mu_a, s_a, mu_b, s_b, d)
  j <- obj_j(la, b, mu_a, s_a, mu_b, s_b, d)
  ld <- log_det_chol(hh)
  list(f = j + 0.5 * ld - n_k / 2 * log2pi, j = j, ld = ld)
})

fn_gr_c <- jit(function(la, b, mu_a, s_a, mu_b, s_b, d) {
  hh <- h_louis(la, b, mu_a, s_a, mu_b, s_b, d)
  f <- obj_j(la, b, mu_a, s_a, mu_b, s_b, d) + 0.5 * log_det_chol(hh) - n_k / 2 * log2pi
  gl <- gradient(obj_l, wrt = c("la", "b", "mu_a", "s_a", "mu_b", "s_b"))(la, b, mu_a, s_a, mu_b, s_b, d)
  l_psi <- nv_reshape(nv_concatenate(gl$la, gl$b, axis = 2L), c(n_k, 1L))
  v <- nv_reshape(nv_solve(hh, l_psi), n_k)
  cross_fun <- function(mu_a, s_a, mu_b, s_b, la, b, v, d) nv_sum(g_psi(la, b, mu_a, s_a, mu_b, s_b, d) * v)
  cr <- gradient(cross_fun, wrt = c("mu_a", "s_a", "mu_b", "s_b"))(mu_a, s_a, mu_b, s_b, la, b, v, d)
  l_phi <- nv_concatenate(nv_reshape(gl$mu_a, 1L), nv_reshape(gl$s_a, 1L), gl$mu_b, nv_reshape(gl$s_b, 1L))
  c_phi <- nv_concatenate(nv_reshape(cr$mu_a, 1L), nv_reshape(cr$s_a, 1L), cr$mu_b, nv_reshape(cr$s_b, 1L))
  list(f = f, gr = l_phi - c_phi)
})

# ---- driver (plain R) ----
f64 <- function(x) nv_array(x, dtype = "f64")
s64 <- function(x) nv_scalar(x, dtype = "f64")
phi_args <- function(p) list(mu_a = s64(p[1]), s_a = s64(p[2]), mu_b = f64(p[3:5]), s_b = s64(p[6]))

newton <- function(psi, p, d, tol = 1e-8, max_it = 50L) {
  ph <- phi_args(p)
  it <- 0L
  repeat {
    la <- f64(matrix(psi[1:30], n_i, n_s))
    b <- f64(matrix(psi[31:60], n_i, n_s))
    np_ <- newton_parts(la, b, ph$mu_a, ph$s_a, ph$mu_b, ph$s_b, d)
    g <- as_array(np_$g)
    if (max(abs(g)) < tol || it >= max_it) break
    psi <- psi - solve(as_array(np_$h), g)
    it <- it + 1L
  }
  list(psi = psi, it = it)
}

call_at <- function(fun, psi, p, d) {
  ph <- phi_args(p)
  la <- f64(matrix(psi[1:30], n_i, n_s))
  b <- f64(matrix(psi[31:60], n_i, n_s))
  fun(la, b, ph$mu_a, ph$s_a, ph$mu_b, ph$s_b, d)
}

fn_gr <- function(psi0, p, d) {
  nt <- newton(psi0, p, d)
  r <- call_at(fn_gr_c, nt$psi, p, d)
  list(f = as_array(r$f), gr = as_array(r$gr), psi = nt$psi, it = nt$it)
}

fn_only <- function(psi0, p, d) {
  nt <- newton(psi0, p, d)
  r <- call_at(fn_only_c, nt$psi, p, d)
  list(f = as_array(r$f), j = as_array(r$j), ld = as_array(r$ld), psi = nt$psi, it = nt$it)
}

out <- list(tag = tag, anvl = as.character(packageVersion("anvl")))
with_default_dtypes(c(float = "f64"), {
  d <- list(
    u_exp = f64(u_exp), y_oh = f64(y_oh), base_pt = f64(base_pt), log_det_u = f64(log_det_u),
    tan_a = lapply(tan_a, f64), tan_b = lapply(tan_b, f64), delta = f64(delta),
    mask_a = f64(mask_a), mask_b = f64(mask_b)
  )
  p_hat <- ref$p[ref$point == "p0"]
  psi0 <- c(psi_p0$log_a, psi_p0$b)

  # compile + first call
  t0 <- proc.time()[[3]]
  first <- fn_gr(psi0, p_hat, d)
  out$compile_plus_first_s <- proc.time()[[3]] - t0
  t0 <- proc.time()[[3]]
  first_fn <- fn_only(psi0, p_hat, d)
  out$compile_fn_only_s <- proc.time()[[3]] - t0
  r0 <- ref[ref$point == "p0", ]
  out$check_p0 <- c(j_anvl = first_fn$j, j_R = r0$J[1], ld_anvl = first_fn$ld, ld_R = r0$logdet[1])

  # validation (P-J1): fn and gr at p0 and p0 + 0.05
  for (lab in c("p0", "p1")) {
    p <- if (lab == "p0") p_hat else p_hat + 0.05
    r <- fn_gr(psi0, p, d)
    rr <- ref[ref$point == lab, ]
    out[[paste0("val_", lab)]] <- c(
      fn_rel = abs(r$f - rr$fn[1]) / abs(rr$fn[1]),
      gr_rel_max = max(abs(r$gr - rr$gr)) / max(max(abs(rr$gr)), 1e-12),
      gr_abs_max = max(abs(r$gr - rr$gr)), newton_it = r$it
    )
  }

  # timing: same new points as R and JAX, warm start from the previous solution
  psi_prev <- fn_gr(psi0, p_hat, d)$psi
  times <- numeric(5)
  its <- integer(5)
  for (k in 1:5) {
    t0 <- proc.time()[[3]]
    r <- fn_gr(psi_prev, p_hat + 0.01 * k, d)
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
    r <- fn_only(psi_prev, p_hat - 0.01 * k, d)
    times[k] <- proc.time()[[3]] - t0
    psi_prev <- r$psi
  }
  out$fresh_fn_only_s <- times
  out$fresh_fn_only_median_s <- median(times)
  # one Newton step's compiled pieces (g and H), 20 calls
  ph <- phi_args(p_hat)
  la <- f64(matrix(psi0[1:30], n_i, n_s))
  b <- f64(matrix(psi0[31:60], n_i, n_s))
  invisible(as_array(newton_parts(la, b, ph$mu_a, ph$s_a, ph$mu_b, ph$s_b, d)$h))
  t0 <- proc.time()[[3]]
  for (rep_i in 1:20) hh <- as_array(newton_parts(la, b, ph$mu_a, ph$s_a, ph$mu_b, ph$s_b, d)$h)
  out$t_newton_parts_ms <- (proc.time()[[3]] - t0) / 20 * 1000
})
str(out)
saveRDS(out, file.path(out_dir, sprintf("anvl_%s.rds", tag)))
