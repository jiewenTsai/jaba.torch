# 任務 T3a 數值量測紀錄腳本：對應 eng_T3a_internal.md §3 全部門檻（T3a-I1 至 T3a-D2）
torch::torch_set_num_threads(1L)
pkgload::load_all(".", quiet = TRUE)
dt <- torch::torch_float64()
f64 <- function(v) torch::torch_tensor(v, dtype = dt)$clone()

cat("=== Environment ===\n")
cat("R:", R.version.string, "\n")
cat("torch:", as.character(utils::packageVersion("torch")), "\n")
cat("RTMB:", as.character(utils::packageVersion("RTMB")), "\n")
cat("torch_threads:", torch::torch_get_num_threads(), "\n\n")

cat("=== T3a-I1: torch_internal_check() ===\n")
chk <- torch_internal_check(test_inherit = TRUE)
cat("ok:", chk$ok, "\n")
cat("missing_fns:", length(chk$missing_fns), "\n")
cat("dist_ok:", chk$dist_ok, "msf_ok:", chk$msf_ok, "inherit_ok:", chk$inherit_ok, "\n")
cat("lock_objects_error:", chk$lock_objects_error, "\n\n")

cat("=== T3a-I2: t_log_ndtr(-40) ===\n")
x0 <- -40
xt <- torch::torch_tensor(x0, dtype = dt, requires_grad = TRUE)
val_t <- t_log_ndtr(xt)
g1_t <- torch::autograd_grad(val_t, xt, create_graph = TRUE)[[1L]]
g2_t <- torch::autograd_grad(g1_t, xt)[[1L]]
val <- as.numeric(val_t)
g1 <- as.numeric(g1_t)
g2 <- as.numeric(g2_t)
ref_val <- stats::pnorm(x0, log.p = TRUE)
ref_g1_log <- exp(stats::dnorm(x0, log = TRUE) - stats::pnorm(x0, log.p = TRUE))
z <- -x0
cf_tail <- 0
for (k in 60:2) {
  cf_tail <- k / (z + cf_tail)
}
d_mills <- 1 / (z + cf_tail)
ref_g1_cf <- z + d_mills
ref_g2_cf <- -ref_g1_cf * d_mills
cat(sprintf("val = %.16e  ref = %.16e  rel = %.3e  dtype = %s\n",
  val, ref_val, abs(val - ref_val) / abs(ref_val), as.character(val_t$dtype)))
cat(sprintf("g1  = %.16e  ref_cf = %.16e  ref_log = %.16e  rel_cf = %.3e  rel_log = %.3e  dtype = %s\n",
  g1, ref_g1_cf, ref_g1_log,
  abs(g1 - ref_g1_cf) / abs(ref_g1_cf),
  abs(g1 - ref_g1_log) / abs(ref_g1_log),
  as.character(g1_t$dtype)))
cat(sprintf("g2  = %.16e  ref_cf = %.16e  rel_cf = %.3e  dtype = %s\n\n",
  g2, ref_g2_cf, abs(g2 - ref_g2_cf) / abs(ref_g2_cf), as.character(g2_t$dtype)))

cat("=== T3a-I3: t_ldl_* and t_lu_* vs base::solve() ===\n")
set.seed(2026)
n <- 6L
m <- matrix(stats::rnorm(n * n), n, n)
a_spd <- crossprod(m) + diag(n) * 0.5
b_mat <- matrix(stats::rnorm(n * 3L), n, 3L)
fac_spd <- t_ldl_factor(f64(a_spd))
sol_spd <- t_ldl_solve(fac_spd[[1L]], fac_spd[[2L]], f64(b_mat))
err_spd <- max(abs(as.matrix(sol_spd) - solve(a_spd, b_mat)))

a_indef <- 0.5 * (m + t(m)) + diag(c(2, -3, 1.5, -2.5, 4, -1))
b_vec <- matrix(stats::rnorm(n), n, 1L)
fac_indef <- t_ldl_factor(f64(a_indef))
sol_indef <- t_ldl_solve(fac_indef[[1L]], fac_indef[[2L]], f64(b_vec))
err_indef <- max(abs(as.matrix(sol_indef) - solve(a_indef, b_vec)))

a_gen <- m + diag(n) * 2.0
fac_lu <- t_lu_factor(f64(a_gen))
sol_lu <- t_lu_solve(fac_lu[[1L]], fac_lu[[2L]], f64(b_mat))
err_lu <- max(abs(as.matrix(sol_lu) - solve(a_gen, b_mat)))

b_cnt <- 3L
k <- 4L
a_arr <- array(0, dim = c(b_cnt, k, k))
rhs_arr <- array(0, dim = c(b_cnt, k, 2L))
ref_arr <- array(0, dim = c(b_cnt, k, 2L))
for (i in seq_len(b_cnt)) {
  ai <- matrix(stats::rnorm(k * k), k, k) + diag(k) * 2.5
  bi <- matrix(stats::rnorm(k * 2L), k, 2L)
  a_arr[i, , ] <- ai
  rhs_arr[i, , ] <- bi
  ref_arr[i, , ] <- solve(ai, bi)
}
fac_b <- t_lu_factor(f64(a_arr))
sol_b <- t_lu_solve(fac_b[[1L]], fac_b[[2L]], f64(rhs_arr))
err_lu_b <- max(abs(as.array(sol_b) - ref_arr))

cat(sprintf("LDL SPD      max_abs_err = %.3e  dtype = %s\n", err_spd, as.character(sol_spd$dtype)))
cat(sprintf("LDL indef    max_abs_err = %.3e  dtype = %s\n", err_indef, as.character(sol_indef$dtype)))
cat(sprintf("LU general   max_abs_err = %.3e  dtype = %s\n", err_lu, as.character(sol_lu$dtype)))
cat(sprintf("LU batched   max_abs_err = %.3e  dtype = %s\n\n", err_lu_b, as.character(sol_b$dtype)))

cat("=== T3a-D1: 7 density primitives value relative error ===\n")
# 1. probit
x1 <- c(0, 1, 0, 1, 1, 0, 1, 0, 1)
eta1 <- c(-2.5, -0.4, 0.0, 0.8, 2.3, -30.0, -30.0, 30.0, 30.0)
o1 <- td_bern_probit(x1, eta1)
r1 <- x1 * stats::pnorm(eta1, log.p = TRUE) + (1 - x1) * stats::pnorm(-eta1, log.p = TRUE)
cat(sprintf("1. td_bern_probit  max_rel = %.3e  dtype = %s\n",
  max(abs(as.numeric(o1) - r1) / pmax(abs(r1), 1e-12)), as.character(o1$dtype)))

# 2. cloglog
x2 <- c(0, 1, 1, 0, 1, 0, 1, 1, 0, 1)
eta2 <- c(-3.0, -1.2, -0.3665, 0.0, 1.5, -30.0, -30.0, -10.0, 3.0, 3.0)
o2 <- td_bern_cloglog(x2, eta2)
r2 <- x2 * RTMB::logspace_sub(0 * eta2, -exp(eta2)) - (1 - x2) * exp(eta2)
cat(sprintf("2. td_bern_cloglog max_rel = %.3e  dtype = %s\n",
  max(abs(as.numeric(o2) - r2) / pmax(abs(r2), 1e-12)), as.character(o2$dtype)))

# 3. pois_log
x3 <- c(0, 1, 3, 12, 0, 2, 50)
l3 <- c(-2.0, 0.0, 1.2, 2.5, -30.0, -30.0, 5.0)
o3 <- td_pois_log(x3, l3)
r3 <- x3 * l3 - exp(l3) - lgamma(x3 + 1)
cat(sprintf("3. td_pois_log     max_rel = %.3e  dtype = %s\n",
  max(abs(as.numeric(o3) - r3) / pmax(abs(r3), 1e-12)), as.character(o3$dtype)))

# 4. nbinom_log
x4 <- c(0, 1, 4, 15, 0, 3, 100)
lm4 <- c(-1.5, 0.3, 1.8, 3.0, -15.0, 8.0, 4.5)
ls4 <- c(-1.0, 0.5, 1.2, 2.0, -2.0, -3.0, 3.0)
o4 <- td_nbinom_log(x4, lm4, ls4)
r4 <- stats::dnbinom(x4, size = exp(ls4), mu = exp(lm4), log = TRUE)
cat(sprintf("4. td_nbinom_log   max_rel = %.3e  dtype = %s\n",
  max(abs(as.numeric(o4) - r4) / pmax(abs(r4), 1e-12)), as.character(o4$dtype)))

# 5. norm_trunc
x5 <- c(0.4, 1.2, -0.8, 0.3, -10.4, 10.4)
mu5 <- c(0.1, 0.2, 0.5, -0.2, 0.0, 0.0)
sd5 <- c(1.2, 0.9, 1.1, 1.5, 1.0, 1.0)
lo5 <- c(-Inf, 0.0, -Inf, -1.0, -11.0, 10.0)
hi5 <- c(Inf, Inf, 0.0, 2.0, -10.0, 11.0)
o5 <- td_norm_trunc(x5, mu5, sd5, lo = lo5, hi = hi5)
rm5 <- numeric(length(x5))
for (i in seq_along(x5)) {
  a <- (lo5[i] - mu5[i]) / sd5[i]
  b <- (hi5[i] - mu5[i]) / sd5[i]
  if (is.infinite(a) && is.infinite(b)) {
    rm5[i] <- 0
  } else if (is.infinite(a)) {
    rm5[i] <- stats::pnorm(b, log.p = TRUE)
  } else if (is.infinite(b)) {
    rm5[i] <- stats::pnorm(a, lower.tail = FALSE, log.p = TRUE)
  } else if (a + b > 0) {
    l1 <- stats::pnorm(a, lower.tail = FALSE, log.p = TRUE)
    l2 <- stats::pnorm(b, lower.tail = FALSE, log.p = TRUE)
    rm5[i] <- l1 + log1p(-exp(l2 - l1))
  } else {
    l1 <- stats::pnorm(b, log.p = TRUE)
    l2 <- stats::pnorm(a, log.p = TRUE)
    rm5[i] <- l1 + log1p(-exp(l2 - l1))
  }
}
r5 <- stats::dnorm(x5, mu5, sd5, log = TRUE) - rm5
cat(sprintf("5. td_norm_trunc   max_rel = %.3e  dtype = %s\n",
  max(abs(as.numeric(o5) - r5) / pmax(abs(r5), 1e-12)), as.character(o5$dtype)))

# 6. norm_cens
x6 <- c(0.5, 2.0, -1.8, 0.0, 25.0, -25.0, 0.0)
mu6 <- c(0.2, 0.3, 0.4, 0.1, 0.0, 0.0, 0.0)
sd6 <- c(1.1, 0.8, 1.3, 1.2, 1.0, 1.0, 1.0)
lo6 <- c(-Inf, -Inf, -Inf, -0.5, -Inf, -Inf, 10.0)
hi6 <- c(Inf, Inf, Inf, 1.2, Inf, Inf, 11.0)
st6 <- c(0L, 1L, -1L, 2L, 1L, -1L, 2L)
o6 <- td_norm_cens(x6, mu6, sd6, lo = lo6, hi = hi6, status = st6)
l_int_tail <- stats::pnorm(10.0, lower.tail = FALSE, log.p = TRUE) +
  log1p(-exp(stats::pnorm(11.0, lower.tail = FALSE, log.p = TRUE) -
    stats::pnorm(10.0, lower.tail = FALSE, log.p = TRUE)))
r6 <- c(
  stats::dnorm(0.5, 0.2, 1.1, log = TRUE),
  stats::pnorm((2.0 - 0.3) / 0.8, lower.tail = FALSE, log.p = TRUE),
  stats::pnorm((-1.8 - 0.4) / 1.3, log.p = TRUE),
  log(stats::pnorm((1.2 - 0.1) / 1.2) - stats::pnorm((-0.5 - 0.1) / 1.2)),
  stats::pnorm(25.0, lower.tail = FALSE, log.p = TRUE),
  stats::pnorm(-25.0, log.p = TRUE),
  l_int_tail
)
cat(sprintf("6. td_norm_cens    max_rel = %.3e  dtype = %s\n",
  max(abs(as.numeric(o6) - r6) / pmax(abs(r6), 1e-12)), as.character(o6$dtype)))

# 7. mnorm_rows
set.seed(2026)
r_cnt <- 5L
m_dim <- 3L
x_mat <- matrix(stats::rnorm(r_cnt * m_dim), nrow = r_cnt, ncol = m_dim)
x_mat[r_cnt, ] <- c(12.0, -10.0, 9.0)
mu_vec <- c(0.5, -0.3, 1.2)
a0 <- matrix(c(1.3, 0.4, -0.2, 0.0, 0.9, 0.5, 0.0, 0.0, 1.1), nrow = m_dim, ncol = m_dim, byrow = FALSE)
sigma0 <- a0 %*% t(a0)
o7s <- td_mnorm_rows(x_mat, mu_vec, a0)
r7s <- vapply(seq_len(r_cnt), function(i) as.numeric(RTMB::dmvnorm(x_mat[i, ], mu_vec, sigma0, log = TRUE)), numeric(1))
mu_mat <- matrix(stats::rnorm(r_cnt * m_dim), nrow = r_cnt, ncol = m_dim)
chol_arr <- array(0, dim = c(r_cnt, m_dim, m_dim))
r7b <- numeric(r_cnt)
for (i in seq_len(r_cnt)) {
  raw_i <- matrix(stats::rnorm(m_dim * m_dim), m_dim, m_dim)
  sig_i <- crossprod(raw_i) + diag(m_dim) * 0.6
  chol_arr[i, , ] <- t(chol(sig_i))
  r7b[i] <- as.numeric(RTMB::dmvnorm(x_mat[i, ], mu_mat[i, ], sig_i, log = TRUE))
}
o7b <- td_mnorm_rows(x_mat, mu_mat, chol_arr)
cat(sprintf("7a. td_mnorm_rows(shared)  max_rel = %.3e  dtype = %s\n",
  max(abs(as.numeric(o7s) - r7s) / pmax(abs(r7s), 1e-12)), as.character(o7s$dtype)))
cat(sprintf("7b. td_mnorm_rows(batched) max_rel = %.3e  dtype = %s\n\n",
  max(abs(as.numeric(o7b) - r7b) / pmax(abs(r7b), 1e-12)), as.character(o7b$dtype)))

cat("=== T3a-D2: 1st & 2nd autograd vs central FD ===\n")
measure_ag <- function(label, fn_scalar, theta0, h1 = 1e-5, h2 = 1e-5) {
  th <- torch::torch_tensor(theta0, dtype = dt, requires_grad = TRUE)
  val <- fn_scalar(th)
  g1_t <- torch::autograd_grad(val, th, create_graph = TRUE)[[1L]]
  g1 <- as.numeric(g1_t)
  p <- length(theta0)
  h_ag <- matrix(0, p, p)
  for (i in seq_len(p)) {
    h_ag[i, ] <- as.numeric(torch::autograd_grad(g1_t[i], th, retain_graph = TRUE)[[1L]])
  }
  eval_val <- function(v) torch::with_no_grad(as.numeric(fn_scalar(torch::torch_tensor(v, dtype = dt)$clone())))
  eval_g1 <- function(v) {
    vt <- torch::torch_tensor(v, dtype = dt, requires_grad = TRUE)
    as.numeric(torch::autograd_grad(fn_scalar(vt), vt)[[1L]])
  }
  g1_fd <- numeric(p)
  h_fd <- matrix(0, p, p)
  for (i in seq_len(p)) {
    ep <- theta0
    em <- theta0
    ep[i] <- ep[i] + h1
    em[i] <- em[i] - h1
    g1_fd[i] <- (eval_val(ep) - eval_val(em)) / (2 * h1)
    ep2 <- theta0
    em2 <- theta0
    ep2[i] <- ep2[i] + h2
    em2[i] <- em2[i] - h2
    h_fd[, i] <- (eval_g1(ep2) - eval_g1(em2)) / (2 * h2)
  }
  rel_g1 <- max(abs(g1 - g1_fd) / pmax(abs(g1_fd), 1e-12))
  nz <- (abs(h_ag) > 1e-10) | (abs(h_fd) > 1e-10)
  rel_h <- if (any(nz)) max(abs(h_ag[nz] - h_fd[nz]) / pmax(abs(h_fd[nz]), 1e-12)) else 0
  cat(sprintf("%-30s rel_g1 = %.3e  rel_h = %.3e\n", label, rel_g1, rel_h))
}

measure_ag("1a. probit normal", function(e) td_bern_probit(c(0, 1, 1, 0), e)$sum(), c(-2.2, -0.5, 0.7, 2.4))
measure_ag("1b. probit tail (-30)", function(e) td_bern_probit(1, e)$sum(), c(-30.0), h1 = 1e-5, h2 = 1e-4)
measure_ag("1c. probit tail (+30)", function(e) td_bern_probit(0, e)$sum(), c(30.0), h1 = 1e-5, h2 = 1e-4)
measure_ag("2a. cloglog normal", function(e) td_bern_cloglog(c(0, 1, 0, 1), e)$sum(), c(-2.5, -0.3665, 0.4, 2.0))
measure_ag("2b. cloglog left (-12)", function(e) td_bern_cloglog(1, e)$sum(), c(-12.0), h1 = 1e-5, h2 = 2e-4)
measure_ag("2c. cloglog boundary (-9)", function(e) td_bern_cloglog(1, e)$sum(), c(-9.0), h1 = 1e-5, h2 = 1e-4)
measure_ag("2d. cloglog right (+3)", function(e) td_bern_cloglog(0, e)$sum(), c(3.0))
measure_ag("3a. pois_log normal", function(l) td_pois_log(c(0, 1, 5, 12), l)$sum(), c(-1.5, 0.2, 1.4, 2.3))
measure_ag("3b. pois_log tail (-30)", function(l) td_pois_log(0, l)$sum(), c(-30.0))
measure_ag("3c. pois_log tail (+4)", function(l) td_pois_log(3, l)$sum(), c(4.0))
measure_ag("4a. nbinom_log normal", function(th) td_nbinom_log(c(0, 2, 7), th[1:3], th[4:6])$sum(), c(-0.8, 1.1, 2.2, -0.5, 0.4, 1.5))
measure_ag("4b. nbinom_log tail (6,2.5)", function(th) td_nbinom_log(5, th[1L], th[2L])$sum(), c(6.0, 2.5))
measure_ag("5a. norm_trunc mixed", function(th) td_norm_trunc(c(0.4, 1.2, -0.8, 0.3), th[1L], torch::torch_exp(th[2L]), c(-Inf, 0.0, -Inf, -1.0), c(Inf, Inf, 0.0, 2.0))$sum(), c(0.25, log(1.3)))
measure_ag("5b. norm_trunc [-11,-10]", function(th) td_norm_trunc(-10.4, th[1L], torch::torch_exp(th[2L]), -11.0, -10.0)$sum(), c(0.1, log(1.0)), h1 = 1e-5, h2 = 1e-4)
measure_ag("5c. norm_trunc [10,11]", function(th) td_norm_trunc(10.4, th[1L], torch::torch_exp(th[2L]), 10.0, 11.0)$sum(), c(0.1, log(1.0)), h1 = 1e-5, h2 = 1e-4)
measure_ag("6a. norm_cens mixed NA", function(th) td_norm_cens(c(0.5, NA_real_, NA_real_, NA_real_), th[1L], torch::torch_exp(th[2L]), c(-Inf, 2.0, -Inf, -0.5), c(Inf, Inf, -1.8, 1.2), c(0L, 1L, -1L, 2L))$sum(), c(0.3, log(1.1)))
measure_ag("6b. norm_cens tail", function(th) td_norm_cens(c(25.0, -25.0, NA_real_), th[1L], torch::torch_exp(th[2L]), c(-Inf, -Inf, 10.0), c(Inf, Inf, 11.0), c(1L, -1L, 2L))$sum(), c(0.05, log(1.0)), h1 = 1e-5, h2 = 1e-4)
x_2d <- matrix(c(-0.6, 1.1, 0.8, -0.9, 2.1, 0.3), nrow = 3L, ncol = 2L, byrow = TRUE)
measure_ag("7a. mnorm_rows shared", function(th) {
  z0 <- td_scalar(0)
  l <- torch::torch_stack(list(torch::torch_stack(list(torch::torch_exp(th[3L]), z0)), torch::torch_stack(list(th[4L], torch::torch_exp(th[5L])))), dim = 1L)
  td_mnorm_rows(x_2d, th[1:2], l)$sum()
}, c(0.2, -0.4, log(1.2), 0.35, log(0.8)))
measure_ag("7b. mnorm_rows batched", function(th) {
  z0 <- td_scalar(0)
  l1 <- torch::torch_stack(list(torch::torch_stack(list(torch::torch_exp(th[5L]), z0)), torch::torch_stack(list(th[6L], torch::torch_exp(th[7L])))), dim = 1L)
  l2 <- torch::torch_stack(list(torch::torch_stack(list(torch::torch_exp(th[8L]), z0)), torch::torch_stack(list(th[9L], torch::torch_exp(th[10L])))), dim = 1L)
  td_mnorm_rows(x_2d[1:2, , drop = FALSE], th[1:4]$view(c(2L, 2L)), torch::torch_stack(list(l1, l2), dim = 1L))$sum()
}, c(0.1, -0.2, 0.4, 0.3, log(1.1), 0.25, log(0.9), log(0.8), -0.3, log(1.3)))
