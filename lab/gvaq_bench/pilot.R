# pilot.R：純 torch GVAQ 前導。C1（梯度、Hessian）、C2（GH 點數），以及 K 2、K 4 各一份資料的時間
suppressMessages(library(torch))
torch_set_num_threads(1L)
source("../gvaq_torch/proto.R")
source("mgrm_dsl.R")

design <- design_v3()

# ---- C1：小資料上梯度與箭頭形 Hessian 對中央差分 ----
tr <- make_truth(2, "high", 4)
dat_s <- gen_data(tr, 30, seed = 1)
va <- make_torch_va(dat_s, "gvaq")
set.seed(2)
x <- start_x(dat_s) + rnorm(length(start_x(dat_s)), 0, .1)
n_psi <- va$n_psi
n_phi <- va$n_phi
N <- va$N
split_x <- function(x) list(psi = x[1:n_psi], Phi = t(matrix(x[-(1:n_psi)], n_phi, N)))
f_of <- function(x) {
  s <- split_x(x)
  arrow_derivs(va, s$psi, s$Phi, hessian = FALSE)$f
}
g_of <- function(x) {
  s <- split_x(x)
  d <- arrow_derivs(va, s$psi, s$Phi, hessian = FALSE)
  c(d$g_psi, as.vector(t(d$g_Phi)))
}
s <- split_x(x)
d <- arrow_derivs(va, s$psi, s$Phi)
g_ad <- c(d$g_psi, as.vector(t(d$g_Phi)))
h <- 1e-5
g_fd <- vapply(seq_along(x), \(k) {
  e <- replace(numeric(length(x)), k, h)
  (f_of(x + e) - f_of(x - e)) / (2 * h)
}, numeric(1))
c1_grad <- max(abs(g_ad - g_fd) / pmax(1, abs(g_fd)))
H_fd <- vapply(seq_along(x), \(k) {
  e <- replace(numeric(length(x)), k, h)
  (g_of(x + e) - g_of(x - e)) / (2 * h)
}, numeric(length(x)))
H_fd <- (H_fd + t(H_fd)) / 2
phi_pos <- function(i) n_psi + (i - 1) * n_phi + seq_len(n_phi)
err_A <- max(abs(d$A - H_fd[1:n_psi, 1:n_psi]))
err_C <- max(vapply(seq_len(N), \(i) max(abs(d$C[i, , ] - H_fd[phi_pos(i), 1:n_psi])), numeric(1)))
err_D <- max(vapply(seq_len(N), \(i) max(abs(d$D[i, , ] - H_fd[phi_pos(i), phi_pos(i)])), numeric(1)))
off_blocks <- H_fd[-(1:n_psi), -(1:n_psi)]
for (i in seq_len(N)) off_blocks[phi_pos(i) - n_psi, phi_pos(i) - n_psi] <- 0
cat(sprintf("C1 grad max rel diff %.2e | Hessian A %.2e  C %.2e  D %.2e | person-person off blocks %.2e\n",
            c1_grad, err_A, err_C, err_D, max(abs(off_blocks))))

# ---- 一份完整資料：時間、收斂、C2 ----
run_one <- function(cell) {
  cond <- design[cell, ]
  tr <- make_truth(cond$K, cond$rho, cond$cell)
  dat <- gen_data(tr, cond$N, seed = 20261209 + 1000 * cell + 1)
  fit <- fit_torch_va(dat, "gvaq", start_x(dat))
  ok <- fit$maxgrad < 1e-3 && isTRUE(fit$min_eig > 1e-8 * fit$max_eig)
  # C2：同一個收斂點，換成 41 點 GH 重算 ELBO
  va15 <- make_torch_va(dat, "gvaq")
  gh_keep <- gh
  gh <<- statmod::gauss.quad.prob(41, dist = "normal")
  va41 <- make_torch_va(dat, "gvaq")
  gh <<- gh_keep
  x_hat <- fit$x_hat
  f15 <- arrow_derivs(va15, x_hat$psi, x_hat$Phi, hessian = FALSE)$f
  f41 <- arrow_derivs(va41, x_hat$psi, x_hat$Phi, hessian = FALSE)$f
  cat(sprintf("cell %d (K %d, N %d, %s): ok %s, iter %d, maxgrad %.1e, %.1f s | MAB %.4f | median SE %.3f | C2 rel diff %.2e\n",
              cell, cond$K, cond$N, cond$rho, ok, fit$iter, fit$maxgrad, fit$seconds,
              mean(abs(fit$a - tr$a)), median(fit$se_a), abs(f15 - f41) / abs(f41)))
}
args <- commandArgs(trailingOnly = TRUE)
cells <- if (length(args) >= 1) as.integer(strsplit(args[1], ",")[[1]]) else c(4L, 1L)
for (cell in cells) run_one(cell)
