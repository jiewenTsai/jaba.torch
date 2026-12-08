# Phase 4 (PO) 驗證腳本（Mac mini 單執行緒）
# 驗證：K-PO-1 (無 KDE 膨脹), K-PO-2 (無聯合獨立偷渡), K-PO-3 (psi_tril 共變異),
#       K-PO-4 (負權重護欄), K-PO-5 (jaba_post 整合 g015, g023, sparse, include_latent=TRUE)

suppressMessages(pkgload::load_all(".", quiet = TRUE))
ns_fork <- environment(jaba)
source("checks/golden/tools/guard_jaba_ns.R")
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)

reg <- read.csv("checks/golden/registry.csv", stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))

build_golden <- function(id, bayes = TRUE) {
  rrow <- reg[reg$id == id, , drop = FALSE]
  cs <- read_case(file.path("checks/golden", rrow$path), id, ns_fork)
  a <- cs$args
  if (!is.null(cs$seed)) assign(".Random.seed", cs$seed, envir = globalenv())
  keep <- intersect(names(a), setdiff(build_formals, c("method", "control", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  b <- c(a[which(nms == "" | is.na(nms))], a[keep])
  b$method <- NULL
  b$control <- NULL
  if (bayes) b$bayes <- TRUE
  suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
}

rows <- list()

cat("=== 1. K-PO-1..K-PO-4 契約檢核 ===\n")
# K-PO-1: 離散 k = 5 GH 節點無 KDE 膨脹
torch::torch_manual_seed(101L)
gh <- elgm_gh(5L)
om_k5 <- jaba_outer_marginal(nodes = sqrt(2) * gh$x, weights = gh$w / sqrt(pi))
sd_ref <- as.numeric(om_k5$stddev$item())
sd_emp <- stats::sd(torch::as_array(om_k5$sample(4000L)))
rel_kpo1 <- abs(sd_emp - sd_ref) / sd_ref
cat(sprintf("K-PO-1 (k=5 discrete sample SD vs stddev): ref=%.6f emp=%.6f rel=%.3e | %s\n",
  sd_ref, sd_emp, rel_kpo1, if (rel_kpo1 <= 0.05) "PASS" else "FAIL"))
rows[[length(rows) + 1L]] <- data.frame(
  check = "K-PO-1_no_kde_inflation", metric = rel_kpo1, tol = 0.05,
  status = if (rel_kpo1 <= 0.05) "PASS" else "FAIL", stringsAsFactors = FALSE
)

# K-PO-2: d_phi > 1 log_prob 必須拒絕無 joint_log_prob_fn
post_2d <- jaba_posterior(
  phi_nodes = matrix(c(-1, 0, 1, 0.2, 0.5, 0.8), 3L, 2L),
  phi_weights = c(0.25, 0.5, 0.25),
  phi_names = c("mu", "tau")
)
err_kpo2 <- tryCatch(post_2d$log_prob(c(0, 0.5)), error = function(e) e)
ok_kpo2 <- inherits(err_kpo2, "error")
cat(sprintf("K-PO-2 (d_phi>1 joint log_prob guard): rejected=%s | %s\n",
  ok_kpo2, if (ok_kpo2) "PASS" else "FAIL"))
rows[[length(rows) + 1L]] <- data.frame(
  check = "K-PO-2_joint_log_prob_guard", metric = as.numeric(ok_kpo2), tol = 1,
  status = if (ok_kpo2) "PASS" else "FAIL", stringsAsFactors = FALSE
)

# K-PO-3: psi_tril 保留組內相關性
rho <- 0.7
l_mat <- matrix(c(1, rho, 0, sqrt(1 - rho^2)), 2L, 2L)
tril_arr <- aperm(array(l_mat, dim = c(2L, 2L, 1L)), c(3L, 1L, 2L))
post_cov <- jaba_posterior(
  phi_nodes = matrix(0, 1L, 1L), phi_weights = 1, phi_names = "mu",
  psi_names = "u",
  psi_locs = list(u = matrix(0, 2L, 1L)),
  psi_scales = list(u = matrix(1, 2L, 1L)),
  psi_tril = list(u = tril_arr),
  phi_scales = list(0.1)
)
torch::torch_manual_seed(202L)
z_draw <- torch::as_array(post_cov$sample(4000L))
cor_err <- abs(stats::cor(z_draw[, 2L], z_draw[, 3L]) - rho)
cat(sprintf("K-PO-3 (psi_tril cor=0.7): emp=%.4f err=%.3e | %s\n",
  stats::cor(z_draw[, 2L], z_draw[, 3L]), cor_err, if (cor_err <= 0.05) "PASS" else "FAIL"))
rows[[length(rows) + 1L]] <- data.frame(
  check = "K-PO-3_psi_tril_cov", metric = cor_err, tol = 0.05,
  status = if (cor_err <= 0.05) "PASS" else "FAIL", stringsAsFactors = FALSE
)

# K-PO-4: 負權重護欄
sm_neg <- jaba_signed_mixture(weights = c(0.6, 0.6, -0.2), locs = c(-0.8, 0.6, 1.8), scales = c(0.7, 0.8, 0.6))
err_kpo4 <- tryCatch(sm_neg$sample(50L), error = function(e) e)
ok_kpo4 <- inherits(err_kpo4, "error")
cat(sprintf("K-PO-4 (neg weight sample without sir_weights): rejected=%s | %s\n",
  ok_kpo4, if (ok_kpo4) "PASS" else "FAIL"))
rows[[length(rows) + 1L]] <- data.frame(
  check = "K-PO-4_neg_weight_guard", metric = as.numeric(ok_kpo4), tol = 1,
  status = if (ok_kpo4) "PASS" else "FAIL", stringsAsFactors = FALSE
)

cat("\n=== 2. K-PO-5 jaba_post() 整合真實 jaba_elgm() ===\n")
for (sp in list(
  list(id = "g015", k = 1L, bk = "torch_elgm"),
  list(id = "g023", k = 3L, bk = "torch_d1"),
  list(id = "g023", k = 3L, bk = "torch_elgm")
)) {
  m <- build_golden(sp$id, bayes = TRUE)
  fit <- suppressMessages(suppressWarnings(
    jaba_elgm(m, k = sp$k, control = list(laplace_engine = "torch", torch = list(elgm = identical(sp$bk, "torch_elgm"))))
  ))
  post <- jaba_post(fit)
  d_mean <- max(abs(as.numeric(post$mean) - fit$summary$mean))
  d_sd <- max(abs(as.numeric(post$stddev) - fit$summary$sd))
  # 註：k = 3 時 fit$summary 使用 aghq re-adapted 1D 邊際而 post 使用聯合格點動差
  tol_use <- if (sp$k == 1L) 1e-6 else 1e-2
  ok <- max(d_mean, d_sd) <= tol_use
  cat(sprintf("%s k=%d %-10s | d_mean=%.2e d_sd=%.2e | %s\n",
    sp$id, sp$k, sp$bk, d_mean, d_sd, if (ok) "PASS" else "FAIL"))
  rows[[length(rows) + 1L]] <- data.frame(
    check = sprintf("K-PO-5_%s_k%d_%s", sp$id, sp$k, sp$bk),
    metric = max(d_mean, d_sd), tol = tol_use,
    status = if (ok) "PASS" else "FAIL", stringsAsFactors = FALSE
  )
}

# 合成模式：k=1 include_latent=TRUE vs jaba_latent(q=1) + sparse grid
set.seed(303L)
n_g <- 20L
g_idx <- rep(seq_len(n_g), each = 4L)
y_n <- 1.0 + rnorm(n_g, 0, 0.7)[g_idx] + rnorm(length(g_idx), 0, 0.5)
m_ri <- jaba_model({
  mu ~ normal(0, 5)
  tau ~ half_normal(2)
  sigma ~ half_normal(2)
  u ~ laplace(normal(0, tau, dim = n_g))
  y ~ normal(mu + u[g], sigma)
})
dat_ri <- list(y = y_n, g = g_idx, n_g = n_g)
fit_tc_k1 <- suppressMessages(jaba_elgm(m_ri, dat_ri, k = 1L, control = list(laplace_engine = "torch")))
fit_tb_k1 <- suppressMessages(jaba_elgm(m_ri, dat_ri, k = 1L, control = list(laplace_engine = "tmb")))
post_lat <- jaba_post(fit_tc_k1, include_latent = TRUE)
lat_ref <- suppressMessages(jaba_latent(fit_tb_k1))
u_marg <- post_lat$marginal("u")
d_lat_m <- max(abs(as.numeric(u_marg$mean) - lat_ref$mean))
d_lat_sd <- max(abs(as.numeric(u_marg$stddev) - lat_ref$sd))
ok_lat <- max(d_lat_m, d_lat_sd) <= 1e-6
cat(sprintf("synth_ri k=1 include_latent=TRUE vs jaba_latent(q=1) | d_mean=%.2e d_sd=%.2e | %s\n",
  d_lat_m, d_lat_sd, if (ok_lat) "PASS" else "FAIL"))
rows[[length(rows) + 1L]] <- data.frame(
  check = "K-PO-5_include_latent", metric = max(d_lat_m, d_lat_sd), tol = 1e-6,
  status = if (ok_lat) "PASS" else "FAIL", stringsAsFactors = FALSE
)

fit_sp <- suppressMessages(jaba_elgm(m_ri, dat_ri, k = 2L, grid = "sparse", control = list(laplace_engine = "torch")))
post_sp <- jaba_post(fit_sp)
ok_sp <- all(is.finite(as.numeric(post_sp$mean))) && all(is.finite(as.numeric(post_sp$stddev)))
cat(sprintf("synth_ri sparse grid k=2 | finite=%s | %s\n", ok_sp, if (ok_sp) "PASS" else "FAIL"))
rows[[length(rows) + 1L]] <- data.frame(
  check = "K-PO-5_sparse_grid", metric = as.numeric(ok_sp), tol = 1,
  status = if (ok_sp) "PASS" else "FAIL", stringsAsFactors = FALSE
)

df <- do.call(rbind, rows)
write.csv(df, "lab/jaba_torch/po_verify_mac.csv", row.names = FALSE)
print(df)
if (any(df$status != "PASS")) stop("Phase 4 PO verification failed!")
