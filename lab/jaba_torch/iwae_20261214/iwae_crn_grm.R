# IWAE + 共同隨機數（CRN，固定抽樣）當積分器：GRM 概念驗證（exp/iwae，2026-12-14）
#
# 問題：把 θ 的積分換成重要性加權（IWAE）界，ε 抽一次後固定（共同隨機數），
#       目標就變成確定性函數，可以交給 L-BFGS。K 要多大，題目參數才對得上精確 ML？
# 參照：41 點固定 GH 的精確邊際 ML（1 維 θ，GH 在這裡近乎精確）。
# 變數：K ∈ {1（= ELBO）, 5, 20, 100}；K = 20 另跑 3 組 ε 看固定抽樣帶來的變異。
# 提議分布：每人一個 N(μ_i, σ_i²)，和 φ 一起最佳化（VAE 式，不攤銷）。

suppressMessages(library(torch))
torch_set_num_threads(4L)
dt <- torch_float64()

# ---- 資料（同 probe_20261214/grm_jaba_vs_luz.R）----
set.seed(2026)
N <- 1000L; J <- 10L; K <- 4L
a_true <- exp(rnorm(J, 0.2, 0.3))
c_true <- t(apply(matrix(rnorm(J * (K - 1), 0, 1.2), J), 1, sort))
theta  <- rnorm(N)
Y <- matrix(0L, N, J)
for (j in 1:J) {
  p_gt <- sapply(1:(K - 1), \(k) plogis(a_true[j] * theta - c_true[j, k]))
  Y[, j] <- 1L + rowSums(matrix(runif(N), N, K - 1) < p_gt)
}
y_t <- torch_tensor(Y, dtype = torch_long())

# ---- 題目參數（無約束）與 GRM 條件 log-lik ----
new_phi <- function() list(
  log_a = torch_zeros(J, dtype = dt, requires_grad = TRUE),
  c1    = torch_full(c(J, 1), -1, dtype = dt, requires_grad = TRUE),
  lgap  = torch_zeros(J, K - 2, dtype = dt, requires_grad = TRUE))
cuts_of <- function(phi) torch_cumsum(torch_cat(list(phi$c1, torch_exp(phi$lgap)), 2), 2)

# z: [N, S] 的 θ 值；回傳 log p(y_i | z_is, φ)，形狀 [N, S]
cond_ll <- function(phi, z) {
  S <- z$size(2)
  a <- torch_exp(phi$log_a); cc <- cuts_of(phi)
  eta  <- z$view(c(N, S, 1, 1)) * a$view(c(1, 1, J, 1))                 # [N,S,J,1]
  p_gt <- torch_sigmoid(eta - cc$view(c(1, 1, J, K - 1)))                # [N,S,J,K-1]
  cum  <- torch_cat(list(torch_ones(N, S, J, 1, dtype = dt), p_gt,
                         torch_zeros(N, S, J, 1, dtype = dt)), 4)         # [N,S,J,K+1]
  lo <- y_t$view(c(N, 1, J, 1))$expand(c(N, S, J, 1))
  p  <- cum$gather(4, lo) - cum$gather(4, lo + 1L)                       # P(y = k)
  p$clamp(min = 1e-300)$log()$squeeze(4)$sum(3)                          # [N,S]
}
log_std_normal <- function(z) -0.5 * z^2 - 0.5 * log(2 * pi)

# ---- 精確參照：41 點 GH ----
gauss_hermite <- function(n) {
  T <- matrix(0, n, n); b <- sqrt(seq_len(n - 1))
  T[cbind(1:(n - 1), 2:n)] <- b; T[cbind(2:n, 1:(n - 1))] <- b
  e <- eigen(T, symmetric = TRUE); list(x = e$values, w = e$vectors[1, ]^2)
}
gh <- gauss_hermite(41)
z_gh  <- torch_tensor(matrix(gh$x, N, 41, byrow = TRUE), dtype = dt)
lw_gh <- torch_tensor(log(gh$w), dtype = dt)
exact_ll <- function(phi) torch_sum(torch_logsumexp(cond_ll(phi, z_gh) + lw_gh, 2))

lbfgs_fit <- function(params, loss_fn, max_iter = 3000L) {
  opt <- optim_lbfgs(params, lr = 1, max_iter = max_iter, history_size = 20,
                     line_search_fn = "strong_wolfe",
                     tolerance_grad = 1e-7, tolerance_change = 1e-11)
  n_eval <- 0L
  t0 <- proc.time()[3]
  opt$step(function() { opt$zero_grad(); l <- loss_fn(); l$backward(); n_eval <<- n_eval + 1L; l })
  list(sec = unname(proc.time()[3] - t0), n_eval = n_eval)
}
phi_vals <- function(phi) list(a = as.numeric(torch_exp(phi$log_a)), cut = as.matrix(cuts_of(phi)))

phi_ex <- new_phi()
r_ex <- lbfgs_fit(phi_ex, \() -exact_ll(phi_ex))
ll_ex <- as.numeric(exact_ll(phi_ex)); ref <- phi_vals(phi_ex)
cat(sprintf("exact GH-41 ML: logLik %.4f  (%.2f s, %d evals)\n", ll_ex, r_ex$sec, r_ex$n_eval))

# ---- IWAE + 共同隨機數 ----
fit_iwae <- function(Kmc, seed) {
  torch_manual_seed(seed)
  eps <- torch_randn(N, Kmc, dtype = dt)                     # 共同隨機數：只抽這一次
  phi <- new_phi()
  mu  <- torch_zeros(N, 1, dtype = dt, requires_grad = TRUE)
  lsg <- torch_full(c(N, 1), log(0.5), dtype = dt, requires_grad = TRUE)
  bound <- function() {
    sg <- torch_exp(lsg); z <- mu + sg * eps                 # 重參數化
    log_q <- -0.5 * eps^2 - 0.5 * log(2 * pi) - lsg          # log N(z; μ, σ²)
    lw <- cond_ll(phi, z) + log_std_normal(z) - log_q        # [N, Kmc]
    torch_sum(torch_logsumexp(lw, 2) - log(Kmc))
  }
  r <- lbfgs_fit(c(phi, list(mu, lsg)), \() -bound())
  v <- phi_vals(phi)
  with_no_grad({ b <- as.numeric(bound()); ll <- as.numeric(exact_ll(phi)) })
  data.frame(K = Kmc, seed = seed, sec = r$sec, evals = r$n_eval,
             bound = b, exact_at_hat = ll,
             gap_ll = ll_ex - ll,                            # 精確 logLik 比 ML 低多少（≥ 0）
             bound_gap = ll - b,                             # 界與精確邊際的差
             max_da = max(abs(v$a - ref$a)), max_dcut = max(abs(v$cut - ref$cut)),
             mean_da = mean(v$a - ref$a))
}

grid <- rbind(data.frame(K = c(1, 5, 20, 100), seed = 1), data.frame(K = 20, seed = 2:3))
out <- do.call(rbind, lapply(seq_len(nrow(grid)), \(r) fit_iwae(grid$K[r], grid$seed[r])))
print(format(out, digits = 4), row.names = FALSE)
saveRDS(list(out = out, ll_ex = ll_ex, ref = ref), "iwae_crn_grm.rds")
