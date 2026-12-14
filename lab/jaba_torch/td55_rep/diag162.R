suppressMessages(library(jaba.torch)); ns <- asNamespace("jaba.torch")
torch::torch_set_num_threads(1L); set.seed(1302)
N <- 80L; J <- 6L; g <- expand.grid(p = seq_len(N), i = seq_len(J)); th <- rnorm(N); b_true <- seq(-1.2, 1.2, length.out = J)
y <- rbinom(nrow(g), 1L, plogis(th[g$p] - b_true[g$i])); dat <- list(y = y, p = g$p, i = g$i, N = N, J = J)
m <- jaba({ b ~ normal(0, 3, dim = J); sig ~ pc_sd(2, 0.01); theta ~ normal(0, sig, dim = N) |> integrate(points = 11); y ~ bernoulli(logit = theta[p] - b[i]) })
fm <- jaba_fit(m, dat, method = "ml"); fg <- jaba_fit(m, dat, method = "gva", points = 11L)
print(rbind(ml = fm$par, gva = fg$par)); print(rbind(ml = sqrt(diag(fm$vcov)), gva = sqrt(diag(fg$vcov))))
uml <- ns$torch_fit_unit_ll_fn(fm, points = 7L); ugv <- ns$torch_fit_unit_ll_fn(fg, points = 7L)
a1 <- as.numeric(uml(ns$tt(fm$par))); a2 <- as.numeric(ugv(ns$tt(fm$par))); a3 <- as.numeric(ugv(ns$tt(fg$par)))
cat("same par, ml-fn vs gva-fn max diff:", max(abs(a1 - a2)), "\n")
cat("ml par vs gva par (gva fn) max diff:", max(abs(a2 - a3)), "\n")
llm <- jaba_log_lik(fm, S = 60L, seed = 42L); llg <- jaba_log_lik(fg, S = 40L, seed = 42L)
cat("test stat:", max(abs(colMeans(llg) - colMeans(llm))), "\n")
llm2 <- jaba_log_lik(fm, S = 2000L, seed = 1L); llg2 <- jaba_log_lik(fg, S = 2000L, seed = 1L)
cat("S=2000 stat:", max(abs(colMeans(llg2) - colMeans(llm2))), " ml S60 vs S2000:", max(abs(colMeans(llm)-colMeans(llm2))), " gva S40 vs 2000:", max(abs(colMeans(llg)-colMeans(llg2))), "\n")
# 參照：精確的逐人邊際概似（1 維，用 R 的 integrate）
ref_ll <- function(par) { b <- par[1:6]; sg <- exp(par[7]); sapply(seq_len(N), function(pp) { rr <- g$p == pp; yy <- y[rr]; ii <- g$i[rr]
  log(integrate(function(t) sapply(t, function(tt) exp(sum(dbinom(yy, 1, plogis(tt - b[ii]), log = TRUE)))) * dnorm(t, 0, sg), -Inf, Inf, rel.tol = 1e-10)$value) }) }
dr <- torch_draws(fm, S = 5L, seed = 7L, format = "matrix")
for (s in 1:5) { p <- as.numeric(dr[s, ]); r <- ref_ll(p)
  cat(sprintf("draw %d: ml-fn err %.4f  gva-fn(7) err %.4f  gva-fn(11) err %.4f\n", s, max(abs(as.numeric(uml(ns$tt(p))) - r)), max(abs(as.numeric(ugv(ns$tt(p))) - r)),
    max(abs(as.numeric(ns$torch_fit_unit_ll_fn(fg, points = 11L)(ns$tt(p))) - r)))) }
r0 <- ref_ll(fm$par); cat("at ml par: ml-fn", max(abs(a1 - r0)), " gva-fn", max(abs(a2 - r0)), "\n")
