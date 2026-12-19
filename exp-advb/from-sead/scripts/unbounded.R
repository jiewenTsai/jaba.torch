# 2026-12-18：固定節點、自由尺度的重要性加權目標有沒有上界。單一單位，10 題二元，theta ~ N(0, 1)
set.seed(1)
b <- seq(-1.5, 1.5, length.out = 10)
y <- rbinom(10, 1, plogis(0.4 - b))
logp <- function(th) vapply(th, \(t) sum(dbinom(y, 1, plogis(t - b), log = TRUE)) + dnorm(t, log = TRUE), 0)
mode <- optimize(\(t) -logp(t), c(-5, 5), tol = 1e-12)$minimum
exact <- log(integrate(\(t) exp(logp(t)), -Inf, Inf, rel.tol = 1e-12)$value)
lse <- function(v) max(v) + log(sum(exp(v - max(v))))
# 一組固定節點（7 點，含 0），權重除以標準常態密度
z <- seq(-3, 3, length.out = 7)
lw <- log(dnorm(z) / sum(dnorm(z))) - dnorm(z, log = TRUE)
one_set <- function(s) lse(lw + log(s) + logp(mode + s * z))
# 許多組固定抽樣共用同一個尺度，每組各取 log 再平均（Domke 與 Sheldon 2018 的做法），每組 7 個
zz <- matrix(rnorm(2000 * 7), 2000)
many_sets <- function(s) mean(apply(zz, 1, \(r) lse(-log(7) + log(s) + logp(mode + s * r) - dnorm(r, log = TRUE))))
# ELBO：同一組節點
elbo <- function(s) sum(exp(log(dnorm(z) / sum(dnorm(z)))) * (logp(mode + s * z) + log(s) - dnorm(z, log = TRUE)))
sig <- c(0.3, 0.6, 1, 3, 10, 100, 1e4, 1e6)
out <- data.frame(sigma = sig, one_set = sapply(sig, one_set), minus_log_sigma = sapply(sig, one_set) - log(sig),
  many_sets = sapply(sig, many_sets), elbo = sapply(sig, elbo))
cat(sprintf("exact log marginal %.4f | mode %.4f\n", exact, mode))
print(out, digits = 6, row.names = FALSE)
