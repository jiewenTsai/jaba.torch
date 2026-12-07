# 任務 K：jaba 的後驗物件能不能繼承 R torch 0.17 的 Distribution（R6），能不能和 distr_mixture_same_family 組合，
# Laplace 常態的 rsample 能不能讓梯度穿過內層眾數（隱函數）
library(torch)
torch_set_num_threads(1)
f64 <- function(v, grad = FALSE) torch_tensor(v, dtype = torch_float64(), requires_grad = grad)
cat("exported: Distribution", "Distribution" %in% getNamespaceExports("torch"),
  " MixtureSameFamily", "MixtureSameFamily" %in% getNamespaceExports("torch"), "\n")

# ---- 1. 潛在變項的邊際：繼承 MixtureSameFamily，補 icdf、mean、variance ----
Base <- getFromNamespace("MixtureSameFamily", "torch")
LatentMarginal <- R6::R6Class("jaba_LatentMarginal", inherit = Base, lock_objects = FALSE,
  public = list(
    icdf = function(p, iters = 80) {
      # 逐元素二分法：括號取所有分量的 ±10 SD
      loc <- self$component_distribution$loc
      sc <- self$component_distribution$scale
      lo <- (loc - 10 * sc)$min(dim = -1)[[1]]
      hi <- (loc + 10 * sc)$max(dim = -1)[[1]]
      p <- p$expand_as(lo)
      for (i in seq_len(iters)) {
        mid <- (lo + hi) / 2
        go_up <- self$cdf(mid) < p
        lo <- torch_where(go_up, mid, lo)
        hi <- torch_where(go_up, hi, mid)
      }
      (lo + hi) / 2
    }
  ),
  active = list(
    mean = function() (self$mixture_distribution$probs * self$component_distribution$loc)$sum(-1),
    variance = function() {
      w <- self$mixture_distribution$probs
      m <- self$component_distribution$loc
      v <- self$component_distribution$scale^2
      (w * (v + m^2))$sum(-1) - self$mean^2
    },
    stddev = function() self$variance$sqrt()
  )
)
set.seed(1)
n_el <- 3
k <- 5
w <- c(0.1, 0.2, 0.4, 0.2, 0.1)
m <- matrix(rnorm(n_el * k), n_el)
s <- matrix(runif(n_el * k, 0.5, 1.5), n_el)
# 混合權重要展開成 [n_el, k]：只給 [k] 時 log_prob、cdf 靠廣播算得出來，但 sample() 的 gather 會報維度錯
# （R torch 的 MixtureSameFamily 沒有檢查批次形狀相符，PyTorch 有）
mix_bad <- LatentMarginal$new(distr_categorical(probs = f64(w)), distr_normal(f64(m), f64(s)))
cat("probs [k] only: sample() ->", tryCatch({mix_bad$sample(2); "works"}, error = function(e) "error (gather dimension)"), "\n")
mix <- LatentMarginal$new(distr_categorical(probs = f64(matrix(w, n_el, k, byrow = TRUE))), distr_normal(f64(m), f64(s)))
cat("class:", paste(class(mix), collapse = " "), "\n")
cat("batch_shape:", paste(mix$batch_shape, collapse = ","), " event_shape:", length(mix$event_shape), "\n")
x <- c(-0.3, 0.2, 1.1)
ref_d <- vapply(1:n_el, \(i) log(sum(w * dnorm(x[i], m[i, ], s[i, ]))), numeric(1))
ref_p <- vapply(1:n_el, \(i) sum(w * pnorm(x[i], m[i, ], s[i, ])), numeric(1))
ref_mean <- as.vector(m %*% w)
cat(sprintf("log_prob max err %.1e; cdf max err %.1e; mean err %.1e\n",
  max(abs(as.numeric(mix$log_prob(f64(x))) - ref_d)), max(abs(as.numeric(mix$cdf(f64(x))) - ref_p)),
  max(abs(as.numeric(mix$mean) - ref_mean))))
q <- mix$icdf(f64(0.975))
cat(sprintf("icdf round trip |cdf(icdf(0.975)) - 0.975| = %.1e\n", max(abs(as.numeric(mix$cdf(q)) - 0.975))))
dr <- mix$sample(20000)
cat("sample shape:", paste(dr$shape, collapse = " x "), "; requires_grad:", dr$requires_grad, "\n")
cat(sprintf("sample mean err / sd: %.3f\n", max(abs(as.numeric(dr$mean(1)) - ref_mean) / as.numeric(mix$stddev))))
r <- tryCatch(mix$rsample(10), error = function(e) conditionMessage(e))
cat("rsample of the mixture:", if (is.character(r)) substr(r, 1, 60) else "works", "\n")
# 負權重（稀疏格點）：Categorical 會怎樣
neg <- tryCatch({
  bad <- LatentMarginal$new(distr_categorical(probs = f64(matrix(c(0.6, 0.6, -0.2), 1))), distr_normal(f64(matrix(0, 1, 3)), f64(matrix(1, 1, 3))))
  paste("built; log_prob =", as.numeric(bad$log_prob(f64(0))))
}, error = function(e) paste("error:", substr(conditionMessage(e), 1, 60)))
cat("negative weights:", neg, "\n")

# ---- 2. 直接繼承 Distribution：Laplace 常態，rsample 穿過內層眾數 ----
# 玩具內層：每單位 i 一個 psi_i，log p(y_i, psi_i | phi) = y_i psi_i - exp(psi_i) - psi_i^2 / (2 phi^2)
# 眾數用 Newton（不記錄梯度）求，再做一步「帶梯度的 Newton」：在固定點上，這一步的一階導數就是隱函數導數
Dist <- getFromNamespace("Distribution", "torch")
LaplaceNormal <- R6::R6Class("jaba_LaplaceNormal", inherit = Dist, lock_objects = FALSE,
  public = list(
    y = NULL, phi = NULL, mode = NULL, prec = NULL,
    initialize = function(y, phi) {
      self$y <- y
      self$phi <- phi
      psi <- with_no_grad({
        p <- torch_zeros_like(y)
        for (it in 1:50) {
          g <- y - torch_exp(p) - p / phi^2
          h <- torch_exp(p) + 1 / phi^2
          p <- p + g / h
        }
        p
      })
      g <- y - torch_exp(psi) - psi / phi^2
      h <- torch_exp(psi) + 1 / phi^2
      self$mode <- psi + g / h
      self$prec <- torch_exp(self$mode) + 1 / phi^2
      super$initialize(batch_shape = y$shape, event_shape = NULL)
    },
    rsample = function(sample_shape = NULL) {
      eps <- torch_randn(c(sample_shape, self$batch_shape), dtype = torch_float64())
      self$mode + eps / self$prec$sqrt()
    },
    log_prob = function(value) distr_normal(self$mode, 1 / self$prec$sqrt())$log_prob(value)
  ),
  active = list(mean = function() self$mode, variance = function() 1 / self$prec)
)
LaplaceNormal$set("public", "has_rsample", TRUE, overwrite = TRUE)
y <- f64(c(0, 2, 5))
target <- function(phi_val, seed = 7) {
  phi <- f64(phi_val, grad = TRUE)
  ln <- LaplaceNormal$new(y, phi)
  torch_manual_seed(seed)
  val <- (ln$rsample(4000)^2)$mean()
  list(val = as.numeric(val), grad = as.numeric(autograd_grad(val, phi)[[1]]), obj = ln)
}
t0 <- target(1.3)
h <- 1e-5
fd <- (target(1.3 + h)$val - target(1.3 - h)$val) / (2 * h)
cat("LaplaceNormal class:", paste(class(t0$obj), collapse = " "), "; has_rsample:", t0$obj$has_rsample, "\n")
cat(sprintf("d E[psi^2] / d phi (same random numbers): autograd %.8f, finite difference %.8f, rel err %.1e\n",
  t0$grad, fd, abs(t0$grad - fd) / abs(fd)))
s0 <- with_no_grad(t0$obj$sample(5))
cat("sample() under no_grad: requires_grad =", s0$requires_grad, "\n")
# 組合：Laplace 常態當 MixtureSameFamily 的分量（batch 最後一維是分量數）
ln2 <- LaplaceNormal$new(f64(matrix(c(0, 2, 5, 1, 1, 1), 2, 3, byrow = TRUE)), f64(1.3))
comb <- tryCatch({
  msf <- distr_mixture_same_family(distr_categorical(probs = f64(matrix(c(0.3, 0.3, 0.4), 2, 3, byrow = TRUE))), ln2)
  sprintf("MixtureSameFamily(Categorical, jaba_LaplaceNormal) built; batch_shape %s; log_prob(0) = %s",
    paste(msf$batch_shape, collapse = ","), paste(round(as.numeric(msf$log_prob(f64(c(0, 0)))), 4), collapse = " "))
}, error = function(e) paste("error:", substr(conditionMessage(e), 1, 80)))
cat(comb, "\n")
