# 任務 K：MixtureSameFamily 遇到負的混合權重（稀疏格點）會怎樣：分量不同時，和帶號加總的正確值比
library(torch)
f64 <- function(v) torch_tensor(v, dtype = torch_float64())
w <- c(0.6, 0.6, -0.2)
mu <- c(-1, 1, 0)
msf <- distr_mixture_same_family(distr_categorical(probs = f64(matrix(w, 1))), distr_normal(f64(matrix(mu, 1)), f64(matrix(1, 1, 3))))
x <- 0.5
cat(sprintf("signed-sum log density %.6f; MixtureSameFamily log_prob %.6f; logits %s\n",
  log(sum(w * dnorm(x, mu, 1))), as.numeric(msf$log_prob(f64(x))),
  paste(round(as.numeric(msf$mixture_distribution$logits), 4), collapse = " ")))
cat("sample():", tryCatch({msf$sample(3); "works"}, error = function(e) paste("error:", substr(conditionMessage(e), 1, 70))), "\n")
