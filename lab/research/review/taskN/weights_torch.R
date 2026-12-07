# 任務 S3：加權 ML 指定 torch 時，會不會默默用 TMB（weighted_ml 在 ml_one 裡排在 torch 檢查之前）
# c1 模式的 Laplace 層是區塊對角：不加權時 torch 應報錯。加權時若回數字，就是默默用了 TMB
suppressMessages(pkgload::load_all(".", quiet = TRUE))
source("tests/testthat/helper-torch.R")
dat <- c1_data(150)
m <- jaba(c1_model(), dat)
w <- rep(c(0.5, 1.5), length.out = 150)
one <- function(weights) tryCatch({
  f <- suppressWarnings(jaba_ml(m, weights = weights, control = list(laplace_engine = "torch")))
  list(engine = f$laplace_engine %||% "NULL", backend = f$model$obj$jaba_louis$backend %||% "none",
    torch_used = isTRUE(torch_state$used), nll = f$nll)
}, error = function(e) list(error = substr(conditionMessage(e), 1, 160)))
cat("unweighted:\n"); str(one(NULL))
cat("weighted:\n"); str(one(w))
