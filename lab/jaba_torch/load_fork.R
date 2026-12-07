# 分叉版能不能載入：pkgload::load_all(<jaba.torch 根目錄>)，看命名空間、匯出、jaba() 跑一個小例子
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
t0 <- proc.time()[[3]]
res <- tryCatch(pkgload::load_all(root, quiet = TRUE), error = function(e) e)
if (inherits(res, "error")) {
  cat("load_all failed:", conditionMessage(res), "\n")
  quit(status = 1)
}
cat(sprintf("load_all ok in %.1f s; namespace %s; exports %d; jaba loaded as a namespace too: %s\n",
  proc.time()[[3]] - t0, environmentName(asNamespace("jaba.torch")), length(getNamespaceExports("jaba.torch")),
  "jaba" %in% loadedNamespaces()))
cat("internal functions the prototype needs:\n")
for (nm in c("eng_par_list", "sr_unit_info", "unit_quadrature", "eng_last_par", "eng_random_index",
  "eng_inner_hessian", "louis_dispatch", "eng_dense_block", "match_method")) {
  cat(sprintf("  %-18s %s\n", nm, exists(nm, envir = asNamespace("jaba.torch"), inherits = FALSE)))
}
m <- jaba_model({
  b ~ normal(0, 3, dim = n_item)
  theta ~ normal(0, 1, dim = n) |> quadrature(points = 10)
  y ~ bernoulli(logit = theta[person] - b[item])
})
set.seed(1)
n <- 200
n_item <- 5
person <- rep(seq_len(n), times = n_item)
item <- rep(seq_len(n_item), each = n)
y <- rbinom(n * n_item, 1, plogis(rnorm(n)[person] - (seq_len(n_item) - 3)[item] / 2))
fit <- jaba(m, data = list(y = y, person = person, item = item, n = n, n_item = n_item), method = "ml")
cat(sprintf("small Rasch ML: nll %.10f, convergence %d\n", fit$nll, fit$convergence))
