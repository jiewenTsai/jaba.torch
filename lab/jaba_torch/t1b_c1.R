# TD05 第 3 條（T1b 起點）：C1（每人一塊 Laplace）在 torch 原型上的時間與記憶體。
# 模式：題組 Rasch，θ 每人一維求積，題組效果 u[人, 題組] 放 laplace()，k = 2N。
# 用法：Rscript t1b_c1.R <arm: tmb|louis|torch|torch_auto> <N> <tag>
#   tmb：jaba 預設（auto，ψ 稀疏時走 TMB 稀疏 Laplace）
#   louis：control laplace_engine = "louis"（強制 jaba 的 RTMB louis）
#   torch：laplace_engine = "louis" 加 jt_install()（強制 torch 原型，稠密 k × k）
#   torch_auto：jt_install() 但 auto（驗證新加的門會交回 TMB）
args <- commandArgs(trailingOnly = TRUE)
arm <- args[1]
n_person <- as.integer(args[2])
tag <- args[3]
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
set.seed(2026)
n_item <- 10
tl_item <- rep(1:2, each = n_item / 2)
b0 <- rnorm(n_item)
theta0 <- rnorm(n_person)
u0 <- matrix(rnorm(n_person * 2, 0, 0.6), n_person, 2)
person <- rep(seq_len(n_person), times = n_item)
item <- rep(seq_len(n_item), each = n_person)
tl <- tl_item[item]
eta <- theta0[person] + u0[cbind(person, tl)] - b0[item]
y <- rbinom(length(eta), 1, plogis(eta))
dat <- list(y = y, person = person, item = item, tl = tl, n_person = n_person, n_item = n_item)
c1_model <- jaba_model({
  b ~ normal(0, 3, dim = n_item)
  sigma_u ~ half_normal(1)
  u ~ normal(0, sigma_u, dim = c(n_person, 2)) |> laplace()
  theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
  y ~ bernoulli(logit = theta[person] + u[person, tl] - b[item])
})
ctrl <- if (arm %in% c("louis", "torch")) list(laplace_engine = "louis") else list()
if (arm %in% c("torch", "torch_auto")) {
  jt$jt_install()
  options(jt.enable = TRUE, jt.chunks = 8L, jt.strict = TRUE)
}
out <- list(tag = tag, arm = arm, n = c(n_person, n_item), k = 2 * n_person)
reset_hwm()
t0 <- proc.time()[[3]]
fit <- tryCatch(jaba(c1_model, data = dat, method = "ml", control = ctrl), error = function(e) e)
out$sec_fit <- proc.time()[[3]] - t0
out$peak_fit_gb <- hwm_gb()
if (inherits(fit, "error")) {
  out$error <- conditionMessage(fit)
} else {
  out$nll <- fit$nll
  out$par <- coef(fit)
  out$convergence <- fit$convergence
  out$engine <- fit$laplace_engine
  out$backend <- fit$model$obj$jaba_louis$backend %||% NA
  if (arm %in% c("torch", "torch_auto") && length(jt$all_objs) > 0) {
    scal <- c("n_fn", "n_gr", "n_hess", "n_inner", "n_newton", "n_stall_stop", "sec_build", "sec_fn", "sec_gr")
    out$jt_objs <- do.call(rbind, lapply(jt$all_objs, \(o) unlist(mget(scal, envir = o$jt_stats))))
  }
}
cat(sprintf("%s: %s ML %.1f s, nll %s, peak %.2f GB, engine %s/%s\n", tag, arm, out$sec_fit,
  format(out$nll %||% NA, digits = 15), out$peak_fit_gb, out$engine %||% "-", out$backend %||% "-"))
str(out)
saveRDS(out, sprintf("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/c1_%s.rds", tag))
