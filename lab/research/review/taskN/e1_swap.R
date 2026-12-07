# 任務 N 第 1 點：E1 歸因。同一份 TPPCM 400 × 10，在 a5f2cd6（snap）或分叉版（fork）上：
#   1. jaba_elgm(k = 1, louis) 找眾數（和 k = 3 同一個 outer_mode），記 nlminb 結果
#   2. 在三個眾數（a5f2cd6 參考、分叉版 louis、torch c1，皆取自已存的 rds）上算
#      固定格點 fn、gr（找眾數用的目標）與重新放點的 fn（格點節點用的目標），順序 A B C A B C 看歷史依賴
#   3. 每個點的 |g|max 與 Newton decrement（Hessian 用 gr 的差分）
#   4. 從本版自己的眾數再跑一次 nlminb（rel.tol 1e-12），看會不會再移動
# 用法：Rscript e1_swap.R snap|fork
ver <- commandArgs(TRUE)[1]
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
src <- if (ver == "snap") file.path(root, "checks/golden/jaba_a5f2cd6") else root
suppressMessages(pkgload::load_all(src, quiet = TRUE))
tppcm <- function(n_person, n_item) {
  set.seed(2026)
  n_step <- 3
  log_a0 <- matrix(rnorm(n_item * n_step, 0, 0.3), n_item, n_step)
  b0 <- matrix(rnorm(n_item * n_step, rep(c(-1, 0, 1), each = n_item), 0.5), n_item, n_step)
  theta0 <- rnorm(n_person)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  y <- integer(length(person))
  for (r in seq_along(y)) {
    eta <- exp(log_a0[item[r], ]) * (theta0[person[r]] - b0[item[r], ])
    logit <- c(0, cumsum(eta))
    y[r] <- sample.int(n_step + 1, 1, prob = exp(logit - max(logit)))
  }
  dat <- list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
  m <- jaba_model({
    mu_a ~ normal(0, 1)
    sigma_a ~ half_normal(1)
    mu_b ~ normal(0, 3, dim = 3)
    sigma_b ~ half_normal(2)
    log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
    b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
    y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]))
  })
  jaba(m, data = dat, bayes = TRUE)
}
modes <- list(
  ref = readRDS(file.path(root, "lab/research/review/prepG/elgm_ref/tppcm400_louis.rds"))$mode,
  fork = readRDS(file.path(root, "lab/jaba_torch/t2a1_louis_c1.rds"))$mode,
  torch = readRDS(file.path(root, "lab/jaba_torch/t2a1_torch_c1.rds"))$mode
)
t0 <- proc.time()[["elapsed"]]
model <- tppcm(400, 10)
set.seed(11)
f <- suppressWarnings(jaba_elgm(model, k = 1, control = list(laplace_engine = "louis"), check_draws = 10))
sec_k1 <- proc.time()[["elapsed"]] - t0
cat(ver, "k1 done", sec_k1, "s; is_louis", is_louis(f$model$obj), "conv", f$convergence, "\n")
tr <- outer_transform(f$model$lower, f$model$upper)
p_fix <- outer_ff(f$model, recentre = FALSE)$ff
p_rc <- outer_ff(f$model)$ff
modes$own <- f$mode
pts <- lapply(modes, \(x) tr$to_u(unname(x)))
ev <- list()
for (rep in 1:2) for (nm in c("ref", "fork", "torch", "own")) {
  u <- pts[[nm]]
  g <- p_fix$gr(u)
  ev[[length(ev) + 1]] <- data.frame(rep = rep, point = nm, fn_fix = p_fix$fn(u), fn_rc = p_rc$fn(u),
    gmax = max(abs(g)))
}
ev <- do.call(rbind, ev)
nd <- sapply(c("ref", "fork", "torch", "own"), \(nm) {
  u <- pts[[nm]]
  g <- p_fix$gr(u)
  h <- scaled_hessian(p_fix$gr, u)
  as.numeric(sqrt(abs(sum(g * solve(h, g)))))
})
opt2 <- stats::nlminb(pts$own, \(u) p_fix$fn(u), \(u) p_fix$gr(u), control = list(rel.tol = 1e-12, eval.max = 400,
  iter.max = 300))
res <- list(ver = ver, sec_k1 = sec_k1, conv = f$convergence, own_mode = f$mode, ev = ev, nd = nd,
  checks = f$checks[c("max_grad", "newton_decrement")], opt2 = opt2[c("par", "objective", "convergence", "message",
  "iterations")], opt2_shift = max(abs(opt2$par - pts$own)), pts = pts)
saveRDS(res, sprintf("e1_swap_%s.rds", ver))
options(digits = 15)
print(ev)
print(nd)
cat("opt2:", opt2$message, "conv", opt2$convergence, "iters", opt2$iterations, "shift", res$opt2_shift,
  "obj", format(opt2$objective, digits = 16), "\n")
cat("own mode:\n"); print(f$mode, digits = 15)
