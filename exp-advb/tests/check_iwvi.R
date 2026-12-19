# IWVI（學的 embedding 配 K 大於 1）加一步到 MLE，經過流程層
# 用法：Rscript tests/check_iwvi.R [lumos library]
a <- commandArgs(TRUE)
if (length(a)) .libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, detail = "") cat(sprintf("%s %s | %s\n", if (isTRUE(cond)) "PASS" else "FAIL", name, detail))
set.seed(11)
n <- 600L
d <- 2L
j <- 8L
dim_of <- rep(1:2, each = 4L)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 1.8)), 2, rnorm(j)))), n)
load <- outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k))
gen <- nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(j))
  self$b <- nn_parameter(torch_zeros(j))
  self$load <- nn_buffer(advb_t(load))
}, log_joint = function(u, dat) {
  eta <- torch_matmul(u, self$load$t()) * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
})
ref <- gen |> advb_setup(d = d, points = 15L) |> advb_fit(list(y = y), se = TRUE)
dist <- function(f) max(abs(advb_pack(f$par) - advb_pack(ref$par)) / ref$se)
t0 <- proc.time()[[3]]
f1 <- gen |> advb_setup(embedding = "learned", objective = "iwae", d = d, K = 16L, iwvi = list(batch = 200L, steps = 600L)) |> advb_fit(list(y = y))
t1 <- proc.time()[[3]] - t0
r <- f1$records$iwvi
ok("IWVI with one step: estimates within 0.1 SE of the 15 point grid, standard errors within 5%", dist(f1) < 0.1 && max(abs(f1$se / ref$se - 1)) < 0.05,
  sprintf("max diff %.4f SE | se max rel diff %.4f | objective %.4f against %.4f | %.1f s | backend %s", dist(f1), max(abs(f1$se / ref$se - 1)), f1$value, ref$value, t1, f1$backend))
ok("the record says how far the step moved and how far it would still move", identical(f1$records$se_kind, "one step to the MLE") && r$left < 0.05 && length(r$moved) == r$newton_steps && identical(r$nodes, "grid"),
  sprintf("moved %s SE | left %.4f SE | %d Newton steps | K %d, batch %d, %d steps", paste(sprintf("%.3f", r$moved), collapse = ", "), r$left, r$newton_steps, r$K, r$batch, r$steps))
f2 <- gen |> advb_setup(embedding = "learned", objective = "iwae", d = d, K = 16L, refine = "none", iwvi = list(batch = 200L, steps = 600L)) |> advb_fit(list(y = y))
ok("refine = \"none\": no covariance, and the estimate is the one the step started from", is.null(f2$vcov) && is.na(f2$value) && abs(dist(f2) - max(abs(advb_pack(f2$par) - advb_pack(ref$par)) / ref$se)) < 1e-12 && dist(f2) > dist(f1),
  sprintf("IWVI alone %.4f SE from the grid, with the step %.4f SE", dist(f2), dist(f1)))
f3 <- gen |> advb_setup(embedding = "learned", objective = "iwae", d = d, K = 16L, iwvi = list(batch = 200L, steps = 600L)) |> advb_fit(list(y = y))
ok("the same seed gives the same result", max(abs(advb_pack(f3$par) - advb_pack(f1$par))) < 1e-10, sprintf("max diff %.1e", max(abs(advb_pack(f3$par) - advb_pack(f1$par)))))
f4 <- gen |> advb_setup(embedding = "learned", objective = "iwae", d = d, K = 16L, seed = 2L, iwvi = list(batch = 200L, steps = 600L)) |> advb_fit(list(y = y))
ok("another seed lands within 0.02 SE of the first", max(abs(advb_pack(f4$par) - advb_pack(f1$par)) / ref$se) < 0.02, sprintf("max diff %.4f SE", max(abs(advb_pack(f4$par) - advb_pack(f1$par)) / ref$se)))
# Newton 步的前提不成立（IWVI 離 MLE 很遠）：改用解的 MML 最佳化器接手（實驗記錄 TE313、TE315）
f5 <- gen |> advb_setup(embedding = "learned", objective = "iwae", d = d, K = 16L, iwvi = list(batch = 200L, steps = 4L, lr = 1)) |> advb_fit(list(y = y))
ok("IWVI far from the MLE: the MML optimiser takes over, says so, and lands on the grid fit", identical(f5$records$se_kind, "MML optimiser after IWVI") && is.character(f5$records$iwvi$fallback) &&
  dist(f5) < 0.01 && max(abs(f5$se / ref$se - 1)) < 0.01 && f5$convergence == 0L,
  sprintf("why: %s | %d evaluations | max diff %.4f SE | se max rel diff %.4f", f5$records$iwvi$fallback, f5$records$iwvi$fallback_evals, dist(f5), max(abs(f5$se / ref$se - 1))))
