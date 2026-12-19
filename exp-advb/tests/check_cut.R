# 切斷（cut）的兩步擬合，對現有套件 jaba_torch_cut(method = "ml")
# 用法（在 exp-advb 資料夾）：Rscript tests/check_cut.R [lumos library] [jaba.torch library]
a <- commandArgs(TRUE)
.libPaths(c(if (length(a) >= 1L) a[1] else Sys.getenv("ADVB_LIB"), if (length(a) >= 2L) a[2] else Sys.getenv("ADVB_REF_LIB"), .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
for (f in c("engine", "psi", "post", "tape", "cpp", "flow", "gen", "cut")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
set.seed(902)
S <- 40L
N <- S * 10L
J <- 5L
sch <- rep(seq_len(S), each = 10L)
th <- rnorm(N, rnorm(S, 0, 0.6)[sch], 1)
g <- expand.grid(person = seq_len(N), item = seq_len(J))
dat <- list(y = rbinom(nrow(g), 1L, plogis(th[g$person] - seq(-1, 1, length.out = J)[g$item])), person = g$person, item = g$item, sch = sch, S = S, N = N, J = J)
m <- jaba({
  b ~ normal(0, 3, dim = J) |> cut(se = "corrected")
  sd_s ~ pc_sd(2, 0.01)
  school ~ normal(0, sd_s, dim = S) |> laplace()
  theta ~ normal(school[sch], 1, dim = N) |> integrate(points = 11)
  y ~ bernoulli(logit = theta[person] - b[item])
})
inits <- list(b = rep(0, J), sd_s = 0.5)
t0 <- proc.time()[[3]]
ref <- suppressWarnings(fit(m, dat, method = "ml", inits = inits))
t1 <- proc.time()[[3]]
new <- advb_cut(m, dat, inits = inits)
t2 <- proc.time()[[3]]
th2 <- setdiff(names(new$par), new$stage2$spec$psi)
est <- unlist(lapply(th2, \(nm) as.numeric(new$par[[nm]])))
k <- length(est)
se_ref <- sqrt(diag(ref$vcov))
ok("cut values of the first step equal the existing package", max(abs(unlist(new$cut_values) - unlist(ref$modular$psi_hat))) < 1e-4,
  sprintf("max diff %.2e", max(abs(unlist(new$cut_values) - unlist(ref$modular$psi_hat)))))
ok("second step estimates equal the existing package", max(abs(est - coef(ref)[seq_len(k)]) / se_ref[seq_len(k)]) < 0.01,
  sprintf("estimates %s against %s | max diff %.5f SE", paste(round(est, 4), collapse = " "), paste(round(coef(ref)[seq_len(k)], 4), collapse = " "), max(abs(est - coef(ref)[seq_len(k)]) / se_ref[seq_len(k)])))
nv <- sqrt(diag(new$vcov_naive))[seq_len(k)]
nv_ref <- sqrt(diag(ref$modular$cov_naive))[seq_len(k)]
ok("naive standard errors equal the existing package", max(abs(nv / nv_ref - 1)) < 1e-2, sprintf("%s against %s", paste(round(nv, 4), collapse = " "), paste(round(nv_ref, 4), collapse = " ")))
ok("corrected standard errors equal the existing package (within 2%)", max(abs(new$se[seq_len(k)] / se_ref[seq_len(k)] - 1)) < 0.02,
  sprintf("%s against %s | %.1f s against %.1f s", paste(round(new$se[seq_len(k)], 4), collapse = " "), paste(round(se_ref[seq_len(k)], 4), collapse = " "), t2 - t1, t1 - t0))
