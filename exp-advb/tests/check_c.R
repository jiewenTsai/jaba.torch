# 模式 c（成長模式：隨機截距與斜率、時點效果）：產生器、對現有套件的目標函數、經流程層擬合
# 用法（在 exp-advb 資料夾）：BN=300 Rscript tests/check_c.R [lumos library] [jaba.torch library]
a <- commandArgs(TRUE)
.libPaths(c(if (length(a) >= 1L) a[1] else Sys.getenv("ADVB_LIB"), if (length(a) >= 2L) a[2] else Sys.getenv("ADVB_REF_LIB"), .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
for (f in c("engine", "psi", "post", "tape", "cpp", "flow", "gen")) source(sprintf("R/%s.R", f))
source("from-sead/scripts/bench_models.R")
torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
dat <- make_data_c()$dat
jm <- eval(parse(text = sprintf("jaba(%s)", fill(model_text$c, "|> integrate(points = 7)", "|> laplace()"))))
m <- advb_from_jaba(jm, dat)
ok("model c is turned into a function", advb_gen_ok(m), if (advb_gen_ok(m)) sprintf("d %d | psi %s | outer %s", m$d, paste(m$psi, collapse = " "), paste(setdiff(names(m$par), m$psi), collapse = " ")) else attr(m, "why"))
if (!advb_gen_ok(m)) quit(status = 0L)
t0 <- proc.time()[[3]]
fit <- m |> advb_setup() |> advb_fit(se = TRUE, callbacks = list(advb_callback_quad_check()))
t1 <- proc.time()[[3]]
ref <- suppressWarnings(jaba_fit(jm, dat, method = "ml"))
t2 <- proc.time()[[3]]
rep <- advb_report(fit)
so <- ref$summary_orig
est <- unlist(lapply(setdiff(names(fit$par), m$psi), \(nm) as.numeric(fit$par[[nm]])))
k <- min(length(est), length(ref$par))
dd <- max(abs(est[seq_len(k)] - ref$par[seq_len(k)]) / sqrt(diag(ref$vcov))[seq_len(k)])
ok("model c: the fit equals the existing architecture", abs(fit$value - ref$nll) < 1e-2 && dd < 0.01,
  sprintf("objective %.4f against %.4f | outer max diff %.5f SE | se max rel diff %.4f | %.1f s against %.1f s | backend %s | quad check %.4f SE", fit$value, ref$nll, dd,
    max(abs(fit$se[seq_len(k)] / sqrt(diag(ref$vcov))[seq_len(k)] - 1)), t1 - t0, t2 - t1, fit$backend, fit$records$quad_check$shift_se))
cat("report rows", nrow(rep), "| existing summary rows", nrow(so), "\n")
print(utils::head(rep, 8), digits = 4, row.names = FALSE)
