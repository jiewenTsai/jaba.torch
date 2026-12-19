# 各階段的時間（建立、產生器、擬合、標準誤、求積檢查）
# 用法：BN=<N> Rscript bench/phase_c.R <model> <lumos library> <jaba.torch library> [threads]
args <- commandArgs(TRUE)
.libPaths(c(args[2], args[3], .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
torch::torch_set_num_threads(1L)
source("from-sead/scripts/bench_models.R")
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow", "gen")) source(sprintf("R/%s.R", f))
mod <- args[1]
thr <- if (length(args) >= 4L) as.integer(args[4]) else 1L
now <- function() proc.time()[[3]]
dat <- (if (mod == "c") make_data_c() else make_data(mod))$dat
inits <- model_inits(mod, dat)
t0 <- now()
jm <- eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
t1 <- now()
m <- advb_from_jaba(jm, dat, inits = inits)
t2 <- now()
tm <- new.env()
tm$ev <- numeric()
cb <- advb_callback("clock", on_fit_begin = \(ctx) tm$begin <- now(), on_eval_end = \(ctx) tm$ev <- c(tm$ev, now()), on_fit_end = \(ctx) tm$end <- now())
fit <- m |> advb_setup() |> advb_fit(chunk = 2000L, se = TRUE, threads = thr, callbacks = list(cb, advb_callback_quad_check()))
t3 <- now()
rp <- advb_report(fit)
t4 <- now()
ev <- diff(c(tm$begin, tm$ev))
cat(sprintf("PHASE %s N %s threads %d | jaba() %.1f | generator %.1f | first eval (recording) %.1f | fit %.1f s in %d evals (median %.3f s) | se %.1f | quad check %.1f | report %.1f | total %.1f | psi dim %d | outer dim %d\n",
  mod, Sys.getenv("BN"), thr, t1 - t0, t2 - t1, ev[1], tail(tm$ev, 1) - tm$begin, length(ev), median(ev), tm$end - tail(tm$ev, 1), t3 - tm$end, t4 - t3, t4 - t0,
  sum(vapply(fit$par[m$psi], \(t) t$numel(), 1)), sum(vapply(fit$par[setdiff(names(fit$par), m$psi)], \(t) t$numel(), 1))))
