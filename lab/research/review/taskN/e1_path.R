# 任務 N 第 1 點（續）：外層找眾數的路徑。兩版從同一個起點（freeze_adaptive 的起點）用同一個 nlminb 設定
# （outer_mode 的 rel.tol 1e-12）找眾數，記下每次 fn、gr 的點與值，找出兩版第一次分岔的地方；
# 再從找到的點重跑一次 nlminb（「精修」），看會不會移到另一版的眾數。
# 用法：Rscript e1_path.R snap|fork
ver <- commandArgs(TRUE)[1]
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
src <- if (ver == "snap") file.path(root, "checks/golden/jaba_a5f2cd6") else root
suppressMessages(pkgload::load_all(src, quiet = TRUE))
source(file.path(root, "lab/research/review/taskN/tppcm_def.R"))
ctrl <- list(laplace_engine = "louis")
model <- tppcm(400, 10)
set.seed(11)
fz <- freeze_adaptive(model, NULL, ctrl)
tr <- outer_transform(fz$model$lower, fz$model$upper)
prep <- outer_ff(fz$model, recentre = FALSE)$ff
u0 <- tr$to_u(fz$start)
log_ev <- new.env()
log_ev$rows <- list()
rec <- function(kind, u, v) log_ev$rows[[length(log_ev$rows) + 1]] <- c(kind = kind, u, value = v)
fn <- function(u) { v <- -prep$fn(u); rec(1, u, v); v }
gr <- function(u) { g <- -prep$gr(u); rec(2, u, max(abs(g))); g }
opt <- stats::nlminb(u0, fn, gr, control = list(rel.tol = 1e-12))
path <- do.call(rbind, log_ev$rows)
log_ev$rows <- list()
opt_p <- stats::nlminb(opt$par, fn, gr, control = list(rel.tol = 1e-12))
path_p <- do.call(rbind, log_ev$rows)
res <- list(ver = ver, start = fz$start, u0 = u0, opt = opt[c("par", "objective", "convergence", "message",
  "iterations", "evaluations")], path = path, opt_p = opt_p[c("par", "objective", "convergence", "message",
  "iterations", "evaluations")], path_p = path_p, x_mode = tr$to_x(opt$par), x_polish = tr$to_x(opt_p$par))
saveRDS(res, sprintf("e1_path_%s.rds", ver))
options(digits = 15)
cat(ver, "first:", opt$message, "conv", opt$convergence, "iters", opt$iterations, "obj", format(opt$objective, digits = 16), "\n")
cat(ver, "polish:", opt_p$message, "conv", opt_p$convergence, "iters", opt_p$iterations, "obj",
  format(opt_p$objective, digits = 16), "shift", max(abs(opt_p$par - opt$par)), "\n")
print(res$x_mode); print(res$x_polish)
