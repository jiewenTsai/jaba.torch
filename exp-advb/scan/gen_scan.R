# 產生器的涵蓋範圍：golden 裡 kind 是 quad 或 quad+laplace 的案例，產生的目標函數對現有套件的目標函數
# 用法（在 scan 資料夾）：Rscript gen_scan.R <k> <工作數> <輸出 csv> <這個行程的 stderr 檔> 2> <同一個 stderr 檔>
#   GEN_ROWS=0 Rscript gen_scan.R 0 1 gen_exact.csv：見下
#   兩個點：起始值 p，與 1.01 p + 0.01。rows_in_use 從 stderr 裡 lumos 的訊息讀（LUMOS_UM_ROWS_INFO）
S0 <- "<scratch>/os/"
.libPaths(c(paste0(S0, "lib37"), .libPaths()))
Sys.setenv(LIB = Sys.getenv("LUMOS_LIB", "lib41"))
source("common.R")
source("../R/engine.R")
source("../R/cpp.R")
source("../R/gen.R")
jaba::jaba_register(fun = list(sq_plus = function(x, c) x^2 + c))
sq_plus <- function(x, c) x^2 + c
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
a <- commandArgs(TRUE)
k <- as.integer(a[1])
n_job <- as.integer(a[2])
rows <- read.csv("rows_all.csv", stringsAsFactors = FALSE)
rows <- rows[rows$kind %in% c("quad", "quad+laplace", "quad+enum"), ]
# GEN_ROWS=0：只跑有 ψ 層的案例，ψ 的 Hessian 逐元素算（不用逐列、節點固定的近似），給 gen_merge.R 的 rel_exact 欄
use_rows <- !identical(Sys.getenv("GEN_ROWS"), "0")
if (!use_rows) rows <- rows[rows$kind == "quad+laplace", ]
rows <- rows[order(rows$n_unit * rows$r_max * ifelse(rows$d_u > 2, 7, 10)^rows$d_u), ]
ids <- rows$id[(seq_len(nrow(rows)) - 1L) %% n_job == k]
clean <- function(x) substr(gsub("[\n,\"]", " ", x), 1, 160)
one <- function(id) {
  t0 <- proc.time()[[3]]
  b <- build_prog(id)
  g <- advb_from_jaba(b$prog)
  if (!advb_gen_ok(g)) return(data.frame(id = id, supported = FALSE, why_not = clean(attr(g, "why")), rel_diff_1 = NA, rel_diff_2 = NA, grad_diff = NA, n_psi = NA, sec = proc.time()[[3]] - t0))
  o <- suppressWarnings(suppressMessages(jaba.torch:::objective_from_prog(b$prog)))
  qi <- o$env$quad_info
  if (!identical(qi$rule, "product") || !isTRUE(qi$points == g$points)) stop("the package uses rule ", qi$rule, " with ", qi$points, " points")
  eng <- advb_engine_cpp(g$lj, g$data, g$d, advb_nodes(g$d, "mml", points = g$points), g$par, psi = g$psi, chunk = 2000L, prior = g$prior, rows = use_rows)
  th <- setdiff(names(g$par), g$psi)
  p0 <- unname(o$par)
  rel <- numeric()
  gd <- NA
  for (p in list(p0, 1.01 * p0 + 0.01)) {
    par <- g$par
    at <- 0L
    for (nm in th) {
      n <- par[[nm]]$numel()
      par[[nm]] <- advb_t(p[at + seq_len(n)])
      at <- at + n
    }
    fo <- suppressWarnings(suppressMessages(o$fn(p)))
    rg <- eng$eval(par, grad = length(rel) == 0L)
    rel <- c(rel, abs(rg$f - fo) / max(abs(fo), 1e-8))
    if (length(rel) == 1L && length(p) > 0L) gd <- max(abs(rg$g - suppressWarnings(suppressMessages(o$gr(p))))) / (1 + max(abs(rg$g)))
  }
  data.frame(id = id, supported = TRUE, why_not = "", rel_diff_1 = rel[1], rel_diff_2 = rel[2], grad_diff = gd, n_psi = sum(vapply(g$par[g$psi], \(t) t$numel(), numeric(1))),
    sec = proc.time()[[3]] - t0)
}
first <- TRUE
for (id in ids) {
  cat("CASE", id, "\n", file = stderr())
  r <- tryCatch(suppressWarnings(suppressMessages(one(id))), error = \(e) data.frame(id = id, supported = NA, why_not = paste("ERROR:", clean(conditionMessage(e))), rel_diff_1 = NA,
    rel_diff_2 = NA, grad_diff = NA, n_psi = NA, sec = NA))
  write.table(r, a[3], sep = ",", row.names = FALSE, col.names = first, append = !first, qmethod = "double")
  first <- FALSE
  gc()
}
