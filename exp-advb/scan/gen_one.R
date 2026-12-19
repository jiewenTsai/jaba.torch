# 單獨比幾個 golden 案例：產生的目標函數對現有套件的目標函數（同 gen_scan.R 的比法）
# 用法（在 scan 資料夾）：[POINTS=n] Rscript gen_one.R <id> [<id> ...]。POINTS：兩邊都改用這個求積點數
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
pts <- if (nzchar(Sys.getenv("POINTS"))) as.integer(Sys.getenv("POINTS")) else NULL
one <- function(id) {
  t0 <- proc.time()[[3]]
  b <- build_prog(id)
  g <- advb_from_jaba(b$prog, points = pts)
  if (!advb_gen_ok(g)) return(sprintf("refused: %s", attr(g, "why")))
  o <- suppressWarnings(suppressMessages(if (is.null(pts)) jaba.torch:::objective_from_prog(b$prog) else jaba.torch:::objective_from_prog(b$prog, points = pts)))
  qi <- o$env$quad_info
  eng <- advb_engine_cpp(g$lj, g$data, g$d, advb_nodes(g$d, "mml", points = g$points), g$par, psi = g$psi, chunk = 2000L, prior = g$prior)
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
  sprintf("rel diff %.2e %.2e | grad diff %.2e | package rule %s points %s | ours points %d | value %.6f | %.1f s", rel[1], rel[2], gd, qi$rule, format(qi$points), g$points, fo,
    proc.time()[[3]] - t0)
}
for (id in commandArgs(TRUE)) cat(id, ":", tryCatch(suppressWarnings(suppressMessages(one(id))), error = \(e) paste("ERROR:", conditionMessage(e))), "\n")
