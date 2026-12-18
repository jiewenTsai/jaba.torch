# TE85 路徑 1 第一級優化的固定基準：型 b（N = 300），jit 關閉時量直譯器本身
# 用法：Rscript bench_path1.R [jit TRUE|FALSE] [prof]
a <- commandArgs(TRUE); jit <- if (length(a)) as.logical(a[1]) else FALSE; prof <- length(a) > 1
commandArgs <- function(...) c("b", "ml", "300")
src <- readLines("flagship.R"); eval(parse(text = src[seq_len(grep("^cat\\(sprintf\\(\"== type", src) - 1L)]))
options(jaba.torch.jit = jit)
obj <- as_objective(m, dat)
find_env <- function(f, name) { e <- environment(f); while (!identical(e, emptyenv())) { if (exists(name, envir = e, inherits = FALSE)) return(e); e <- parent.env(e) }; NULL }
e <- find_env(obj$fn, "find_mode"); if (is.null(e)) for (o in ls(environment(obj$fn))) { x <- get(o, environment(obj$fn)); if (is.function(x)) { e <- find_env(x, "find_mode"); if (!is.null(e)) break } }
p <- obj$par; obj$fn(p); obj$gr(p)
ej <- get("eval_joint", e); fgh <- get("compute_fgh", e)
p_t <- torch_tensor(p, dtype = torch_float64()); u_t <- get("cache", e)$u$detach()
tm <- function(f, n) { f(); t0 <- proc.time()[3]; for (i in 1:n) f(); (proc.time()[3] - t0) / n * 1000 }
if (prof) Rprof("rprof_bench.out", interval = 0.005)
t_j <- tm(function() with_no_grad(ej(p_t, u_t)), 20)
t_h <- tm(function() { u <- u_t$clone()$requires_grad_(TRUE); with_enable_grad(fgh(p_t, u)) }, 10)
t_fg <- tm(function() { p <<- p + 0.002; obj$fn(p); obj$gr(p) }, 10)
if (prof) { Rprof(NULL); s <- summaryRprof("rprof_bench.out"); print(head(s$by.self[, 1:2], 25)) }
v <- obj$fn(obj$par + 0.01)
cat(sprintf("jit %s | eval_joint %.1f ms | compute_fgh %.1f ms | fn+gr %.0f ms | fn(par+0.01) %.10f\n", jit, t_j, t_h, t_fg, v))
