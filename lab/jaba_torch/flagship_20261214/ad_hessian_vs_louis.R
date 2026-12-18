commandArgs <- function(...) c("b", "ml", "300")
src <- readLines("flagship.R"); eval(parse(text = src[seq_len(grep("^cat\\(sprintf\\(\"== type", src) - 1L)]))
suppressMessages(library(lumos))
obj <- as_objective(m, dat)
find_env <- function(f, name) { e <- environment(f); while (!identical(e, emptyenv())) { if (exists(name, envir = e, inherits = FALSE)) return(e); e <- parent.env(e) }; NULL }
e <- NULL; for (o in ls(environment(obj$fn))) { x <- get(o, environment(obj$fn)); if (is.function(x)) { e <- find_env(x, "find_mode"); if (!is.null(e)) break } }
obj$fn(obj$par); obj$fn(obj$par + 0.001)
ej <- get("eval_joint", e); fgh <- get("compute_fgh", e)
p_t <- torch_tensor(obj$par + 0.001, dtype = torch_float64()); u0 <- get("cache", e)$u$detach()
tr <- jit_trace(function(p, u) ej(p, u), p_t, u0)
tm <- function(f, n = 10) { f(); t0 <- proc.time()[3]; for (i in 1:n) f(); (proc.time()[3] - t0) / n * 1000 }
H_louis <- function() { u <- u0$clone()$requires_grad_(TRUE); with_enable_grad(fgh(p_t, u))$H }
H_loop <- function() { u <- u0$clone()$requires_grad_(TRUE); g <- autograd_grad(tr(p_t, u), u, create_graph = TRUE)[[1]]
  torch_stack(lapply(1:20, \(k) autograd_grad(g[k], u, retain_graph = TRUE)[[1]])) }
H_vmap <- function() { u <- u0$clone()$requires_grad_(TRUE); g <- autograd_grad(tr(p_t, u), u, create_graph = TRUE)[[1]]
  lumos_vmap(function(v) lumos:::.autograd_grad(g, u, v, retain_graph = TRUE)[[1]])(torch_eye(20, dtype = torch_float64())) }
H_fwd <- function() { u <- u0$clone(); lumos_jacfwd(function(uu) lumos_grad(function(z) tr(p_t, z))(uu))(u) }
A <- H_louis(); B <- H_loop()
cat(sprintf("Louis %.1f ms | AD loop (20 backward) %.1f ms | max|H_louis - H_ad| %.2e\n", tm(H_louis), tm(H_loop), as.numeric((A - B)$abs()$max())))
r <- tryCatch({ C <- H_vmap(); sprintf("AD vmap %.1f ms | diff %.2e", tm(H_vmap), as.numeric((C - B)$abs()$max())) }, error = function(err) paste("vmap ERROR:", substr(conditionMessage(err), 1, 200)))
cat(r, "\n")
r <- tryCatch({ D <- H_fwd(); sprintf("jacfwd(grad) %.1f ms | diff %.2e", tm(H_fwd), as.numeric((D - B)$abs()$max())) }, error = function(err) paste("jacfwd ERROR:", substr(conditionMessage(err), 1, 200)))
cat(r, "\n")
