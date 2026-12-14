suppressMessages({library(torch); library(jaba.torch)})
ns <- asNamespace("jaba.torch"); torch_set_num_threads(4L); options(jaba.torch.fallback = "silent")
tm <- function(o, p, reps = 4) { o$fn(p); o$gr(p); t0 <- proc.time()[["elapsed"]]
  for (r in seq_len(reps)) { pp <- p + 0.01 * r; o$fn(pp); o$gr(pp) }; (proc.time()[["elapsed"]] - t0) / reps }
run <- function(label, m, dat) {
  prog <- ns$jaba_torch_program(m, dat)
  fast <- ns$torch_fast_laplace_obj(prog); gen <- ns$torch_laplace_prog_obj(prog, he_mode = "none")
  p <- gen$par
  cat(sprintf("%-28s backend=%-12s |dfn|=%.1e  fast %.3fs  generic %.3fs  ratio %.1f\n", label,
    fast$env$backend, abs(fast$fn(p) - gen$fn(p)), tf <- tm(fast, p), tg <- tm(gen, p), tg / tf))
}
set.seed(1)
for (N in c(300L, 1000L)) {
  J <- 20L; g <- expand.grid(p = seq_len(N), i = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(rnorm(N)[g$p] - seq(-1, 1, length.out = J)[g$i]))
  dat <- list(y = y, p = g$p, i = g$i, N = N, J = J)
  m1 <- jaba({ s ~ exponential(1); b ~ normal(0, 3, dim = J)
    theta ~ normal(0, s, dim = N) |> laplace(); y ~ bernoulli(logit = theta[p] - b[i]) })
  run(sprintf("Rasch blockdiag N=%d", N), m1, dat)
  m2 <- jaba({ s ~ exponential(1); t ~ exponential(1)
    theta ~ normal(0, s, dim = N) |> laplace(); b ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i]) })
  run(sprintf("crossed (Schur) N=%d", N), m2, dat)
}
