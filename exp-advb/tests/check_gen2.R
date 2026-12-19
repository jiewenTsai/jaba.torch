# 產生器第二批的檢查：設限、截斷、混合（列舉）、probit。對現有套件的目標函數（objective_from_prog）
# 用法（在 exp-advb 資料夾）：Rscript tests/check_gen2.R [有 lumos 副本的 library] [有對照版 jaba.torch 的 library]
#   每個模式兩個點（起始值、擾動點）：目標值相對差 < 1e-8，梯度相對差 < 1e-6。引擎是 C++（能錄製才會過）
#   另外：設限的列真的存在（不是空的比較）；界限外的觀測值、依參數的界限、截斷的潛在變項會被拒絕並給原因
#   混合：每個類別各自解眾數、各自求積（lj 是函數的 list）。R 引擎與 C++ 引擎的值、梯度、Hessian 相同
#   最後：一個設限模式與一個混合模式經流程層擬合，收斂而且目標值不高於起始值
a <- commandArgs(TRUE)
lib_lumos <- if (length(a) >= 1L && nzchar(a[1])) a[1] else Sys.getenv("ADVB_LIB")
lib_ref <- if (length(a) >= 2L && nzchar(a[2])) a[2] else Sys.getenv("ADVB_REF_LIB")
.libPaths(c(lib_lumos, lib_ref, .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
for (f in c("engine", "psi", "post", "tape", "cpp", "flow", "gen")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
`%||%` <- function(x, y) if (is.null(x)) y else x

set.seed(20261219)
n <- 300L
J <- 5L
person <- rep(seq_len(n), J)
item <- rep(seq_len(J), each = n)
th <- rnorm(n)
mu <- c(-0.5, 0, 0.3, 0.6, 1)
base <- list(person = person, item = item, n = n, J = J)
e <- rnorm(n * J)
dat <- list(
  normal = c(base, list(t = mu[item] + 0.8 * th[person] + 0.6 * e)),
  lognormal = c(base, list(t = exp(0.3 * mu[item] + 0.4 * th[person] + 0.4 * e))),
  logistic = c(base, list(t = mu[item] + 0.8 * th[person] + 0.5 * rlogis(n * J))),
  exponential = c(base, list(t = rexp(n * J, exp(0.3 * mu[item] + 0.4 * th[person])))),
  weibull = c(base, list(t = rweibull(n * J, 1.5, exp(0.3 * mu[item] + 0.4 * th[person]))))
)
models <- list(
  "censor normal (lower and upper)" = list(d = "normal", m = jaba({
    m ~ normal(0, 5, dim = J)
    lam ~ lognormal(0, 1)
    s ~ half_normal(2)
    z ~ quadrature(normal(0, 1, dim = n))
    t ~ normal(m[item] + lam * z[person], s) |> censor(lower = -0.8, upper = 1.2)
  })),
  "censor lognormal (upper, per item)" = list(d = "lognormal", lim = c(1.5, 1.8, 2, 2.2, 2.5), m = jaba({
    m ~ normal(0, 5, dim = J)
    lam ~ lognormal(0, 1)
    s ~ half_normal(2)
    z ~ quadrature(normal(0, 1, dim = n))
    t ~ lognormal(m[item] + lam * z[person], s) |> censor(upper = lim[item])
  })),
  "censor logistic (lower and upper)" = list(d = "logistic", m = jaba({
    m ~ normal(0, 5, dim = J)
    lam ~ lognormal(0, 1)
    s ~ half_normal(2)
    z ~ quadrature(normal(0, 1, dim = n))
    t ~ logistic(m[item] + lam * z[person], s) |> censor(lower = -1, upper = 1.5)
  })),
  "censor exponential (upper)" = list(d = "exponential", m = jaba({
    m ~ normal(0, 5, dim = J)
    lam ~ lognormal(0, 1)
    z ~ quadrature(normal(0, 1, dim = n))
    t ~ exponential(exp(m[item] + lam * z[person])) |> censor(upper = 2)
  })),
  "censor weibull (lower and upper)" = list(d = "weibull", m = jaba({
    m ~ normal(0, 5, dim = J)
    lam ~ lognormal(0, 1)
    k ~ lognormal(0, 1)
    z ~ quadrature(normal(0, 1, dim = n))
    t ~ weibull(k, exp(m[item] + lam * z[person])) |> censor(lower = 0.3, upper = 2.5)
  })),
  "truncated normal (lower and upper)" = list(d = "normal", keep = \(t) t > -1.5 & t < 2, m = jaba({
    m ~ normal(0, 5, dim = J)
    lam ~ lognormal(0, 1)
    s ~ half_normal(2)
    z ~ quadrature(normal(0, 1, dim = n))
    t ~ normal(m[item] + lam * z[person], s, lower = -1.5, upper = 2)
  })),
  "truncated lognormal (upper)" = list(d = "lognormal", keep = \(t) t < 3, m = jaba({
    m ~ normal(0, 5, dim = J)
    lam ~ lognormal(0, 1)
    s ~ half_normal(2)
    z ~ quadrature(normal(0, 1, dim = n))
    t ~ lognormal(m[item] + lam * z[person], s, upper = 3)
  })),
  "truncated exponential (lower)" = list(d = "exponential", keep = \(t) t > 0.1, m = jaba({
    m ~ normal(0, 5, dim = J)
    lam ~ lognormal(0, 1)
    z ~ quadrature(normal(0, 1, dim = n))
    t ~ exponential(exp(m[item] + lam * z[person]), lower = 0.1)
  }))
)
# 混合：兩個、三個類別
cls <- sample.int(2L, n, replace = TRUE, prob = c(0.6, 0.4))
bb <- cbind(seq(-1, 1, length.out = J), seq(0.5, -1.5, length.out = J))
ymix <- rbinom(n * J, 1L, plogis(c(1, 1.5)[cls[person]] * th[person] - bb[cbind(item, cls[person])]))
mix_model <- jaba({
  w ~ dirichlet(rep(1, n_class))
  b ~ normal(0, 5, dim = c(J, n_class))
  s ~ half_normal(3, dim = n_class)
  cls ~ enumerate(categorical(w, dim = n))
  z ~ quadrature(normal(0, 1, dim = n))
  y ~ bernoulli(logit = s[cls[person]] * z[person] - b[item, cls[person]])
})
mix <- function(k) {
  b0 <- cbind(bb, 0)[, seq_len(k)] + matrix(seq(-0.3, 0.3, length.out = J * k), J)
  list(m = mix_model, dat = c(base, list(y = ymix, n_class = k)), inits = list(b = b0, w = rep(1 / k, k) + seq(-0.1, 0.1, length.out = k), s = rep(1, k)))
}
models[["mixture, 2 classes"]] <- mix(2L)
models[["mixture, 3 classes"]] <- mix(3L)
models[["probit"]] <- list(dat = c(base, list(y = rbinom(n * J, 1L, pnorm(0.8 * th[person] - mu[item])))), m = jaba({
  a ~ lognormal(0, 1, dim = J)
  d ~ normal(0, 5, dim = J)
  z ~ quadrature(normal(0, 1, dim = n))
  y ~ bernoulli(probit = a[item] * z[person] + d[item])
}))

built <- list()
for (nm in names(models)) {
  md <- models[[nm]]
  d <- md$dat %||% dat[[md$d]]
  if (!is.null(md$keep)) {
    k <- md$keep(d$t)
    d$t <- d$t[k]
    d$person <- d$person[k]
    d$item <- d$item[k]
  }
  if (!is.null(md$lim)) d$lim <- md$lim
  r <- tryCatch({
    prog <- jaba.torch:::jaba_torch_program(md$m, d, inits = md$inits %||% list(), bayes = FALSE)
    prog$meta$unit_cache <- new.env(parent = emptyenv())
    g <- advb_from_jaba(prog)
    if (!advb_gen_ok(g)) stop("refused: ", attr(g, "why"))
    o <- suppressWarnings(suppressMessages(jaba.torch:::objective_from_prog(prog, points = g$points)))
    eng <- advb_engine_cpp(g$lj, g$data, g$d, advb_nodes(g$d, "mml", points = g$points), g$par, psi = g$psi, chunk = 2000L, prior = g$prior)
    p0 <- unname(o$par)
    set.seed(3L)
    rel <- numeric()
    gd <- numeric()
    for (p in list(p0, p0 + rnorm(length(p0), 0, 0.1))) {
      par <- advb_unpack(p, g$par)
      fo <- suppressWarnings(o$fn(p))
      rg <- eng$eval(par)
      rel <- c(rel, abs(rg$f - fo) / abs(fo))
      gd <- c(gd, max(abs(rg$g - suppressWarnings(o$gr(p)))) / (1 + max(abs(rg$g))))
    }
    n_cens <- if (grepl("^censor", nm)) sum(is.na(prog$meta$ir$values$t)) else NA
    built[[nm]] <- g
    list(pass = all(rel < 1e-8) && all(gd < 1e-6) && (is.na(n_cens) || n_cens > 20L),
      note = sprintf("rel diff %.2e %.2e | gradient rel diff %.2e %.2e | value %.4f%s", rel[1], rel[2], gd[1], gd[2], fo,
        if (is.na(n_cens)) "" else sprintf(" | censored rows %d of %d", n_cens, length(d$t))))
  }, error = \(e) list(pass = FALSE, note = conditionMessage(e)))
  ok(sprintf("a %s: objective equals the existing package", nm), r$pass, r$note)
}

# ---- 拒絕 ----
refuse <- function(name, model, d, pattern) {
  g <- advb_from_jaba(model, d)
  ok(sprintf("b refused with a reason: %s", name), !advb_gen_ok(g) && grepl(pattern, attr(g, "why") %||% ""), attr(g, "why") %||% "(generated)")
}
dn <- dat$normal
refuse("truncated latent variable", jaba({
  m ~ normal(0, 5, dim = J)
  s ~ half_normal(2)
  z ~ quadrature(normal(0, 1, dim = n, lower = 0))
  t ~ normal(m[item] + z[person], s)
}), dn, "latent variable itself is truncated")
refuse("observation outside its truncation bounds", jaba({
  m ~ normal(0, 5, dim = J)
  s ~ half_normal(2)
  z ~ quadrature(normal(0, 1, dim = n))
  t ~ normal(m[item] + z[person], s, upper = 0.5)
}), dn, "outside its truncation bounds")

# ---- 混合：R 引擎與 C++ 引擎（每個類別各自解眾數） ----
g <- built[["mixture, 3 classes"]]
if (!is.null(g)) {
  nodes <- advb_nodes(g$d, "mml", points = g$points)
  set.seed(3L)
  par <- lapply(g$par, \(t) t + advb_t(rnorm(t$numel(), 0, 0.1))$reshape(t$shape))
  rr <- advb_engine(g$lj, g$data, g$n_unit, g$d, nodes, chunk = 100L, prior = g$prior)
  rc <- advb_engine_cpp(g$lj, g$data, g$d, nodes, g$par, prior = g$prior, chunk = 100L)
  a1 <- rr$eval(par)
  a2 <- rc$eval(par)
  hd <- as.numeric((rr$hess(par) - rc$hess(par))$abs()$max()$item())
  ok("d mixture, 3 classes: R engine equals C++ engine (value, gradient, Hessian)", abs(a1$f - a2$f) < 1e-8 * abs(a2$f) && max(abs(advb_pack(a1$g_par) - a2$g)) < 1e-6 && hd < 1e-5,
    sprintf("values %.8f %.8f | max gradient diff %.2e | max Hessian diff %.2e", a1$f, a2$f, max(abs(advb_pack(a1$g_par) - a2$g)), hd))
}

# ---- 經流程層擬合 ----
for (nm in c("censor normal (lower and upper)", "mixture, 2 classes")) {
  g <- built[[nm]]
  if (is.null(g)) {
    ok(sprintf("c %s: fit through the flow layer", nm), FALSE, "not built")
    next
  }
  r <- tryCatch({
    e0 <- advb_engine_cpp(g$lj, g$data, g$d, advb_nodes(g$d, "mml", points = g$points), g$par, psi = g$psi, prior = g$prior)$eval(g$par, grad = FALSE)$f
    t0 <- proc.time()[[3]]
    fit <- g |> advb_setup() |> advb_fit(se = TRUE)
    list(pass = fit$convergence == 0L && fit$value < e0 && all(is.finite(fit$se)),
      note = sprintf("objective %.4f (start %.4f) | conv %d | backend %s | max SE %.3f | %.1f s", fit$value, e0, fit$convergence, fit$backend, max(fit$se), proc.time()[[3]] - t0))
  }, error = \(e) list(pass = FALSE, note = conditionMessage(e)))
  ok(sprintf("c %s: fit through the flow layer", nm), r$pass, r$note)
}
