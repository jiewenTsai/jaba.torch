# 流程層的檢查：用 nn_module 寫的模式，經流程層擬合，要和直接呼叫引擎的結果相同
source("R/engine.R")
source("R/psi.R")
source("R/cpp.R")
source("R/post.R")
source("R/iwvi.R")
source("R/flow.R")
torch_set_num_threads(1L)
n <- 300L
j <- 12L
d <- 2L
set.seed(1)
dim_of <- rep(1:2, each = 6)
a <- runif(j, 0.8, 2)
b <- rnorm(j)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
load <- outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k))

# 懂 torch 的人從這裡寫：一個 nn_module，加一個 log_joint
twopl <- nn_module(
  "twopl",
  initialize = function(n_item, load) {
    self$a <- nn_parameter(torch_ones(n_item, dtype = torch_float64()))
    self$b <- nn_parameter(torch_zeros(n_item, dtype = torch_float64()))
    self$load <- nn_buffer(torch_tensor(load, dtype = torch_float64())$clone())
  },
  log_joint = function(u, batch) {
    eta <- torch_einsum("nsk,jk->nsj", list(u, self$load * self$a$unsqueeze(2L))) - self$b
    (batch$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  }
)

ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
fit <- twopl |>
  advb_setup(embedding = "solved", objective = "mml", d = 2L, points = 9L) |>
  advb_set_hparams(n_item = j, load = load) |>
  advb_fit(data = list(y = y), chunk = 150L)

# 直接呼叫引擎
load_t <- advb_t(load)
lj <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
ref <- advb_optim(advb_engine(lj, list(y = advb_t(y)), n, d, advb_nodes(d, "mml", points = 9L), chunk = 150L),
  list(a = advb_t(rep(1, j)), b = advb_t(rep(0, j))))
ok("1 flow layer and direct engine give the same objective", abs(fit$value - ref$value) < 1e-8, sprintf("%.6f vs %.6f", fit$value, ref$value))
ok("2 same estimates", max(abs(advb_pack(fit$par) - advb_pack(ref$par))) < 1e-8, sprintf("max diff %.2e", max(abs(advb_pack(fit$par) - advb_pack(ref$par)))))
ok("3 estimates are written back to the module", max(abs(as.numeric(fit$module$a) - as.numeric(ref$par$a))) < 1e-8)

for (obj in c("laplace", "elbo")) {
  f <- twopl |>
    advb_setup(embedding = "solved", objective = obj, d = 2L, points = 7L) |>
    advb_set_hparams(n_item = j, load = load) |>
    advb_fit(data = list(y = y), chunk = 150L)
  cat(sprintf("FIT solved %-8s | obj %.4f | conv %d\n", obj, f$value, f$convergence))
}
fl <- twopl |>
  advb_setup(embedding = "learned", objective = "elbo", d = 2L, points = 7L) |>
  advb_set_hparams(n_item = j, load = load) |>
  advb_fit(data = list(y = y), chunk = 150L)
cat(sprintf("FIT learned elbo    | obj %.4f | conv %d\n", fl$value, fl$convergence))
r <- tryCatch(twopl |> advb_setup(embedding = "learned", objective = "mml", d = 2L) |> advb_set_hparams(n_item = j, load = load) |>
  advb_fit(data = list(y = y)), error = \(e) "refused")
ok("4 learned with mml is refused through the flow layer", identical(r, "refused"))

# callback
seen <- new.env()
seen$n <- 0L
count <- advb_callback("count", on_eval_end = function(ctx) seen$n <- seen$n + 1L, on_fit_begin = function(ctx) seen$begin <- TRUE)
fc <- twopl |>
  advb_setup(embedding = "solved", objective = "mml", d = 2L, points = 9L) |>
  advb_set_hparams(n_item = j, load = load) |>
  advb_fit(data = list(y = y), chunk = 150L, se = TRUE, callbacks = list(count, advb_callback_log(every = 10L), advb_callback_quad_check(extra = 4L)))
ok("5 callbacks are called and do not change the fit", isTRUE(seen$begin) && seen$n > 5L && abs(fc$value - fit$value) < 1e-10, sprintf("%d evaluations", seen$n))
q <- fc$records$quad_check
# 門檻 0.1 SE：和 jaba_lights() 的綠燈門檻相同
ok("6 quadrature check: estimated shift from 9 to 13 points per dimension, in SE", q$shift_se < 0.1, sprintf("max |shift| / SE %.4f", q$shift_se))
# 直接驗證：真的用 13 點重新擬合，位移要和一步估計相符
f13 <- twopl |>
  advb_setup(embedding = "solved", objective = "mml", d = 2L, points = 13L) |>
  advb_set_hparams(n_item = j, load = load) |>
  advb_fit(data = list(y = y), chunk = 150L)
real <- advb_pack(f13$par) - advb_pack(fc$par)
ok("7 one-step shift agrees with refitting at 13 points", max(abs(real - q$shift) / fc$se) < 0.02,
  sprintf("refit max |shift| / SE %.4f | max difference %.4f SE", max(abs(real) / fc$se), max(abs(real - q$shift) / fc$se)))
