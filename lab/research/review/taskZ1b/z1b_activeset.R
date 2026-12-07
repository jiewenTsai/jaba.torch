# 任務 Z1b 稽核第 3 項：active set（子批）開與關，在同一串 φ 上比 fn、gr、眾數、回傳時的 gmax
# 探測點：建模時的 obj$par 與 1.01 p + 0.01；cut 案例在 TMB 兩步配適的模組 1、第二步模式上各一次。內層 1e-12 判定、1e-8 記錄。
cargs <- commandArgs(trailingOnly = TRUE)
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
# TE28：readRDS 會載入已安裝的 jaba、蓋掉分叉版的 S3 方法（SE 被污染）；每讀一案就登記回去
ns_fork <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
ns <- environment(jaba)
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))

# ---- 重播（同 checks/golden/tools/ml_ref.R）----
is_cut_call <- function(x) is.call(x) && identical(x[[1]], as.name("cut"))
any_cut_se <- function(x) {
  if (!is.call(x)) return(FALSE)
  if (is_cut_call(x) && "se" %in% names(x)) return(TRUE)
  any(vapply(as.list(x)[-1], \(y) !is.null(y) && any_cut_se(y), logical(1)))
}
force_cut_se <- function(x, se) {
  if (!is.call(x)) return(x)
  if (is_cut_call(x)) x$se <- se
  for (i in seq_along(x)[-1]) if (!is.null(x[[i]])) x[[i]] <- force_cut_se(x[[i]], se)
  x
}
with_cut_se <- function(code, se) {
  if (!inherits(code, "jaba_dsl") || !is.call(code$expr) || any_cut_se(code$expr)) return(code)
  code$expr <- force_cut_se(code$expr, se)
  code
}
build_args <- function(a) {
  keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  b <- c(a[which(nms == "" | is.na(nms))], a[keep])
  b$bayes <- NULL
  b
}
ml_args <- function(case, engine) {
  a <- case$args
  a[[1]] <- with_cut_se(a[[1]], "corrected")
  m0 <- if (is.null(a$method)) NA_character_ else match_method(a$method)
  if (is.na(m0) || m0 != "ml") a <- build_args(a)
  a$method <- "ml"
  ctrl <- a$control %||% list()
  ctrl$laplace_engine <- engine
  a$control <- ctrl
  a
}
run_case <- function(case, a) {
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  do.call(jaba_build_code, a, quote = TRUE)
}
rel <- function(a, b) abs(a - b) / max(1, abs(b))
`%||%` <- function(a, b) if (is.null(a)) b else a
tt_new <- ns$tt
set_tt <- function(f) { unlockBinding("tt", ns); assign("tt", f, envir = ns); lockBinding("tt", ns) }
inj <- new.env()
assign(".z1b_inj", inj, envir = globalenv())
inj$n <- 0L
inj$hit <- 0L
make_bad <- function(prob, kind) {
  f <- function(x) {
    t <- torch::torch_tensor(x, dtype = dt64())$clone()
    if (is.matrix(x) && min(dim(x)) == 1L && max(dim(x)) >= 2L) {
      inj <- get(".z1b_inj", envir = globalenv())
      inj$n <- inj$n + 1L
      if (runif(1) < prob) {
        inj$hit <- inj$hit + 1L
        v <- switch(kind, tiny = rep(4e-309, length(x)), rand = rnorm(length(x), 0, 1e3), neg = -abs(as.vector(x)) * 7)
        t <- torch::torch_tensor(array(v, dim(x)), dtype = dt64())
      }
    }
    t
  }
  en <- new.env(parent = ns)
  en$prob <- prob
  en$kind <- kind
  environment(f) <- en
  f
}
set.seed(7)
n <- 3000
J <- 8
th <- rnorm(n)
gg <- expand.grid(person = seq_len(n), item = seq_len(J))
a0 <- exp(rnorm(J, 0, 0.3))
d0 <- rnorm(J)
y <- rbinom(nrow(gg), 1, plogis(a0[gg$item] * th[gg$person] + d0[gg$item]))
dat <- list(y = y, person = gg$person, item = gg$item, n = n, J = J)
m2pl <- suppressMessages(jaba(jaba_model({
  a ~ normal(1, 1, dim = J)
  d ~ normal(0, 3, dim = J)
  theta ~ normal(0, 1, dim = n) |> laplace()
  y ~ bernoulli(logit = a[item] * theta[person] + d[item])
}), data = dat))

build_model <- function(id) {
  r <- reg[reg$id == id, ]
  case <- read_case(file.path(gdir, r$path), id, ns_fork)
  b <- ml_args(case, "tmb")
  b$method <- NULL
  b$control <- NULL
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
}
# 關掉子批：只在記憶體裡改一份 torch_laplace_obj（不動套件檔）
src <- deparse(ns$torch_laplace_obj)
stopifnot(sum(grepl("n_cur > 32", src, fixed = TRUE)) == 1)
f_off <- eval(parse(text = sub("n_cur > 32", "n_cur > 1e15", src, fixed = TRUE)))
environment(f_off) <- ns
run_seq <- function(objf, m, n_pts = 12L) {
  p0 <- m$obj$par
  o <- objf(m, p0)
  e <- environment(o$fn)
  pts <- lapply(seq_len(n_pts), function(i) {
    p <- p0 * (1 + 0.02 * sin(i)) + 0.02 * cos(i * seq_along(p0))
    list(f = as.numeric(o$fn(p)), g = as.numeric(o$gr(p)), b = e$memo$b)
  })
  tr <- do.call(rbind, e$stats$itrace)
  list(pts = pts, n_sub = e$stats$n_sub, n_newton = e$stats$n_newton, gmax = max(tr[, "gmax"]), n_floor = sum(tr[, "n_floor"]))
}
set.seed(3)
n <- 5000
th <- rnorm(n)
gg <- expand.grid(person = seq_len(n), item = 1:6)
lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
f1 <- c(1, 1, 1, 0, 0, 0)
eta2 <- 0.4 * th + rnorm(n)
ysem <- lam[gg$item] * (f1[gg$item] * th[gg$person] + (1 - f1[gg$item]) * eta2[gg$person]) + rnorm(nrow(gg), 0, 0.6)
msem <- suppressMessages(jaba(jaba_model({
  nu ~ normal(0, 10, dim = n_ind)
  lambda ~ normal(0, 10, dim = n_ind)
  sigma ~ half_normal(10, dim = n_ind)
  beta ~ normal(0, 10)
  eta1 ~ normal(0, 1, dim = n) |> laplace()
  eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
  y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
}), data = list(y = ysem, person = gg$person, ind = gg$item, f1 = f1, f2 = 1 - f1, n = n, n_ind = 6)))
models <- list(twopl3000 = m2pl, sem5000 = msem, g235 = build_model("g235"), g408 = build_model("g408"))
res <- NULL
for (tol in c(1e-8, 1e-12)) {
  options(jaba.torch_inner_tol = tol)
  for (nm in names(models)) {
    A <- run_seq(torch_laplace_obj, models[[nm]])
    B <- run_seq(f_off, models[[nm]])
    fr <- max(vapply(seq_along(A$pts), function(i) abs(A$pts[[i]]$f - B$pts[[i]]$f) / max(1, abs(B$pts[[i]]$f)), 0))
    gr <- max(vapply(seq_along(A$pts), function(i) max(abs(A$pts[[i]]$g - B$pts[[i]]$g)) / max(1, max(abs(B$pts[[i]]$g))), 0))
    bd <- max(vapply(seq_along(A$pts), function(i) max(abs(A$pts[[i]]$b - B$pts[[i]]$b)), 0))
    res <- rbind(res, data.frame(model = nm, tol = tol, n_sub_on = A$n_sub, n_sub_off = B$n_sub, newton_on = A$n_newton, newton_off = B$n_newton,
      f_rel = fr, g_rel = gr, b_abs = bd, gmax_on = A$gmax, gmax_off = B$gmax, floor_on = A$n_floor, floor_off = B$n_floor))
    print(tail(res, 1), digits = 3)
  }
}
options(jaba.torch_inner_tol = NULL)
write.csv(res, "lab/research/review/taskZ1b/z1b_activeset.csv", row.names = FALSE)
