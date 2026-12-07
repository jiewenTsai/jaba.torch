# 任務 Z1b 稽核第 1 項 (b)：在一維是 1 的矩陣上故意注入垃圾值（模擬 bug），看回傳值是否不變；另跑合成 2PL 的舊 tt()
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
run_seq <- function(m, n_pts = 15L) {
  p0 <- m$obj$par
  o <- torch_laplace_obj(m, p0)
  e <- environment(o$fn)
  pts <- lapply(seq_len(n_pts), function(i) {
    p <- p0 * (1 + 0.02 * sin(i)) + 0.02 * cos(i * seq_along(p0))
    f <- tryCatch(as.numeric(o$fn(p)), error = function(err) NA_real_)
    g <- tryCatch(as.numeric(o$gr(p)), error = function(err) rep(NA_real_, length(p)))
    list(f = f, g = g, b = e$memo$b)
  })
  list(pts = pts, n_newton = e$stats$n_newton, n_inner = e$stats$n_inner)
}
cmp <- function(A, B) {
  fA <- vapply(A$pts, `[[`, 0, "f")
  fB <- vapply(B$pts, `[[`, 0, "f")
  c(f = max(abs(fA - fB) / pmax(1, abs(fB))),
    g = max(vapply(seq_along(A$pts), function(i) max(abs(A$pts[[i]]$g - B$pts[[i]]$g) / pmax(1, abs(B$pts[[i]]$g))), 0)),
    b = max(vapply(seq_along(A$pts), function(i) max(abs(A$pts[[i]]$b - B$pts[[i]]$b)), 0)), na = sum(is.na(fA)))
}
res <- NULL
models <- list(twopl3000 = m2pl, g024 = build_model("g024"), g318 = build_model("g318"), g235 = build_model("g235"))
for (tol in c(1e-8, 1e-12)) {
  options(jaba.torch_inner_tol = tol)
  for (nm in names(models)) {
    set_tt(tt_new)
    A <- run_seq(models[[nm]])
    for (kind in c("tiny", "rand", "neg")) {
      inj$n <- 0L
      inj$hit <- 0L
      set_tt(make_bad(0.2, kind))
      B <- tryCatch(run_seq(models[[nm]]), error = function(e) NULL)
      set_tt(tt_new)
      d <- if (is.null(B)) c(f = NA, g = NA, b = NA, na = NA) else cmp(B, A)
      res <- rbind(res, data.frame(model = nm, tol = tol, kind = kind, calls = inj$n, injected = inj$hit, f_rel = d[["f"]], g_rel = d[["g"]],
        b_abs = d[["b"]], fn_NA = d[["na"]], newton_clean = A$n_newton, newton_bad = if (is.null(B)) NA else B$n_newton))
      print(tail(res, 1), digits = 3)
    }
  }
}
options(jaba.torch_inner_tol = NULL)
write.csv(res, "lab/research/review/taskZ1b/z1b_tt_inject.csv", row.names = FALSE)
# 自然狀況：合成 2PL 用舊 tt()（不 clone）跑 3 次
tt_old <- function(x) torch::torch_tensor(x, dtype = dt64())
environment(tt_old) <- ns
set_tt(tt_new)
A <- run_seq(m2pl, 25L)
for (r in 1:3) {
  set_tt(tt_old)
  B <- run_seq(m2pl, 25L)
  set_tt(tt_new)
  cat("natural old tt, 2PL N 3000, rep", r, ":", format(cmp(B, A), digits = 3), " newton", A$n_newton, B$n_newton, "\n")
}
