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


# 機制：逐點比較乾淨與注入後的 f、gr，並記下每次內層求解的 n_floor、gmax
options(jaba.torch_inner_tol = 1e-12)
pts <- lapply(1:15, function(i) m2pl$obj$par * (1 + 0.02 * sin(i)) + 0.02 * cos(i * seq_along(m2pl$obj$par)))
run <- function(ttf) {
  set_tt(ttf)
  o <- torch_laplace_obj(m2pl, m2pl$obj$par)
  e <- environment(o$fn)
  r <- lapply(pts, function(p) list(f = as.numeric(o$fn(p)), g = as.numeric(o$gr(p))))
  set_tt(tt_new)
  list(r = r, tr = do.call(rbind, e$stats$itrace), stall = e$stats$n_stall_stop)
}
A <- run(tt_new)
for (s in c(3, 5, 7, 9)) for (kind in c("tiny", "rand")) {
  set.seed(s)
  B <- run(make_bad(0.2, kind))
  df <- vapply(seq_along(pts), function(i) abs(B$r[[i]]$f - A$r[[i]]$f) / max(1, abs(A$r[[i]]$f)), 0)
  dg <- vapply(seq_along(pts), function(i) max(abs(B$r[[i]]$g - A$r[[i]]$g)) / max(1, max(abs(A$r[[i]]$g))), 0)
  cat(sprintf("seed %d %-4s: max f_rel %.2e at pt %d, max g_rel %.2e | stall stops %d, solves %d, solves with n_floor>0 %d, max gmax %.2e\n",
    s, kind, max(df), which.max(df), max(dg), B$stall, nrow(B$tr), sum(B$tr[, "n_floor"] > 0), max(B$tr[, "gmax"])))
}
