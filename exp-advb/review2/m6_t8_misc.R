# 測試 8：容易出事的輸入。每一項報告行為：正確 / 報錯（訊息） / 靜靜算錯
# 基準：1 維 2PL，N 60，J 8，15 點。真值是暴力積分。「正確」的門檻：值相對差 < 1e-6
source("<repos>/jaba.torch/exp-advb/review2/m6_common.R")
only <- commandArgs(TRUE)      # b12r / b12c / b12t / b12x：會讓 R 當掉的項目，各自在單獨的行程跑
n <- 60L; j <- 8L
s <- sim2pl(n, j, 1L, 81L)
m <- matrix(1, n, j)
a0 <- s$a; b0 <- s$b
truth <- -sum(brute2pl(s$y, m, a0, b0, s$L)$lm)
truth_n <- function(k) -sum(brute2pl(s$y[seq_len(k), , drop = FALSE], m[seq_len(k), , drop = FALSE], a0, b0, s$L)$lm)
nd <- advb_nodes(1L, "mml", points = 15L)
par <- list(a = advb_t(a0), b = advb_t(b0))
data <- list(y = advb_t(s$y), m = advb_t(m))
say("baseline truth %.8f", truth)
probe <- function(name, expr, target = truth) {
  w <- NULL
  v <- withCallingHandlers(tryCatch(expr, error = \(e) paste("ERROR:", conditionMessage(e))), warning = \(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  ws <- if (length(w)) paste(" | warnings:", paste(unique(w), collapse = " / ")) else ""
  if (is.character(v)) return(say("%-62s -> %s%s", name, substr(v, 1, 330), ws))
  f <- if (is.list(v)) v$f else v
  g <- if (is.list(v)) (v$g %||% (if (!is.null(v$g_par)) advb_pack(v$g_par))) else NULL
  rel <- abs(f - target) / max(1, abs(target))      # 目標是 0 時用絕對差
  verdict <- if (!is.finite(f)) "NON-FINITE VALUE, NO ERROR" else if (is.na(target)) "(no target)" else if (rel < 1e-6) "correct" else "SILENT WRONG NUMBER"
  say("%-62s -> value %s | target %.8f | rel %.2e | %s%s%s", name, format(f, digits = 12), target, rel, verdict, if (!is.null(g)) sprintf(" | gradient finite %s (len %d)", all(is.finite(g)), length(g)) else "", ws)
}
# 流程層建出來的引擎在起始值的目標值（optim 的 maxit = 0 仍然會走一步，所以不能看 fit$value）
flow_at <- function(model, p = model$par, ...) { f <- model |> advb_setup() |> advb_fit(maxit = 1L, ...); c(f$engine$eval(lapply(p, \(t) t$to(dtype = advb_dt)))["f"], list(backend = f$backend)) }
R <- function(lj = lj1, dat = data, nn = n, p = par, ...) advb_engine(lj, dat, nn, 1L, nd, ...)$eval(p)
C <- function(lj = lj1, dat = data, p = par, ...) advb_engine_cpp(lj, dat, 1L, nd, p, ...)$eval(p)
probe("0 baseline R", R()); probe("0 baseline C++", C())

cat("\n-- a 單一單位 N = 1 --\n")
d1 <- list(y = advb_t(s$y[1, , drop = FALSE]), m = advb_t(m[1, , drop = FALSE]))
probe("a1 N=1 R", R(dat = d1, nn = 1L), truth_n(1)); probe("a1 N=1 C++", C(dat = d1), truth_n(1))
probe("a2 N=1 R hess", { H <- as.matrix(advb_engine(lj1, d1, 1L, 1L, nd)$hess(par)); list(f = sum(abs(H))) }, NA)
probe("a2 N=1 C++ hess", { H <- as.matrix(advb_engine_cpp(lj1, d1, 1L, nd, par)$hess(par)); list(f = sum(abs(H))) }, NA)
probe("a3 N=1 flow fit(se, units)", { f <- list(lj = lj1, par = par, data = d1, d = 1L) |> advb_setup() |> advb_fit(se = TRUE, units = TRUE); list(f = f$value) }, NA)
probe("a4 N=1 advb_units", { u <- advb_units(lj1, par, d1, 1L, nd); list(f = as.numeric(u$mean)) }, brute2pl(s$y[1, , drop = FALSE], m[1, , drop = FALSE], a0, b0, s$L)$mean[1])
probe("a5 N=2 chunk=1 R", R(dat = lapply(data, \(t) t$narrow(1L, 1L, 2L)), nn = 2L, chunk = 1L), truth_n(2))
probe("a5 N=2 chunk=1 C++", C(dat = lapply(data, \(t) t$narrow(1L, 1L, 2L)), chunk = 1L), truth_n(2))

cat("\n-- b 形狀不對的資料 --\n")
dshort <- list(y = advb_t(s$y), m = advb_t(m[1:50, ]))
probe("b1 mask has 50 rows, y has 60: R (n_unit 60)", R(dat = dshort)); probe("b1 same: C++", C(dat = dshort))
dswap <- list(m = advb_t(m[1:50, ]), y = advb_t(s$y))
probe("b2 first tensor has 50 rows, second 60: C++", C(dat = dswap)); probe("b2 same, against the truth of the first 50 units: C++", C(dat = dswap), truth_n(50))
probe("b2 same: flow layer, engine value at the start", flow_at(list(lj = lj1, par = par, data = dswap, d = 1L, points = 15L)))
probe("b2 same: flow layer, against the 50-unit truth", flow_at(list(lj = lj1, par = par, data = dswap, d = 1L, points = 15L)), truth_n(50))
probe("b2 same: flow layer with units = TRUE, number of unit rows returned", { f <- list(lj = lj1, par = par, data = dswap, d = 1L, points = 15L) |> advb_setup() |> advb_fit(maxit = 1L, units = TRUE); list(f = f$units$mean$shape[1]) }, 60)
probe("b3 R engine told n_unit 40 with 60 rows of data", R(nn = 40L), truth)
probe("b3 (same, against the 40-unit truth)", R(nn = 40L), truth_n(40))
probe("b4 R engine told n_unit 70 with 60 rows", R(nn = 70L))
probe("b5 y is [n, j, 1] instead of [n, j]: R", R(dat = list(y = advb_t(array(s$y, c(n, j, 1L))), m = advb_t(m))))
probe("b5 same: C++", C(dat = list(y = advb_t(array(s$y, c(n, j, 1L))), m = advb_t(m))))
probe("b6 y transposed [j, n] with mask [n, j]: R (n_unit 60)", R(dat = list(y = advb_t(t(s$y)), m = advb_t(m))))
probe("b6 same: C++", C(dat = list(y = advb_t(t(s$y)), m = advb_t(m))))
probe("b7 mask is a vector [j] (not unit-first): R", R(dat = list(y = advb_t(s$y), m = advb_t(rep(1, j)))))
probe("b7 same: C++", C(dat = list(y = advb_t(s$y), m = advb_t(rep(1, j)))))
probe("b8 data are R matrices, not tensors: R engine", R(dat = list(y = s$y, m = m))); probe("b8 same: C++", C(dat = list(y = s$y, m = m)))
probe("b8 same: flow layer (converts)", flow_at(list(lj = lj1, par = par, data = list(y = s$y, m = m), d = 1L, points = 15L)))
probe("b9 lj returns [n, S, 1]: R", R(lj = function(par, u, dat) lj1(par, u, dat)$unsqueeze(3L))); probe("b9 same: C++", C(lj = function(par, u, dat) lj1(par, u, dat)$unsqueeze(3L)))
probe("b10 lj returns [S, n]: R", R(lj = function(par, u, dat) lj1(par, u, dat)$t())); probe("b10 same: C++", C(lj = function(par, u, dat) lj1(par, u, dat)$t()))
probe("b11 d given as 2 but lj uses 1 dimension (u[..,1] only): R", advb_engine(function(par, u, dat) lj1(par, u$narrow(3L, 1L, 1L), dat) - 0.5 * u$narrow(3L, 2L, 1L)$pow(2)$squeeze(3L) - 0.5 * log(2 * pi), data, n, 2L, advb_nodes(2L, "mml", points = 15L))$eval(par))
if ("b12r" %in% only) probe("b12 unnamed parameter list: R", R(p = unname(par)))
if ("b12c" %in% only) probe("b12 same: C++", C(p = unname(par)))
if ("b12t" %in% only) probe("b12 lj with a typo in a parameter name (par$aa): R", R(lj = function(par, u, dat) lj1(list(a = par$aa, b = par$b), u, dat)))
if ("b12x" %in% only) probe("b12 torch itself: tensor * NULL", { x <- torch_tensor(1) * NULL; list(f = 1) }, NA)
if (length(only)) quit("no")
probe("b13 data list unnamed: C++", C(dat = unname(data)))

cat("\n-- c 整數與 float32 張量 --\n")
dint <- list(y = torch_tensor(matrix(as.integer(s$y), n), dtype = torch_long()), m = torch_tensor(matrix(1L, n, j), dtype = torch_long()))
probe("c1 y and mask are int64 tensors: R", R(dat = dint)); probe("c1 same: C++", C(dat = dint))
probe("c1 same: flow fit (se)", { f <- list(lj = lj1, par = par, data = dint, d = 1L, points = 15L) |> advb_setup() |> advb_fit(se = TRUE); list(f = f$value) }, NA)
dbool <- list(y = advb_t(s$y), m = torch_tensor(m > 0))
probe("c2 mask is a bool tensor: R", R(dat = dbool)); probe("c2 same: C++", C(dat = dbool))
d32 <- list(y = torch_tensor(s$y, dtype = torch_float32()), m = torch_tensor(m, dtype = torch_float32()))
probe("c3 data are float32: R", R(dat = d32)); probe("c3 same: C++", C(dat = d32))
p32 <- lapply(par, \(t) t$to(dtype = torch_float32()))
probe("c4 parameters are float32 (data float64): R", R(p = p32)); probe("c4 same: C++", C(p = p32))
probe("c4 same: flow layer", flow_at(list(lj = lj1, par = p32, data = data, d = 1L, points = 15L)))
yna <- matrix(as.integer(s$y), n); yna[7, 3] <- NA
dna <- list(y = torch_tensor(yna, dtype = torch_long()), m = torch_tensor(matrix(1L, n, j), dtype = torch_long()))
say("   (an integer NA becomes %s in an int64 tensor)", format(as.numeric(dna$y[7, 3]$to(dtype = torch_float64())), digits = 6))
probe("c5 integer NA inside an int64 y, mask all 1: R", R(dat = dna)); probe("c5 same: C++", C(dat = dna))
mna <- m; mna[7, 3] <- 0
tr_na <- -sum(brute2pl(s$y, mna, a0, b0, s$L)$lm)
dna2 <- list(y = dna$y, m = advb_t(mna))
probe("c6 integer NA inside an int64 y, masked out: R", R(dat = dna2), tr_na); probe("c6 same: C++", C(dat = dna2), tr_na)
yh <- s$y; yh[7, 3] <- 1e300
probe("c7 masked cell filled with 1e300: R", R(dat = list(y = advb_t(yh), m = advb_t(mna))), tr_na); probe("c7 same: C++", C(dat = list(y = advb_t(yh), m = advb_t(mna))), tr_na)
mm <- m; mm[7, 3] <- NaN
probe("c8 NaN in the mask (given as a tensor): R", R(dat = list(y = data$y, m = torch_tensor(mm, dtype = advb_dt))))
mh <- m; mh[7, 3] <- 0.5
probe("c9 mask value 0.5 (not 0/1): R, vs complete-data truth", R(dat = list(y = data$y, m = advb_t(mh))))

cat("\n-- d 零個元素的參數 --\n")
pz <- c(par, list(e = advb_t(numeric(0))))
probe("d1 a parameter with zero elements: R", R(p = pz)); probe("d1 same: C++", C(p = pz))
probe("d1 same: R hess", { H <- advb_engine(lj1, data, n, 1L, nd)$hess(pz); list(f = H$shape[1]) }, 16)
probe("d1 same: C++ hess", { H <- advb_engine_cpp(lj1, data, 1L, nd, pz)$hess(pz); list(f = H$shape[1]) }, 16)
probe("d1 same: flow fit (se, units)", { f <- list(lj = lj1, par = pz, data = data, d = 1L, points = 15L) |> advb_setup() |> advb_fit(se = TRUE, units = TRUE); list(f = length(f$se)) }, 16)
ljz <- function(par, u, dat) lj1(par, u, dat) + par$e$sum()
probe("d2 zero-element parameter used in lj (sum of empty): R", R(lj = ljz, p = pz)); probe("d2 same: C++", C(lj = ljz, p = pz))
probe("d3 a parameter lj never uses (1 element): R", R(p = c(par, list(k = advb_t(2))))); probe("d3 same: C++", C(p = c(par, list(k = advb_t(2)))))
probe("d3 same: flow fit(se = TRUE): singular information", { f <- list(lj = lj1, par = c(par, list(k = advb_t(2))), data = data, d = 1L, points = 15L) |> advb_setup() |> advb_fit(se = TRUE); list(f = max(f$se)) }, NA)
probe("d3 same: advb_se() on the R engine", { e <- advb_engine(lj1, data, n, 1L, nd); list(f = max(advb_se(e, c(par, list(k = advb_t(2))))$se)) }, NA)

cat("\n-- e NaN / Inf 的起始值 --\n")
say("   advb_t() on a NaN: %s", try_msg(advb_t(c(1, NaN))))
pn <- list(a = torch_tensor(replace(a0, 2, NaN), dtype = advb_dt), b = advb_t(b0))
probe("e1 NaN in a start value: R eval", R(p = pn)); probe("e1 same: C++ eval", C(p = pn))
probe("e1 same: flow fit", { f <- list(lj = lj1, par = pn, data = data, d = 1L, points = 15L) |> advb_setup() |> advb_fit(se = TRUE); list(f = f$value) }, NA)
probe("e1 same: advb_optim on the R engine", { f <- advb_optim(advb_engine(lj1, data, n, 1L, nd), pn); list(f = f$value) }, NA)
pinf <- list(a = torch_tensor(replace(a0, 2, Inf), dtype = advb_dt), b = advb_t(b0))
probe("e2 Inf in a start value: R eval", R(p = pinf)); probe("e2 same: C++ eval", C(p = pinf))
pbig <- list(a = advb_t(a0 * 1e4), b = advb_t(b0))
probe("e3 a = 1e4 x true (huge but finite): R eval", R(p = pbig), NA); probe("e3 same: C++ eval", C(p = pbig), NA)
pneg <- list(a = advb_t(-a0), b = advb_t(b0))
probe("e4 negative a: R eval", R(p = pneg), -sum(brute2pl(s$y, m, -a0, b0, s$L)$lm)); probe("e4 same: C++", C(p = pneg), -sum(brute2pl(s$y, m, -a0, b0, s$L)$lm))
ljn <- function(par, u, dat) lj1(par, u, dat) + torch_log(par$a[1] - 100)
probe("e5 lj returns NaN everywhere (log of a negative number): R", R(lj = ljn)); probe("e5 same: C++", C(lj = ljn))
ljn2 <- function(par, u, dat) lj1(par, u, dat) + torch_log(dat$y[, 1] - 0.5)$unsqueeze(2L) * 0
probe("e6 lj is NaN for the units with y1 = 0 only: R", R(lj = ljn2)); probe("e6 same: C++", C(lj = ljn2))

cat("\n-- f 其他 --\n")
probe("f2b advb_units with chunk = 2.5: posterior mean of unit 3", { u <- advb_units(lj1, par, data, 1L, nd, chunk = 2.5); list(f = as.numeric(u$mean[3, 1])) }, brute2pl(s$y, m, a0, b0, s$L)$mean[3])
probe("f2b advb_units with chunk = 2.5: max abs diff from brute force over all units", { u <- advb_units(lj1, par, data, 1L, nd, chunk = 2.5); list(f = max(abs(as.numeric(u$mean) - brute2pl(s$y, m, a0, b0, s$L)$mean[, 1]))) }, 0)
probe("f2c flow fit, backend r, chunk = 60 / 8 = 7.5: engine value at the start", { f <- list(lj = lj1, par = par, data = data, d = 1L, points = 15L) |> advb_setup(backend = "r") |> advb_fit(maxit = 1L, chunk = 60 / 8); f$engine$eval(par)["f"] })
probe("f2c flow fit, backend cpp, chunk = 7.5, units = TRUE: max abs diff of unit means at the start values", { u <- advb_units(lj1, par, data, 1L, nd, chunk = 7.5); list(f = max(abs(as.numeric(u$mean) - brute2pl(s$y, m, a0, b0, s$L)$mean[, 1]))) }, 0)
probe("f1 chunk = 0: R", R(chunk = 0L)); probe("f1 chunk = 0: C++", C(chunk = 0L))
probe("f2 chunk = 2.5 (not an integer): R", R(chunk = 2.5)); probe("f2 same: C++", C(chunk = 2.5))
probe("f3 points = 1 with objective mml equals laplace: R", { x <- advb_engine(lj1, data, n, 1L, advb_nodes(1L, "mml", points = 1L))$eval(par)$f; y <- advb_engine(lj1, data, n, 1L, advb_nodes(1L, "laplace"))$eval(par)$f; list(f = x - y) }, 0)
probe("f4 points = 2: R", advb_engine(lj1, data, n, 1L, advb_nodes(1L, "mml", points = 2L))$eval(par), NA)
probe("f5 points = 151: C++", advb_engine_cpp(lj1, data, 1L, advb_nodes(1L, "mml", points = 151L), par)$eval(par))
probe("f5 points = 301: C++", advb_engine_cpp(lj1, data, 1L, advb_nodes(1L, "mml", points = 301L), par)$eval(par))
probe("f6 lj without a prior on u, a unit with all items missing: R", { mz <- m; mz[5, ] <- 0
  advb_engine(function(par, u, dat) lj1(par, u, dat) + 0.5 * u$pow(2)$sum(dim = 3L), list(y = data$y, m = advb_t(mz)), n, 1L, nd)$eval(par) }, NA)
probe("f6 same: C++", { mz <- m; mz[5, ] <- 0
  advb_engine_cpp(function(par, u, dat) lj1(par, u, dat) + 0.5 * u$pow(2)$sum(dim = 3L), list(y = data$y, m = advb_t(mz)), 1L, nd, par)$eval(par) }, NA)
probe("f7 the same engine object evaluated twice gives the same value: R", { e <- advb_engine(lj1, data, n, 1L, nd); x <- e$eval(par)$f; e$eval(lapply(par, \(t) t + 1)); list(f = e$eval(par)$f - x) }, 0)
probe("f7 same: C++", { e <- advb_engine_cpp(lj1, data, 1L, nd, par); x <- e$eval(par)$f; e$eval(lapply(par, \(t) t + 1)); list(f = e$eval(par)$f - x) }, 0)
probe("f8 C++ engine recorded at one par, evaluated with par in another order", { e <- advb_engine_cpp(lj1, data, 1L, nd, par); e$eval(par[c("b", "a")]) })
probe("f9 C++ engine built with data A, then the caller's tensor is modified in place", { dd <- list(y = data$y$clone(), m = data$m$clone()); e <- advb_engine_cpp(lj1, dd, 1L, nd, par); dd$y$zero_(); e$eval(par) })
probe("f10 lj reads the shape of u in R (u$shape[2] in a reshape): C++", C(lj = function(par, u, dat) { eta <- (u * par$a - par$b)$reshape(c(u$shape[1], u$shape[2], 8L)); (dat$m$unsqueeze(2L) * (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta)))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi) }))
