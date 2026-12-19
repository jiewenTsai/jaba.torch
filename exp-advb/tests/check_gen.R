# 產生器（R/gen.R）的檢查，第一階段：五個基準模式，N 500
# 用法（在 exp-advb 資料夾）：BN=500 Rscript tests/check_gen.R [有 lumos 副本的 library] [有對照版 jaba.torch 的 library]
#   a 產生的目標函數 = 手寫的（bench/models.R），起始值與擾動點，相對差 < 1e-8（C++ 引擎；rasch、grm 另用 R 引擎）
#   b 完整擬合：目標值對 out/ref_<model>_N500.rds 的 nll 差 < 1e-2，外層估計值差 < 0.01 SE
#   c lumos 的逐列算法：rows: in use、rows: accurate（訊息在 stderr，所以另開一個行程抓）
#   d 不平衡資料（隨機丟掉 20% 的列）：對現有套件自己的目標函數（objective_from_prog，sead = TRUE），兩個點，相對差 < 1e-6
# 參數的對應：產生的參數就是 jaba.torch 的未受限向量依變數切開（名稱相同）。手寫版只有兩處不同：
#   相關 R（手寫）= R_cpc（產生）/ 2，因為手寫用 r = tanh(R)，jaba.torch 用 r = 2·logistic(R_cpc) − 1 = tanh(R_cpc / 2)
#   grm 的 cut：手寫是 [J, 3] 的矩陣，產生的是行優先攤平的向量
a <- commandArgs(TRUE)
lib_lumos <- if (length(a) >= 1L && nzchar(a[1])) a[1] else Sys.getenv("ADVB_LIB")
lib_ref <- if (length(a) >= 2L && nzchar(a[2])) a[2] else Sys.getenv("ADVB_REF_LIB")
.libPaths(c(lib_lumos, lib_ref, .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
source("R/engine.R")
source("R/cpp.R")
source("R/gen.R")
source("from-sead/scripts/bench_models.R")
source("bench/models.R")
torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
if (!nzchar(Sys.getenv("BN"))) Sys.setenv(BN = "500")
models <- c("rasch", "twopl", "grm", "a", "b")
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
jaba_model <- function(mod) {
  eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
}
drop_rows <- function(dat, frac = 0.2, seed = 11L) {
  set.seed(seed)
  keep <- sort(sample.int(length(dat$y), round((1 - frac) * length(dat$y))))
  for (nm in c("y", "person", "item", "rater")) if (!is.null(dat[[nm]])) dat[[nm]] <- dat[[nm]][keep]
  dat
}
build <- function(mod, latent = "own", unbalanced = FALSE) {
  dat <- make_data(mod)$dat
  if (unbalanced) dat <- drop_rows(dat)
  prog <- jaba.torch:::jaba_torch_program(jaba_model(mod), dat, inits = model_inits(mod, dat), bayes = FALSE)
  prog$meta$unit_cache <- new.env(parent = emptyenv())
  list(dat = dat, prog = prog, g = advb_from_jaba(prog, latent = latent))
}
engine <- function(m) advb_engine_cpp(m$lj, m$data, m$d, advb_nodes(m$d, "mml", points = m$points), m$par, psi = m$psi, chunk = 2000L, prior = m$prior)
perturb <- function(par, seed = 3L, sd = 0.1) {
  set.seed(seed)
  lapply(par, \(t) t + advb_t(rnorm(t$numel(), 0, sd)))
}

# 子行程：只印 lumos 的逐列訊息（c 用）
if (length(a) >= 4L && a[3] == "rows") {
  b <- build(a[4], unbalanced = length(a) >= 5L && a[5] == "unbalanced")
  Sys.setenv(LUMOS_UM_ROWS_INFO = "1")
  invisible(engine(b$g)$eval(b$g$par))
  quit(save = "no")
}

for (mod in models) {
  # ---- a ----
  lat <- if (mod %in% c("a", "b")) "std" else "own"
  b <- build(mod, lat)
  g <- b$g
  if (!advb_gen_ok(g)) {
    ok(sprintf("a %s: generated", mod), FALSE, attr(g, "why"))
    next
  }
  h <- advb_model(mod, b$dat)
  to_hw <- function(p) {
    out <- list()
    for (nm in names(h$par)) {
      src <- if (nm == "R") p$R_cpc * 0.5 else p[[nm]]
      out[[nm]] <- if (nm == "cut") advb_t(matrix(as.numeric(src), b$dat$J, 3L)) else src$reshape(h$par[[nm]]$shape)
    }
    out
  }
  # 手寫版的梯度換到產生版的參數：只有 R 差一個 1/2
  g_scale <- unlist(lapply(setdiff(names(g$par), g$psi), \(nm) rep(if (nm == "R_cpc") 0.5 else 1, g$par[[nm]]$numel())))
  eg <- engine(g)
  eh <- engine(h)
  pts <- list(start = g$par, perturbed = perturb(g$par))
  rel <- numeric()
  gd <- numeric()
  for (nm in names(pts)) {
    rg <- eg$eval(pts[[nm]])
    rh <- eh$eval(to_hw(pts[[nm]]))
    rel[nm] <- abs(rg$f - rh$f) / abs(rh$f)
    gd[nm] <- max(abs(rg$g - rh$g * g_scale)) / (1 + max(abs(rg$g)))
  }
  ok(sprintf("a %s: objective equals the hand-written model (C++ engine, latent = \"%s\")", mod, lat), all(rel < 1e-8) && all(gd < 1e-6),
    sprintf("rel diff %.2e (start) %.2e (perturbed) | gradient rel diff %.2e %.2e | value at start %.6f", rel[1], rel[2], gd[1], gd[2], eg$eval(g$par, grad = FALSE)$f))
  if (lat == "std") {
    # 參考：θ 用自己的尺度（預設）時和手寫版的差。2 維時節點轉了一個角度，不會完全相同
    go <- build(mod, "own")$g
    eo <- engine(go)
    r2 <- vapply(pts, \(p) abs(eo$eval(p, grad = FALSE)$f - eh$eval(to_hw(p), grad = FALSE)$f) / abs(eh$eval(to_hw(p), grad = FALSE)$f), numeric(1))
    cat(sprintf("INFO a %s: latent = \"own\" against the hand-written model: rel diff %.2e (start) %.2e (perturbed)\n", mod, r2[1], r2[2]))
  }
  if (mod %in% c("rasch", "grm")) {
    # R 引擎：全部參數當一般參數（不做 ψ 的 Laplace），比聯合目標與梯度
    nodes <- advb_nodes(g$d, "mml", points = g$points)
    er <- advb_engine(g$lj, g$data, g$n_unit, g$d, nodes, chunk = 250L, prior = g$prior)$eval(pts$perturbed)
    hr <- advb_engine(h$lj, h$data, g$n_unit, h$d, nodes, chunk = 250L, prior = h$prior)$eval(to_hw(pts$perturbed))
    ok(sprintf("a %s: objective equals the hand-written model (R engine, psi held at the point)", mod), abs(er$f - hr$f) < 1e-8 * abs(hr$f),
      sprintf("rel diff %.2e | values %.6f %.6f", abs(er$f - hr$f) / abs(hr$f), er$f, hr$f))
  }

  # ---- b ----
  g <- if (lat == "std") go else g
  eg <- if (lat == "std") eo else eg
  t0 <- proc.time()[[3]]
  fit <- advb_optim_cpp(eg, g$par)
  t_fit <- proc.time()[[3]] - t0
  ref <- readRDS(sprintf("out/ref_%s_N%s.rds", mod, Sys.getenv("BN")))
  th <- setdiff(names(g$par), g$psi)
  est <- unlist(lapply(fit$par[th], as.numeric))
  z <- abs(est - unname(ref$par)) / unname(ref$se)
  ok(sprintf("b %s: fit reaches the reference (latent = \"own\")", mod), abs(fit$value - ref$nll) < 1e-2 && max(z) < 0.01,
    sprintf("objective %.6f | reference nll %.6f | diff %.2e | max estimate diff %.5f SE (%s) | conv %d | %d evals | %.1f s", fit$value, ref$nll, fit$value - ref$nll,
      max(z), names(ref$par)[which.max(z)], fit$convergence, fit$counts[[1]], t_fit))

  # ---- c ----
  out <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), c("tests/check_gen.R", lib_lumos, lib_ref, "rows", mod), stdout = TRUE, stderr = TRUE))
  ln <- grep("unit marginal rows", out, value = TRUE)
  ok(sprintf("c %s: lumos takes the Hessian in psi row by row", mod), any(grepl("rows: in use", ln)) && any(grepl("rows: accurate", ln)) && !any(grepl("rows: (?!in use|accurate)", ln, perl = TRUE)),
    paste(unique(sub("unit marginal ", "", ln)), collapse = "; "))
}

# ---- d ----
for (mod in c("rasch", "b")) {
  b <- build(mod, unbalanced = TRUE)
  g <- b$g
  if (!advb_gen_ok(g)) {
    ok(sprintf("d %s: generated from unbalanced data", mod), FALSE, attr(g, "why"))
    next
  }
  o <- jaba.torch:::objective_from_prog(b$prog, points = g$points)
  eg <- engine(g)
  th <- setdiff(names(g$par), g$psi)
  p2 <- g$par
  p2[th] <- perturb(g$par[th])
  rel <- numeric()
  gd <- numeric()
  for (p in list(g$par, p2)) {
    pv <- unlist(lapply(p[th], as.numeric))
    rg <- eg$eval(p)
    fo <- o$fn(pv)
    rel <- c(rel, abs(rg$f - fo) / abs(fo))
    gd <- c(gd, max(abs(rg$g - o$gr(pv))) / (1 + max(abs(rg$g))))
  }
  per <- table(table(b$dat$person))
  ok(sprintf("d %s: unbalanced data, objective equals the existing package", mod), all(rel < 1e-6) && all(gd < 1e-5),
    sprintf("rel diff %.2e (start) %.2e (perturbed) | gradient rel diff %.2e %.2e | rows per unit %d to %d, padded to %s | package engine: %s", rel[1], rel[2], gd[1], gd[2],
      min(as.integer(names(per))), max(as.integer(names(per))), paste(g$info$rows_max, collapse = " and "), o$env$sead_state$engine %||% "?"))
  out <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), c("tests/check_gen.R", lib_lumos, lib_ref, "rows", mod, "unbalanced"), stdout = TRUE, stderr = TRUE))
  ln <- grep("unit marginal rows", out, value = TRUE)
  ok(sprintf("c %s (unbalanced): lumos takes the Hessian in psi row by row", mod), any(grepl("rows: in use", ln)) && any(grepl("rows: accurate", ln)) && !any(grepl("rows: (?!in use|accurate)", ln, perl = TRUE)),
    paste(unique(sub("unit marginal ", "", ln)), collapse = "; "))
}

# ---- 拒絕：不支援的模式回傳空的 list 與原因，不丟錯 ----
dat <- make_data("rasch")$dat
r1 <- advb_from_jaba(jaba({
  b ~ normal(0, 3, dim = J)
  y ~ bernoulli(logit = -b[item])
}), dat)
ok("e a model without integrate() is refused with a reason", !advb_gen_ok(r1) && is.character(attr(r1, "why")), attr(r1, "why") %||% "")
