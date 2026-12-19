# jaba 語法 → 產生器 → 流程層（advb_setup |> advb_fit）的檢查，N 500
# 用法（在 exp-advb 資料夾）：Rscript tests/check_gen_flow.R [有 lumos 副本的 library] [有對照版 jaba.torch 的 library]
#   a 解的 + MML：目標值對 out/ref_<model>_N500.rds 差 < 1e-2，外層估計值與 SE 差 < 0.01 SE（twopl、a）
#   b 解的 + ELBO、學的 + ELBO（twopl）：兩個後端（R、C++）的目標值差 < 1e-6
#   c 產生器拒絕時 advb_setup() 的訊息帶原因
#   d advb_report()：自然尺度的估計值、標準誤、區間對 ref 的 summary_orig，相對差 < 1e-3（twopl、a、b）
a <- commandArgs(TRUE)
lib_lumos <- if (length(a) >= 1L && nzchar(a[1])) a[1] else Sys.getenv("ADVB_LIB")
lib_ref <- if (length(a) >= 2L && nzchar(a[2])) a[2] else Sys.getenv("ADVB_REF_LIB")
.libPaths(c(lib_lumos, lib_ref, .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
for (f in c("engine", "psi", "post", "tape", "cpp", "flow", "gen")) source(sprintf("R/%s.R", f))
source("from-sead/scripts/bench_models.R")
torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
Sys.setenv(BN = "500")
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
jaba_model <- function(mod) {
  eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), "|> laplace()"))))
}
gen <- function(mod, psi = TRUE) {
  dat <- make_data(mod)$dat
  advb_from_jaba(if (psi) jaba_model(mod) else jaba_model_fixed(mod), dat, inits = model_inits(mod, dat))
}
# 題目參數當固定參數（沒有 ψ 層）：學的 embedding 用
jaba_model_fixed <- function(mod) eval(parse(text = sprintf("jaba(%s)", fill(model_text[[mod]], sprintf("|> integrate(points = %d)", theta_points[[mod]]), ""))))

for (mod in c("twopl", "a", "b")) {
  g <- gen(mod)
  t0 <- proc.time()[[3]]
  fit <- g |> advb_setup() |> advb_fit(se = TRUE)
  el <- proc.time()[[3]] - t0
  ref <- readRDS(sprintf("out/ref_%s_N500.rds", mod))
  th <- setdiff(names(g$par), g$psi)
  est <- unlist(lapply(fit$par[th], as.numeric))
  z <- abs(est - unname(ref$par)) / unname(ref$se)
  zs <- abs(fit$se[seq_along(est)] - unname(ref$se)) / unname(ref$se)
  ok(sprintf("a %s: jaba |> advb_from_jaba() |> advb_setup() |> advb_fit() reaches the reference", mod),
    abs(fit$value - ref$nll) < 1e-2 && max(z) < 0.01 && max(zs) < 0.01,
    sprintf("objective %.6f | reference %.6f | max estimate diff %.5f SE | max SE rel diff %.5f | backend %s | %.1f s", fit$value, ref$nll, max(z), max(zs), fit$backend, el))
  # 自然尺度的報告對現有套件的 summary_orig（估計值、delta method 的標準誤、區間端點）
  rp <- advb_report(fit)
  so <- ref$summary_orig
  # 對照的名稱：參數是 a、a_1、…（make.unique），算出來的量是 R[2,1]。對照不列沒有轉換的參數
  so_var <- ifelse(so$transform == "lkj_corr", so$par, sub("_[0-9]+$", "", so$par))
  ro <- rbind(rp[rp$layer == "outer" & sub("\\[.*", "", rp$par) %in% so_var, ], rp[rp$layer == "derived" & rp$par %in% so$par, ])
  dv <- so$transform == "lkj_corr"
  d <- if (nrow(ro) == nrow(so)) {
    c(max(abs(ro$estimate - so$mean) / (abs(so$mean) + 1e-8)), max(abs(ro$se - so$sd) / so$sd), max(abs(ro$lower - so$q025)[!dv] / so$sd[!dv]), max(abs(ro$upper - so$q975)[!dv] / so$sd[!dv]))
  } else NA
  ok(sprintf("d %s: advb_report() equals the natural-scale summary of the existing package", mod), all(d < 1e-3) && sum(rp$layer != "derived") == nrow(fit$vcov),
    sprintf("rows %d (reference %d) | rel diff estimate %.2e, se %.2e | interval ends %.2e %.2e (in SE) | last: %s %.4f (%.4f)", nrow(ro), nrow(so), d[1], d[2], d[3], d[4], ro$par[nrow(ro)], ro$estimate[nrow(ro)], ro$se[nrow(ro)]))
}

for (cmb in list(c("solved", "elbo"), c("learned", "elbo"))) {
  g <- gen("twopl", psi = cmb[1] == "solved")
  v <- vapply(c("r", "cpp"), \(be) {
    fit <- suppressWarnings(g |> advb_setup(embedding = cmb[1], objective = cmb[2], M = 16L, backend = be) |> advb_fit())
    if (fit$backend != be) NA_real_ else fit$value
  }, numeric(1))
  ok(sprintf("b twopl: %s + %s, R and C++ backends agree", cmb[1], cmb[2]), isTRUE(abs(v[1] - v[2]) < 1e-6 * abs(v[1])), sprintf("R %.6f | C++ %.6f", v[1], v[2]))
}

bad <- advb_from_jaba(jaba({
  mu ~ normal(0, 5)
  y ~ normal(mu, 1)
}), list(y = rnorm(10)))
msg <- tryCatch(advb_setup(bad), error = conditionMessage)
ok("c a refused model gives its reason in advb_setup()", is.character(msg) && grepl("no integrate", msg), msg)
