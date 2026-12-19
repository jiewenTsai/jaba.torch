# 測試 1、5、6：遮罩的遺漏資料（10%、40%、整個單位全遺漏），1 維與 2 維 2PL
# 門檻（先定）：
#   T1a 引擎對引擎：值相對差 < 1e-6，梯度相對差 < 1e-6，Hessian 相對差 < 1e-6
#   T1b 對暴力積分（梯形 2001 點 1 維 / 241x241 2 維，[-8,8]）：31 點（1 維）或 21 點（2 維）時值相對差 < 1e-5；並報告隨點數下降
#   T1c 暴力積分自己的誤差：兩種格點相對差 < 1e-9
#   T5  eng$hess 對梯度的中央差分 Hessian：相對差（除以最大元素）< 1e-5；資訊矩陣要正定
#   T6  單位後驗（advb_units，21 點）對暴力積分：平均與標準差絕對差 < 1e-4；全遺漏單位：平均 0、標準差 1，絕對差 < 1e-8
#       advb_fit(units = TRUE)：全遺漏單位的 mean = 0、sd = 1（絕對差 < 1e-6）
source("<repos>/jaba.torch/exp-advb/review2/m6_common.R")
run <- function(d, miss, n = 200L, j = 12L, seed = 11L, n_all = 5L) {
  tag <- sprintf("[d=%d miss=%.0f%% +%d all-missing units]", d, 100 * miss, n_all)
  s <- sim2pl(n, j, d, seed)
  set.seed(seed + 100L)
  m <- matrix(as.numeric(runif(n * j) > miss), n)
  all_miss <- c(1L, 77L, 78L, n - 1L, n)[seq_len(n_all)]     # 包含第一個、相鄰的、最後一個
  m[all_miss, ] <- 0
  yf <- s$y
  yf[m == 0] <- 7                                           # 填一個明顯不合法的有限數字：遮罩若沒生效，值會差很多
  lj <- if (d == 1L) lj1 else make_lj2(s$L)
  data <- list(y = advb_t(yf), m = advb_t(m))
  par <- list(a = advb_t(s$a * 0.9), b = advb_t(s$b * 0.8))
  a0 <- s$a * 0.9; b0 <- s$b * 0.8
  say("%s observed cells %d of %d | units with <=2 observed items: %d", tag, sum(m), n * j, sum(rowSums(m) <= 2))
  G1 <- if (d == 1L) 2001L else 241L
  G2 <- if (d == 1L) 3001L else 321L
  bt <- brute2pl(s$y, m, a0, b0, s$L, G = G1)
  bt2 <- brute2pl(s$y, m, a0, b0, s$L, G = G2)
  truth <- -sum(bt$lm)
  ok(paste(tag, "T1c brute force self-check"), abs(truth - (-sum(bt2$lm))) / abs(truth) < 1e-9, sprintf("truth %.10f | rel diff between grids %.2e", truth, abs(truth + sum(bt2$lm)) / abs(truth)))
  ok(paste(tag, "brute: all-missing units have log marginal 0"), max(abs(bt$lm[all_miss])) < 1e-9, sprintf("max |lm| %.2e", max(abs(c(0, bt$lm[all_miss])))))
  pts <- if (d == 1L) c(3L, 5L, 9L, 15L, 21L, 31L) else c(3L, 5L, 9L, 15L, 21L)
  for (q in pts) {
    nd <- advb_nodes(d, "mml", points = q)
    r <- tryCatch(cmp_eng(lj, data, n, d, nd, par, chunk_r = 64L, chunk_c = 37L, hess = (q == 9L)), error = \(e) conditionMessage(e))
    if (is.character(r)) { ok(sprintf("%s points %d", tag, q), FALSE, r); next }
    say("%s points %2d | R %.10f | C++ %.10f | R-vs-C++ value rel %.2e grad rel %.2e | R vs brute rel %.2e | C++ vs brute rel %.2e", tag, q, r$fr, r$fc, r$vrel, r$grel,
      abs(r$fr - truth) / abs(truth), abs(r$fc - truth) / abs(truth))
    ok(sprintf("%s T1a engine vs engine, points %d", tag, q), r$vrel < 1e-6 && r$grel < 1e-6, sprintf("value rel %.2e | grad rel %.2e", r$vrel, r$grel))
    if (q == 9L) {
      ok(sprintf("%s T1a Hessian R vs C++, points 9", tag), r$hrel < 1e-6, sprintf("rel %.2e (scale %.2f)", r$hrel, max(abs(r$Hc))))
      x0 <- advb_pack(par)
      Hfd <- fd_hess(\(x) r$ec$eval(advb_unpack(x, par))$g, x0)
      ev <- eigen(r$Hc, symmetric = TRUE, only.values = TRUE)$values
      ok(sprintf("%s T5 hess vs finite-difference Hessian of the gradient", tag), md(Hfd, r$Hc) / max(abs(r$Hc)) < 1e-5 && md(Hfd, r$Hr) / max(abs(r$Hr)) < 1e-5,
        sprintf("C++ rel %.2e | R rel %.2e | min eigenvalue %.4f (at the start value, not the estimate)", md(Hfd, r$Hc) / max(abs(r$Hc)), md(Hfd, r$Hr) / max(abs(r$Hr)), min(ev)))
    }
    if (q == max(pts)) ok(sprintf("%s T1b vs brute force at %d points", tag, q), abs(r$fr - truth) / abs(truth) < 1e-5 && abs(r$fc - truth) / abs(truth) < 1e-5,
      sprintf("R rel %.2e | C++ rel %.2e", abs(r$fr - truth) / abs(truth), abs(r$fc - truth) / abs(truth)))
  }
  # 梯度對暴力積分的差分（獨立於兩個引擎）
  nd <- advb_nodes(d, "mml", points = if (d == 1L) 31L else 21L)
  gc <- advb_engine_cpp(lj, data, d, nd, par)$eval(par)$g
  fb <- function(x) -sum(brute2pl(s$y, m, x[1:j], x[j + 1:j], s$L, G = if (d == 1L) 2001L else 161L)$lm)
  x0 <- c(a0, b0)
  idx <- c(1L, 5L, j + 2L, 2L * j)
  gb <- vapply(idx, \(i) (fb(replace(x0, i, x0[i] + 1e-5)) - fb(replace(x0, i, x0[i] - 1e-5))) / 2e-5, 0)
  ok(paste(tag, "T1b gradient (4 elements) vs finite difference of brute force, tol 1e-5 relative"), md(gb, gc[idx]) / (1 + max(abs(gc))) < 1e-5, sprintf("max diff %.2e (gradient scale %.2f)", md(gb, gc[idx]), max(abs(gc))))
  # T6 單位後驗
  u <- tryCatch(advb_units(lj, par, data, d, nd, chunk = 64L), error = \(e) conditionMessage(e))
  if (is.character(u)) ok(paste(tag, "T6 advb_units"), FALSE, u) else {
    um <- as.matrix(u$mean); us <- as.matrix(u$sd)
    ok(paste(tag, "T6 unit posterior mean and sd vs brute force"), md(um, bt$mean) < 1e-4 && md(us, bt$sd) < 1e-4, sprintf("mean max diff %.2e | sd max diff %.2e", md(um, bt$mean), md(us, bt$sd)))
    ok(paste(tag, "T6 all-missing units: mean 0, sd 1 (plug-in)"), max(abs(um[all_miss, ])) < 1e-8 && max(abs(us[all_miss, ] - 1)) < 1e-8,
      sprintf("max |mean| %.2e | max |sd - 1| %.2e", max(abs(um[all_miss, ])), max(abs(us[all_miss, ] - 1))))
  }
  list(lj = lj, par = par, data = data, d = d, all_miss = all_miss, s = s, m = m, tag = tag)
}
res <- list()
for (d in 1:2) for (miss in c(0.1, 0.4)) res[[length(res) + 1L]] <- run(d, miss)

# 經流程層擬合（se = TRUE、units = TRUE），40% 遺漏加全遺漏單位
for (k in c(2L, 4L)) {
  r <- res[[k]]
  t0 <- proc.time()[[3]]
  fit <- tryCatch(list(lj = r$lj, par = r$par, data = r$data, d = r$d, points = if (r$d == 1L) 21L else 9L) |> advb_setup() |> advb_fit(se = TRUE, units = TRUE), error = \(e) conditionMessage(e))
  if (is.character(fit)) { ok(paste(r$tag, "flow fit"), FALSE, fit); next }
  um <- as.matrix(fit$units$mean); us <- as.matrix(fit$units$sd); up <- as.matrix(fit$units$sd_plugin)
  say("%s flow fit: value %.6f | conv %d | backend %s | max SE %.3f | %.1f s", r$tag, fit$value, fit$convergence, fit$backend, max(fit$se), proc.time()[[3]] - t0)
  ok(paste(r$tag, "T6 flow: all-missing units mean 0, sd 1"), max(abs(um[r$all_miss, ])) < 1e-6 && max(abs(us[r$all_miss, ] - 1)) < 1e-6,
    sprintf("max |mean| %.2e | max |sd-1| %.2e | plug-in max |sd-1| %.2e", max(abs(um[r$all_miss, ])), max(abs(us[r$all_miss, ] - 1)), max(abs(up[r$all_miss, ] - 1))))
  # 擬合值對暴力積分的目標：在估計值上
  ah <- as.numeric(fit$par$a); bh <- as.numeric(fit$par$b)
  bt <- brute2pl(r$s$y, r$m, ah, bh, r$s$L, G = if (r$d == 1L) 2001L else 241L)
  ok(paste(r$tag, "flow: fitted objective vs brute force at the estimate (tol 1e-5 d=1 with 21 pts; report only for d=2 with 9 pts)"), r$d == 2L || abs(fit$value + sum(bt$lm)) / abs(fit$value) < 1e-5,
    sprintf("fit %.8f | brute %.8f | rel %.2e", fit$value, -sum(bt$lm), abs(fit$value + sum(bt$lm)) / abs(fit$value)))
  ok(paste(r$tag, "T6 flow: unit means vs brute force at the estimate (tol 1e-3 for d=2 at 9 pts, 1e-4 for d=1)"), md(um, bt$mean) < if (r$d == 1L) 1e-4 else 1e-3, sprintf("mean max diff %.2e | plug-in sd max diff %.2e | total sd >= plug-in: %s",
    md(um, bt$mean), md(up, bt$sd), all(us >= up - 1e-12)))
  ev <- eigen(solve(fit$vcov), symmetric = TRUE, only.values = TRUE)$values
  say("%s information matrix at the estimate: min eigenvalue %.4f, max %.2f", r$tag, min(ev), max(ev))
}
