# 測試 7：經產生器（advb_from_jaba）。不平衡的 jaba 2PL（隨機丟 30% 的列，另外 3 個人的列全部丟掉）；
# 兩種結果（bernoulli 作答 + normal 反應時間）共用一個潛在變項
# 門檻（先定）：
#   T7a 對現有套件 objective_from_prog（同樣的點數，起始值與擾動點）：值相對差 < 1e-8，梯度相對差 < 1e-6
#   T7b R 引擎對 C++ 引擎：值相對差 < 1e-8，梯度相對差 < 1e-6
#   T7c 對純 R 的暴力積分（21 點）：值相對差 < 1e-6
#   T7d 經流程層擬合（se、units）：收斂、目標值低於起點、SE 有限；沒有任何列的 3 個人後驗平均 0、標準差 1（絕對差 < 1e-6）
source("<repos>/jaba.torch/exp-advb/review2/m6_common.R")
suppressMessages({library(jaba); library(jaba.torch)})
source("R/gen.R")
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
brute1 <- function(ljR, G = 4001L, lim = 8) {
  g <- seq(-lim, lim, length.out = G); h <- g[2] - g[1]
  lw <- rep(log(h), G); lw[c(1, G)] <- log(h / 2)
  apply(sweep(ljR(g), 2, lw, `+`), 1, lse)
}
set.seed(71)
n <- 200L; J <- 6L
person <- rep(seq_len(n), J); item <- rep(seq_len(J), each = n)
th <- rnorm(n)
a_t <- runif(J, 0.8, 2); d_t <- rnorm(J, 0, 0.8); mu_t <- c(-0.5, 0, 0.3, 0.6, 1, 0.2)
y <- rbinom(n * J, 1, plogis(a_t[item] * th[person] + d_t[item]))
tt <- mu_t[item] - 0.5 * th[person] + 0.6 * rnorm(n * J)
gone <- c(1L, 100L, n)
keep <- runif(n * J) > 0.3 & !(person %in% gone)
keep_t <- runif(n * J) > 0.3 & !(person %in% gone) & !(person %in% 11:20)    # 第 11 到 20 人只有作答，沒有反應時間
say("rows kept: y %d of %d | t %d | persons with no y rows: %d | persons with a single y row: %d", sum(keep), n * J, sum(keep_t), sum(tabulate(person[keep], n) == 0), sum(tabulate(person[keep], n) == 1))
cases <- list(
  "unbalanced 2PL" = list(m = jaba({
    a ~ lognormal(0, 1, dim = J)
    d ~ normal(0, 5, dim = J)
    z ~ quadrature(normal(0, 1, dim = n))
    y ~ bernoulli(logit = a[item] * z[person] + d[item])
  }), dat = list(person = person[keep], item = item[keep], y = y[keep], n = n, J = J)),
  "bernoulli + normal RT, one latent, unbalanced" = list(m = jaba({
    a ~ lognormal(0, 1, dim = J)
    d ~ normal(0, 5, dim = J)
    mu ~ normal(0, 5, dim = J)
    lam ~ normal(0, 2)
    s ~ half_normal(2)
    z ~ quadrature(normal(0, 1, dim = n))
    y ~ bernoulli(logit = a[item] * z[person] + d[item])
    t ~ normal(mu[item_t] + lam * z[person_t], s)
  }), dat = list(person = person[keep], item = item[keep], y = y[keep], person_t = person[keep_t], item_t = item[keep_t], t = tt[keep_t], n = n, J = J),
    inits = list(lam = -0.3))
)
for (nm in names(cases)) {
  cs <- cases[[nm]]
  tag <- sprintf("[%s]", nm)
  r <- tryCatch({
    prog <- jaba.torch:::jaba_torch_program(cs$m, cs$dat, inits = cs$inits %||% list(), bayes = FALSE)
    prog$meta$unit_cache <- new.env(parent = emptyenv())
    g <- advb_from_jaba(prog)
    if (!advb_gen_ok(g)) stop("refused: ", attr(g, "why"))
    say("%s generated: d %d | points %d | units %d | psi '%s' | parameters %s | data shapes %s", tag, g$d, g$points, g$n_unit, paste(g$psi, collapse = ","), paste(names(g$par), collapse = ","),
      paste(vapply(g$data, \(t) paste(t$shape, collapse = "x"), ""), collapse = " "))
    o <- suppressWarnings(suppressMessages(jaba.torch:::objective_from_prog(prog, points = g$points)))
    nd <- advb_nodes(g$d, "mml", points = g$points)
    ec <- advb_engine_cpp(g$lj, g$data, g$d, nd, g$par, psi = g$psi, chunk = 2000L, prior = g$prior)
    er <- advb_engine(g$lj, g$data, g$n_unit, g$d, nd, chunk = 67L, prior = g$prior)
    p0 <- unname(o$par)
    set.seed(3L)
    for (p in list(p0, p0 + rnorm(length(p0), 0, 0.15))) {
      par <- advb_unpack(p, g$par)
      fo <- suppressWarnings(o$fn(p)); go <- suppressWarnings(o$gr(p))
      rc <- ec$eval(par); rr <- er$eval(par)
      ok(paste(tag, "T7a C++ engine vs the existing package"), abs(rc$f - fo) / abs(fo) < 1e-8 && md(rc$g, go) / (1 + max(abs(go))) < 1e-6, sprintf("value %.8f vs %.8f | rel %.2e | grad rel %.2e", rc$f, fo, abs(rc$f - fo) / abs(fo), md(rc$g, go) / (1 + max(abs(go)))))
      ok(paste(tag, "T7b R engine vs C++ engine"), abs(rc$f - rr$f) / abs(rc$f) < 1e-8 && md(rc$g, advb_pack(rr$g_par)) / (1 + max(abs(rc$g))) < 1e-6, sprintf("value rel %.2e | grad rel %.2e", abs(rc$f - rr$f) / abs(rc$f), md(rc$g, advb_pack(rr$g_par)) / (1 + max(abs(rc$g)))))
      # 暴力積分：用自然尺度的參數值，自己從長格式資料算
      nat <- lapply(g$natural(par), \(t) as.numeric(t)); names(nat) <- names(g$natural(par))
      D <- cs$dat
      ljR <- function(gr) {
        out <- matrix(rep(dnorm(gr, log = TRUE), each = n), n)
        for (k in seq_along(D$y)) { eta <- nat$a[D$item[k]] * gr + nat$d[D$item[k]]; out[D$person[k], ] <- out[D$person[k], ] + D$y[k] * eta - log1pexp(eta) }
        if (!is.null(D$t)) for (k in seq_along(D$t)) out[D$person_t[k], ] <- out[D$person_t[k], ] + dnorm(D$t[k], nat$mu[D$item_t[k]] + nat$lam * gr, nat$s, log = TRUE)
        out
      }
      truth <- -sum(brute1(ljR))
      f21 <- advb_engine_cpp(g$lj, g$data, g$d, advb_nodes(g$d, "mml", points = 21L), g$par, chunk = 2000L)$eval(par, grad = FALSE)$f
      ok(paste(tag, "T7c C++ engine (21 points) vs brute force in plain R"), abs(f21 - truth) / abs(truth) < 1e-6, sprintf("engine %.8f | brute %.8f | rel %.2e | at the model's own %d points rel %.2e | natural names: %s", f21, truth, abs(f21 - truth) / abs(truth),
        g$points, abs(rc$f - truth) / abs(truth), paste(names(nat), collapse = ",")))
    }
    f0 <- ec$eval(g$par, grad = FALSE)$f
    msg <- NULL
    t0 <- proc.time()[[3]]
    fit <- withCallingHandlers(g |> advb_setup() |> advb_fit(se = TRUE, units = TRUE), warning = \(w) { msg <<- c(msg, conditionMessage(w)); invokeRestart("muffleWarning") })
    um <- as.matrix(fit$units$mean); us <- as.matrix(fit$units$sd)
    ok(paste(tag, "T7d flow fit"), fit$convergence == 0L && fit$value < f0 && all(is.finite(fit$se)), sprintf("value %.6f (start %.6f) | conv %d | backend %s | SE range %.3g to %.3g | warnings: %s | %.1f s", fit$value, f0, fit$convergence,
      fit$backend, min(fit$se), max(fit$se), if (length(msg)) paste(unique(msg), collapse = " / ") else "none", proc.time()[[3]] - t0))
    ok(paste(tag, "T7d persons with no rows: posterior mean 0, sd 1"), max(abs(um[gone, ])) < 1e-6 && max(abs(us[gone, ] - 1)) < 1e-6, sprintf("max |mean| %.2e | max |sd - 1| %.2e", max(abs(um[gone, ])), max(abs(us[gone, ] - 1))))
    # 現有套件的最佳化，從同一個起點
    oo <- suppressWarnings(optim(p0, o$fn, o$gr, method = "L-BFGS-B", control = list(maxit = 500, factr = 1e5)))
    ok(paste(tag, "T7d fitted value vs optim on the existing package's objective (abs diff < 1e-4)"), abs(oo$value - fit$value) < 1e-4, sprintf("%.6f vs %.6f | estimate max diff %.2e", fit$value, oo$value, md(oo$par, advb_pack(fit$par))))
    rep <- tryCatch(advb_report(fit), error = \(e) conditionMessage(e))
    if (is.character(rep)) say("%s advb_report: ERROR: %s", tag, rep) else { say("%s advb_report (first rows):", tag); print(utils::head(rep, 4), digits = 4) }
    "done"
  }, error = \(e) paste("ERROR:", conditionMessage(e)))
  if (r != "done") ok(paste(tag, "ran"), FALSE, r)
}
