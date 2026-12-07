# 任務 U2：協定情境 P2（局部校準，對決 Jewsbury & Nydick 2026，以下簡稱 JN）的資料生成與比較臂
# 頁碼與式號都是 JN（arXiv 2608.11542v1）的。協定見 lab/research/review/signature_M.md §3.2 情境 P2。
# 兩段手寫（jaba 的 cut() 會讓預試群的作業題作答回流到 η_op，見 req_cut_U1.md）：
#   第一段：校準群單獨估 2PL，得 η̂_op 與 Σ_op；第二段：每個 η_op 值各估一次預試題。
# 引擎：jaba a5f2cd6 快照（RTMB）。用法：先 load_all 快照，再 source 本檔
library(dplyr)
library(purrr)

d_probit <- 1.702
nodes_jn <- seq(-6, 6, length.out = 61)

# ---- 資料生成（JN §3.1，頁 21–22）----

# 作業題庫：a ~ Lognormal(0, 0.25)（meanlog 0、sdlog 0.25），d ~ N(0, 1)
p2_bank <- function(j_op = 25, seed = 1) {
  set.seed(seed)
  list(a = exp(rnorm(j_op, 0, 0.25)), d = rnorm(j_op))
}

resp_2pl <- function(theta, a, d) {
  p <- plogis(outer(theta, a) + matrix(d, length(theta), length(a), byrow = TRUE))
  matrix(rbinom(length(p), 1, p), nrow(p))
}

# 格點上的作業後驗（先驗 N(0, 1)）：回傳每人的權重矩陣（列和 1）、後驗平均、後驗變異
post_grid <- function(y, a, d, nodes = nodes_jn) {
  lp <- plogis(outer(nodes, a) + matrix(d, length(nodes), length(a), byrow = TRUE))
  ll <- y %*% t(log(lp)) + (1 - y) %*% t(log1p(-lp))
  ll <- sweep(ll, 2, dnorm(nodes, log = TRUE), `+`)
  w <- exp(ll - apply(ll, 1, max))
  w <- w / rowSums(w)
  m <- as.vector(w %*% nodes)
  v <- as.vector(w %*% nodes^2) - m^2
  list(w = w, m = m, v = v)
}

# 一次重複的資料。routing = "mcar" 或 "adaptive"（兩階段：先以 π_i = w_i / max w 收進候選池，
# w_i = a² P_i (1 − P_i)，P_i 在生成題庫下的作業 EAP 上算；再從池中均勻抽 N_pilot 人，不夠時從其餘均勻補）
p2_data <- function(bank, n_op, n_pilot, routing, a_true = 1.5, d_true = -1, n_cohort = 5000, seed = 1) {
  set.seed(seed)
  th_cal <- rnorm(n_op)
  th_pil <- rnorm(n_cohort)
  y_cal <- resp_2pl(th_cal, bank$a, bank$d)
  y_pil <- resp_2pl(th_pil, bank$a, bank$d)
  routed <- if (routing == "mcar") {
    sample.int(n_cohort, n_pilot)
  } else {
    eap <- post_grid(y_pil, bank$a, bank$d)$m
    p <- plogis(a_true * eap + d_true)
    w <- a_true^2 * p * (1 - p)
    pool <- which(runif(n_cohort) < w / max(w))
    if (length(pool) >= n_pilot) {
      pool[sample.int(length(pool), n_pilot)]
    } else {
      rest <- setdiff(seq_len(n_cohort), pool)
      c(pool, rest[sample.int(length(rest), n_pilot - length(pool))])
    }
  }
  y_pi <- rbinom(n_pilot, 1, plogis(a_true * th_pil[routed] + d_true))
  list(y_cal = y_cal, y_op_r = y_pil[routed, , drop = FALSE], y_pi = y_pi, truth = c(a = a_true, d = d_true),
    n_short = if (routing == "adaptive") max(0, n_pilot - length(routed)) else 0)
}

# ---- 第一段：校準（JN 頁 22：MML，共變數用常態近似）----

m_2pl <- jaba_model({
  a ~ lognormal(0, 1, dim = j_op)
  d ~ normal(0, 3, dim = j_op)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y ~ bernoulli(logit = a[item] * theta[person] + d[item])
})

long_of <- function(y) {
  list(y = as.vector(y), person = rep(seq_len(nrow(y)), ncol(y)), item = rep(seq_len(ncol(y)), each = nrow(y)))
}

# jaba（RTMB）校準。估計尺度是 (log a, d)；抽樣在這個尺度上做（JN 在原始 (a, d) 尺度，差別見 README 段）
calibrate_jaba <- function(y_cal) {
  lg <- long_of(y_cal)
  fit <- suppressMessages(jaba(m_2pl, data = c(lg, list(n = nrow(y_cal), j_op = ncol(y_cal))), method = "ml"))
  est <- fit$par
  cv <- vcov(fit)
  j <- ncol(y_cal)
  list(est = est, cov = cv, conv = fit$convergence, max_grad = fit$max_grad,
    to_ad = function(p) list(a = exp(p[seq_len(j)]), d = p[j + seq_len(j)]))
}

# mirt 校準（JN 的做法：MML-EM，Oakes 共變數，原始 (a, d) 尺度），給重現 JN 數字時用
calibrate_mirt <- function(y_cal) {
  colnames(y_cal) <- paste0("i", seq_len(ncol(y_cal)))
  fit <- mirt::mirt(as.data.frame(y_cal), 1, itemtype = "2PL", SE = TRUE, SE.type = "Oakes", verbose = FALSE)
  cf <- mirt::coef(fit, printSE = FALSE)
  j <- ncol(y_cal)
  a <- vapply(seq_len(j), \(k) cf[[k]][1, "a1"], numeric(1))
  d <- vapply(seq_len(j), \(k) cf[[k]][1, "d"], numeric(1))
  cv <- mirt::vcov(fit)
  ord <- c(paste0("a1.", seq_len(j) * 2 - 1), paste0("d.", seq_len(j) * 2))
  ord <- intersect(ord, colnames(cv))
  if (length(ord) != 2 * j) {
    # mirt 的參數名依版本而異：依名稱前綴排成 (a1..aJ, d1..dJ)
    nm <- colnames(cv)
    ord <- c(nm[grepl("^a1", nm)], nm[grepl("^d", nm)])
  }
  list(est = c(a, d), cov = cv[ord, ord], conv = mirt::extract.mirt(fit, "converged"),
    to_ad = function(p) list(a = p[seq_len(j)], d = p[j + seq_len(j)]))
}

draw_eta <- function(cal, n_draw) {
  z <- MASS::mvrnorm(n_draw, cal$est, cal$cov)
  if (n_draw == 1) z <- matrix(z, 1)
  lapply(seq_len(n_draw), \(s) cal$to_ad(z[s, ]))
}

wald <- function(est, se) cbind(est = est, se = se, lo = est - qnorm(0.975) * se, hi = est + qnorm(0.975) * se)

# ---- 臂 OEM（JN 頁 22）：η_op 固定在估計值，對作業後驗求積（61 點），BFGS，SE 用數值 Hessian ----
arm_oem <- function(dat, cal) {
  t0 <- proc.time()[["elapsed"]]
  ad <- cal$to_ad(cal$est)
  w <- post_grid(dat$y_op_r, ad$a, ad$d)$w
  y <- dat$y_pi
  nll <- function(p) {
    pk <- matrix(plogis(p[1] * nodes_jn + p[2]), length(y), length(nodes_jn), byrow = TRUE)
    lik <- rowSums(w * (y * pk + (1 - y) * (1 - pk)))
    -sum(log(lik))
  }
  opt <- optim(c(1, 0), nll, method = "BFGS")
  h <- optimHess(opt$par, nll)
  se <- sqrt(diag(solve(h)))
  out <- wald(stats::setNames(opt$par, c("a", "d")), se)
  list(tab = out, conv = opt$convergence, sec = proc.time()[["elapsed"]] - t0)
}

# ---- 臂 MLC-RR 修正版（JN §2.1–2.4 與頁 22–23）----
# 步驟與式號見 signature_M.md §3.2 情境 P2。PV 從格點後驗抽（節點機率），再加節點間距內的均勻擾動（推論：
# JN 沒寫 PV 怎麼從 61 點的後驗抽成連續值）
arm_mlc <- function(dat, cal, n_imp = 100, lambda_max = 3) {
  t0 <- proc.time()[["elapsed"]]
  y <- dat$y_pi
  n_j <- length(y)
  h <- diff(nodes_jn)[1]
  etas <- draw_eta(cal, n_imp)
  per <- map(etas, \(e) {
    pg <- post_grid(dat$y_op_r, e$a, e$d)
    k <- apply(pg$w, 1, \(wi) sample.int(length(nodes_jn), 1, prob = wi))
    th <- nodes_jn[k] + runif(n_j, -h / 2, h / 2)
    g <- suppressWarnings(glm(y ~ th, family = binomial()))
    cf <- coef(g)[c("th", "(Intercept)")]
    vc <- vcov(g)[c("th", "(Intercept)"), c("th", "(Intercept)")]
    list(est = cf, vc = vc, m = pg$m, v = pg$v, th = th)
  })
  est <- do.call(rbind, map(per, "est"))
  bar <- colMeans(est)
  w_mat <- Reduce(`+`, map(per, "vc")) / n_imp
  b_mat <- cov(est)
  t_mat <- w_mat + (1 + 1 / n_imp) * b_mat
  # 式 31：每人後驗變異 = 插補內平均 + 插補間變異（S − 1 分母），再在路由子集上平均
  m_mat <- do.call(cbind, map(per, "m"))
  v_mat <- do.call(cbind, map(per, "v"))
  s2_post <- mean(rowMeans(v_mat) + apply(m_mat, 1, var))
  # 式 16：子集平均與變異（各插補算、再平均）
  th_mat <- do.call(cbind, map(per, "th"))
  mu_sub <- mean(colMeans(th_mat))
  s2_sub <- mean(apply(th_mat, 2, var))
  rho <- max(1 - s2_post / s2_sub, 0.001)
  a_bar <- bar[["th"]]
  d_bar <- bar[["(Intercept)"]]
  c_hat <- s2_sub * (1 - rho^2) / d_probit^2
  rad <- rho^2 - c_hat * a_bar^2
  lam <- if (rad > 0) rad^(-1 / 2) else Inf
  capped <- !is.finite(lam) || lam > lambda_max
  if (capped) lam <- lambda_max
  a_corr <- lam * a_bar
  d_corr <- rho * lam * d_bar - lam * (1 - rho) * mu_sub * a_bar
  jac <- if (!capped) {
    # 式 27–29（平滑分支）
    matrix(c(rho^2 * lam^3, lam^3 * rho * (d_bar * a_bar * c_hat - mu_sub * rho * (1 - rho)), 0, rho * lam), 2)
  } else {
    # 截斷分支：λ 固定時式 25–26 的線性映射（研究組自推；JN 的 Supplement S6.4 未附，待核對）
    matrix(c(lam, -lam * (1 - rho) * mu_sub, 0, rho * lam), 2)
  }
  v_corr <- jac %*% t_mat %*% t(jac)
  out <- wald(c(a = a_corr, d = d_corr), sqrt(diag(v_corr)))
  list(tab = out, capped = capped, rho = rho, lambda = lam, uncorrected = c(a = a_bar, d = d_bar),
    sec = proc.time()[["elapsed"]] - t0)
}

# ---- 第二段（jaba）：給定 η_op，估預試題。ELGM（貝氏，k 用 jaba 的預設）或 ML ----
m_stage2 <- jaba_model({
  aj ~ normal(0, 5)
  dj ~ normal(0, 5)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_op ~ bernoulli(logit = a_op[item] * theta[person] + d_op[item])
  y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
})

stage2_data <- function(dat, eta) {
  lg <- long_of(dat$y_op_r)
  list(y_op = lg$y, person = lg$person, item = lg$item, a_op = eta$a, d_op = eta$d, y_pi = dat$y_pi,
    pp = seq_along(dat$y_pi), n = nrow(dat$y_op_r))
}

# 一個 η_op 值的第二段。回傳 aj、dj 的後驗平均與 SD（ELGM）或估計值與 SE（ML）
stage2_one <- function(dat, eta, how = c("elgm", "ml")) {
  how <- match.arg(how)
  dd <- stage2_data(dat, eta)
  if (how == "ml") {
    fit <- suppressMessages(jaba(m_stage2, data = dd, method = "ml"))
    se <- sqrt(diag(vcov(fit)))
    return(tibble(par = c("a", "d"), mean = unname(fit$par[c("aj", "dj")]), sd = unname(se[c("aj", "dj")])))
  }
  mod <- suppressMessages(jaba(m_stage2, data = dd, bayes = TRUE))
  el <- suppressMessages(jaba_elgm(mod))
  sm <- as.data.frame(el$summary)
  sm <- sm[match(c("aj", "dj"), sm$par), ]
  tibble(par = c("a", "d"), mean = sm$mean, sd = sm$sd)
}

# 常態混合的分位數（每個抽樣的後驗用 N(mean, sd) 近似；推論，正式版改用 ELGM 的邊際密度）
mix_quantile <- function(mu, s, p) {
  f <- function(x) mean(pnorm(x, mu, s)) - p
  uniroot(f, range(mu) + c(-10, 10) * max(s))$root
}

# 由一串第二段結果算混合的摘要與組間份額 s = B / (W + B)
mix_summary <- function(per) {
  per |>
    bind_rows(.id = "draw") |>
    group_by(par) |>
    summarise(
      w = mean(sd^2), b = if (n() > 1) var(mean) else 0, est = mean(mean),
      lo = mix_quantile(mean, sd, 0.025), hi = mix_quantile(mean, sd, 0.975), .groups = "drop"
    ) |>
    mutate(se = sqrt(w + b), s_between = b / (w + b))
}

# ---- 臂 N0（jaba）：η_op 固定在估計值的第二段（目標同 OEM）----
arm_n0 <- function(dat, cal, how = "elgm") {
  t0 <- proc.time()[["elapsed"]]
  r <- stage2_one(dat, cal$to_ad(cal$est), how)
  list(tab = mix_summary(list(r)), sec = proc.time()[["elapsed"]] - t0)
}

# ---- 臂 L2s（jaba）：M 個 η_op 抽樣，各跑一次第二段，等權混合 ----
arm_l2s <- function(dat, cal, n_draw = 100, how = "elgm") {
  t0 <- proc.time()[["elapsed"]]
  per <- map(draw_eta(cal, n_draw), \(e) stage2_one(dat, e, how))
  list(tab = mix_summary(per), per = per, sec = proc.time()[["elapsed"]] - t0)
}

# ---- 臂 B（jaba.torch，待實作）：確定性節點混合 ----
# 介面：nodes 是 η_op 的節點（每列一個，估計尺度），weights 是權重（和為 1）。L2a 的節點取在
# U = Σ_op^{1/2} Jᵀ 的行空間（ψ₂ = (aj, dj)，2 維），J = ∂E[ψ₂ | η_op] / ∂η_op 要 autograd（roadmap X2）。
# 混合和 L2s 相同（mix_summary 改成加權），差別只在節點是確定的
arm_b <- function(dat, cal, nodes = NULL, weights = NULL, k = 3) {
  stop("arm_b: needs jaba.torch (J by autograd, X2; batched stage 2, T2b). Interface: nodes (rows on the ",
    "estimation scale of eta_op), weights summing to 1; returns the same table as arm_l2s()", call. = FALSE)
}
