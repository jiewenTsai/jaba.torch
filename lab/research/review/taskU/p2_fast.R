# 任務 U4（TD29）：P2 的第二段降成本。接在 p2_lib.R 之後 source。
#
# 1. 第二段只錄一次 RTMB 磁帶（stage2_tape）。
#    - RTMB 的 map 會把固定值錄成磁帶裡的常數：改 obj$env$parameters 不會改 fn（已驗證，scratchpad maptest.R：
#      map 固定 b = 2 後改成 5，fn 不變；重錄才變）。所以「map 固定 η_op」每個抽樣都得重錄，省不到。
#    - 改法：η_op（log a、d）也當自變數錄進同一卷磁帶；每個抽樣只在 ψ = (aj, dj) 上最佳化，
#      η_op 帶入抽到的值。效果等於 map 固定，但不用重錄。
# 2. 參照臂與 L2s 的每個抽樣都用二維格點後驗（grid_post）。
#    - 給定 η_op，(aj, dj) 的後驗 ∝ 先驗 × ∏_i Σ_k w_ik P(y_i | θ_k, aj, dj)，w 是作業後驗的格點權重（61 點）。
#    - 目標和 jaba 第二段的 ELGM 相同，只是 ψ 的積分用格點做，不用 Laplace／AGHQ。
#    - 格點以每個抽樣的後驗眾數為中心，各軸 ± half 個（Laplace）SD，n_g × n_g 點；預設 ± 8 SD、51 × 51。
# 3. L2s 和參照臂只差抽樣數 M。B（待 torch）換成確定的節點與權重，用同一個 grid_post。
#    三臂的第二段算法相同，差別只在 η_op 怎麼積分（P-M3-9c 要比的就是這個）。
library(RTMB)

# ---- 第二段磁帶：參數 (aj, dj, la_op[J], d_op[J])，θ 用 61 個固定節點求積；prior_sd 給了就加 N(0, prior_sd) 先驗 ----
stage2_tape <- function(dat, prior_sd = NULL) {
  y_op <- dat$y_op_r
  y_pi <- dat$y_pi
  j <- ncol(y_op)
  n_k <- length(nodes_jn)
  lw0 <- dnorm(nodes_jn, log = TRUE)
  lw0 <- lw0 - log(sum(exp(lw0)))
  ones_k <- rep(1, n_k)
  node_mat <- matrix(nodes_jn, n_k, j)
  f <- function(p) {
    a_mat <- matrix(1, n_k, 1) %*% matrix(exp(p$la_op), 1, j)
    d_mat <- matrix(1, n_k, 1) %*% matrix(p$d_op, 1, j)
    eta <- node_mat * a_mat + d_mat
    lp1 <- -logspace_add(0 * eta, -eta)
    lp0 <- -logspace_add(0 * eta, eta)
    ll_op <- y_op %*% t(lp1) + (1 - y_op) %*% t(lp0)
    e_pi <- p$aj * nodes_jn + p$dj
    l1 <- -logspace_add(0 * e_pi, -e_pi)
    l0 <- -logspace_add(0 * e_pi, e_pi)
    ll_pi <- matrix(y_pi, ncol = 1) %*% matrix(l1, nrow = 1) + matrix(1 - y_pi, ncol = 1) %*% matrix(l0, nrow = 1)
    tot <- ll_op + ll_pi + matrix(1, length(y_pi), 1) %*% matrix(lw0, nrow = 1)
    nll <- -sum(log(exp(tot) %*% ones_k))
    if (!is.null(prior_sd)) nll <- nll - dnorm(p$aj, 0, prior_sd, log = TRUE) - dnorm(p$dj, 0, prior_sd, log = TRUE)
    nll
  }
  MakeADFun(f, list(aj = 1, dj = 0, la_op = rep(0, j), d_op = rep(0, j)), silent = TRUE)
}

# 一個 η_op（估計尺度：c(log a, d)）下的第二段 ML／眾數。回傳 ψ̂ 與 2 × 2 的 H⁻¹
stage2_fit <- function(obj, eta_est, start = c(1, 0)) {
  fn <- \(psi) obj$fn(c(psi, eta_est))
  gr <- \(psi) obj$gr(c(psi, eta_est))[1:2]
  opt <- nlminb(start, fn, gr, control = list(rel.tol = 1e-12))
  # nlminb 常停在 false convergence（梯度約 1e-5）：補最多 3 步 Newton，decrement < 1e-8 就停
  par <- opt$par
  # 2 × 2 Hessian 用 AD 梯度的中央差分：obj$he 會算完整的 52 × 52（每次約 0.95 秒，N_pilot 1000），差分只要 4 次 gr
  he2 <- function(psi, eps = 1e-5) {
    hh <- sapply(1:2, \(k) {
      e <- c(0, 0)
      e[k] <- eps
      (gr(psi + e) - gr(psi - e)) / (2 * eps)
    })
    (hh + t(hh)) / 2
  }
  for (it in 1:3) {
    h <- he2(par)
    g <- gr(par)
    step <- solve(h, g)
    if (sqrt(sum(g * step)) < 1e-8) break
    par <- par - step
  }
  h <- he2(par)
  g <- gr(par)
  list(par = par, cov = solve(h), conv = opt$convergence, nu = sqrt(sum(g * solve(h, g))), max_grad = max(abs(g)))
}

# 二維格點後驗。w：作業後驗的格點權重（n × 61，列和 1）；center、cov：格點的中心與尺度。
# 回傳後驗平均、SD，以及兩個邊際的格點 CDF（給混合分位數用）
grid_post <- function(w, y_pi, center, cov, n_g = 51, half = 8, prior_sd = 5) {
  sd0 <- sqrt(diag(cov))
  ga <- center[1] + seq(-half, half, length.out = n_g) * sd0[1]
  gd <- center[2] + seq(-half, half, length.out = n_g) * sd0[2]
  g <- expand.grid(a = ga, d = gd)
  p1 <- plogis(outer(nodes_jn, g$a) + matrix(g$d, length(nodes_jn), nrow(g), byrow = TRUE))
  q <- w %*% p1
  q <- pmin(pmax(q, 1e-300), 1 - 1e-16)
  lp <- colSums(y_pi * log(q) + (1 - y_pi) * log1p(-q)) +
    dnorm(g$a, 0, prior_sd, log = TRUE) + dnorm(g$d, 0, prior_sd, log = TRUE)
  pr <- exp(lp - max(lp))
  pr <- matrix(pr / sum(pr), n_g, n_g)
  ma <- rowSums(pr)
  md <- colSums(pr)
  ha <- diff(ga)[1]
  hd <- diff(gd)[1]
  mean_a <- sum(ma * ga)
  mean_d <- sum(md * gd)
  # 邊際的 CDF：每格的質量平均分在 ±h/2 內，CDF 在格邊上分段線性
  cdf <- \(x, m, h) list(x = c(x[1] - h / 2, x + h / 2), p = c(0, cumsum(m)))
  list(mean = c(a = mean_a, d = mean_d),
    sd = c(a = sqrt(sum(ma * ga^2) - mean_a^2), d = sqrt(sum(md * gd^2) - mean_d^2)),
    cdf = list(a = cdf(ga, ma, ha), d = cdf(gd, md, hd)),
    edge_mass = max(ma[c(1, n_g)], md[c(1, n_g)]))
}

# 一個 η_op 抽樣的第二段：先在磁帶上找眾數與尺度，再做格點後驗
stage2_grid_one <- function(dat, obj, cal, eta_est, n_g = 51, half = 8) {
  ad <- cal$to_ad(eta_est)
  w <- post_grid(dat$y_op_r, ad$a, ad$d)$w
  md <- stage2_fit(obj, eta_est)
  gp <- grid_post(w, dat$y_pi, md$par, md$cov, n_g, half)
  gp$mode <- md$par
  gp$mode_cov <- md$cov
  gp$nu <- md$nu
  gp
}

# 混合摘要（等權或給權重）：平均、SD、組間份額 s、2.5%／97.5% 分位數（混合 CDF 求根）
mix_grid <- function(per, wt = NULL) {
  m <- length(per)
  if (is.null(wt)) wt <- rep(1 / m, m)
  out <- lapply(c("a", "d"), \(k) {
    mu <- vapply(per, \(r) r$mean[[k]], numeric(1))
    s2 <- vapply(per, \(r) r$sd[[k]]^2, numeric(1))
    est <- sum(wt * mu)
    w_in <- sum(wt * s2)
    b <- sum(wt * (mu - est)^2)
    fcdf <- \(x) sum(wt * vapply(per, \(r) approx(r$cdf[[k]]$x, r$cdf[[k]]$p, x, rule = 2)$y, numeric(1)))
    rng <- range(unlist(lapply(per, \(r) range(r$cdf[[k]]$x))))
    qq <- vapply(c(0.025, 0.975), \(p) uniroot(\(x) fcdf(x) - p, rng, tol = 1e-10)$root, numeric(1))
    tibble(par = k, est = est, se = sqrt(w_in + b), lo = qq[1], hi = qq[2], w = w_in, b = b, s_between = b / (w_in + b))
  })
  bind_rows(out)
}

# ---- 臂（快版）----
# L2s：M 個 η_op 抽樣（估計尺度），每個做格點後驗，等權混合。參照臂就是 M = 2000 的 L2s
arm_l2s_grid <- function(dat, cal, obj, n_draw, seed = NULL, n_g = 51) {
  t0 <- proc.time()[["elapsed"]]
  if (!is.null(seed)) set.seed(seed)
  z <- MASS::mvrnorm(n_draw, cal$est, cal$cov)
  if (n_draw == 1) z <- matrix(z, 1)
  per <- lapply(seq_len(n_draw), \(s) stage2_grid_one(dat, obj, cal, z[s, ], n_g))
  list(tab = mix_grid(per), per = per, max_edge = max(vapply(per, \(r) r$edge_mass, numeric(1))),
    sec = proc.time()[["elapsed"]] - t0)
}

# N0：η_op 固定在估計值。ML 版（磁帶，不加先驗）應等於 OEM；格點版應等於 jaba 的 N0 ELGM
arm_n0_fast <- function(dat, cal, obj_ml, obj_post) {
  t0 <- proc.time()[["elapsed"]]
  ml <- stage2_fit(obj_ml, cal$est)
  gp <- stage2_grid_one(dat, obj_post, cal, cal$est)
  list(ml = wald(stats::setNames(ml$par, c("a", "d")), sqrt(diag(ml$cov))), grid = mix_grid(list(gp)),
    sec = proc.time()[["elapsed"]] - t0)
}
