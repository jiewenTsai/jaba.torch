# mgrm_dsl.R：論文（imps_poster_rtmb）MGRM 的 jaba DSL 寫法與資料產生，只用公開介面
# 資料產生照 imps_poster_rtmb/sim/sim_mgrm_v3.R（make_truth、Generate 同式）；
# 模式同 imps_poster_rtmb/R/gvaq_mgrm.R：P(y >= r) = plogis(a_j theta_{i,d(j)} - b_jr)，theta ~ N(0, Sigma)，diag(Sigma) = 1
# jaba 的 ordered_logistic：類別 1..R，P(y <= k) = plogis(cut_k - eta)，所以 y = Y + 1、cut = b
paper_root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20260928_session03/imps_poster_rtmb"

design_v3 <- function() {
  design <- expand.grid(K = c(4, 2), N = c(500, 1000), rho = c("high", "low"), stringsAsFactors = FALSE)
  design <- subset(design, !(rho == "low" & N == 1000))
  design <- design[order(-design$K, design$N, design$rho == "low"), ]
  design$cell <- seq_len(nrow(design))
  rownames(design) <- NULL
  design
}

make_truth <- function(K, rho, cell, J = 40, R = 4) {
  set.seed(1000 + cell)
  dim_of <- rep(seq_len(K), each = J / K)
  a <- runif(J, .5, 2)
  gam <- matrix(runif(J * (R - 1), .3, 1), J, R - 1)
  b <- t(apply(gam, 1, cumsum))
  b <- b - rowMeans(b)
  lim <- if (rho == "high") c(.5, .7) else c(.1, .3)
  S <- diag(K)
  S[lower.tri(S)] <- runif(K * (K - 1) / 2, lim[1], lim[2])
  S[upper.tri(S)] <- t(S)[upper.tri(S)]
  list(a = a, b = b, Sigma = S, dim_of = dim_of, K = K, R = R, J = J)
}

gen_data <- function(tr, N, seed) {
  set.seed(seed)
  theta <- matrix(rnorm(N * tr$K), N, tr$K) %*% chol(tr$Sigma)
  eta <- sweep(theta[, tr$dim_of, drop = FALSE], 2, tr$a, "*")
  u <- matrix(runif(N * tr$J), N, tr$J)
  Y <- matrix(0L, N, tr$J)
  for (r in seq_len(tr$R - 1)) Y <- Y + (u < plogis(sweep(eta, 2, tr$b[, r], "-")))
  list(Y = Y, dim_of = tr$dim_of, K = tr$K, R = tr$R)
}

# 長格式資料給 jaba DSL
dsl_data <- function(dat) {
  N <- nrow(dat$Y)
  J <- ncol(dat$Y)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  list(y = as.integer(dat$Y[cbind(g$person, g$item)]) + 1L, person = g$person, item = g$item,
       dim_of = dat$dim_of, N = N, J = J, zero = rep(0, dat$K), n_cut = dat$R - 1L, K_dim = dat$K)
}

mgrm_model <- function() {
  jaba({
    a ~ lognormal(0, 1, dim = J)
    cut ~ normal(0, 3, dim = c(J, n_cut))
    Rho ~ lkj_corr(1, dim = K_dim)
    theta ~ multi_normal(zero, cov = Rho, dim = N) |> integrate()
    y ~ ordered_logistic(a[item] * theta[person, dim_of[item]], cut[item, ])
  })
}

# 起點：a = 1、cut 由各題邊際比例的 logit、Rho = I（和 fit_va 的起點在題目參數上相近）
mgrm_inits <- function(dat) {
  J <- ncol(dat$Y)
  R <- dat$R
  cut0 <- t(vapply(seq_len(J), \(j) {
    p_le <- cumsum(tabulate(dat$Y[, j] + 1L, nbins = R))[-R] / nrow(dat$Y)
    qlogis(pmin(pmax(p_le, .01), .99))
  }, numeric(R - 1)))
  list(a = rep(1, J), cut = cut0, Rho = diag(dat$K))
}
