# Z7-2 雙 kill 研究組對抗剖析（唯讀，不修改 R/）
# 拆解 SEM / 2PL / GRM 在 N=10000 下 D1 vs ELGM 的 fn / gr 時間、Newton 步數、active set 與 GRM autograd 成本
suppressMessages(pkgload::load_all(".", quiet = TRUE))
torch::torch_set_num_threads(1L)

set.seed(1)
n <- 10000L
J <- 6L
th <- rnorm(n)
g <- expand.grid(person = seq_len(n), item = seq_len(J))

# 1. SEM
lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
f1 <- c(1, 1, 1, 0, 0, 0)
eta2 <- 0.4 * th + rnorm(n)
y_sem <- lam[g$item] * (f1[g$item] * th[g$person] + (1 - f1[g$item]) * eta2[g$person]) + rnorm(nrow(g), 0, 0.6)
dat_sem <- list(y = y_sem, person = g$person, ind = g$item, f1 = f1, f2 = 1 - f1, n = n, n_ind = J)
m_sem <- jaba_model({
  nu ~ normal(0, 10, dim = n_ind)
  lambda ~ normal(0, 10, dim = n_ind)
  sigma ~ half_normal(10, dim = n_ind)
  beta ~ normal(0, 10)
  eta1 ~ normal(0, 1, dim = n) |> laplace()
  eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
  y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
})

# 2. 2PL
a0 <- exp(rnorm(J, 0, 0.3))
y_2pl <- rbinom(nrow(g), 1, plogis(a0[g$item] * th[g$person] - rnorm(J)[g$item]))
dat_2pl <- list(y = y_2pl, person = g$person, item = g$item, n = n, J = J)
m_2pl <- jaba_model({
  a ~ normal(1, 1, dim = J)
  d ~ normal(0, 3, dim = J)
  theta ~ normal(0, 1, dim = n) |> laplace()
  y ~ bernoulli(logit = a[item] * theta[person] + d[item])
})

# 3. GRM
K <- 5L
ct <- t(apply(matrix(rnorm(J * (K - 1)), J), 1, sort))
y_grm <- vapply(seq_len(nrow(g)), \(r) {
  p <- diff(c(0, plogis(ct[g$item[r], ] - th[g$person[r]]), 1))
  sample.int(K, 1, prob = p)
}, integer(1))
y_grm <- (K + 1L) - y_grm
dat_grm <- list(y = y_grm, person = g$person, item = g$item, n = n, J = J, K = K)
m_grm <- jaba_model({
  cut ~ normal(0, 3, dim = c(J, K - 1))
  theta ~ normal(0, 1, dim = n) |> laplace()
  y ~ ordered_logistic(theta[person], cut[item, ])
})

prof_one <- function(label, m, dat, inits = NULL) {
  b <- suppressMessages(if (is.null(inits)) jaba(m, data = dat) else jaba(m, data = dat, inits = inits))
  p0 <- b$obj$par
  o1 <- torch_laplace_obj(b, p0, n_chunk = 1L)
  oe <- torch_elgm_obj(b, p0, check = FALSE)

  run_split <- function(o) {
    o$fn(p0); o$gr(p0)
    n_newt0 <- o$torch_stats$n_newton
    n_sub0 <- o$torch_stats$n_sub %||% 0L
    tf <- numeric(5); tg <- numeric(5)
    for (i in 1:5) {
      q <- p0 + 1e-4 * i
      tf[i] <- system.time(o$fn(q))[["elapsed"]]
      tg[i] <- system.time(o$gr(q))[["elapsed"]]
    }
    list(
      med_fn = stats::median(tf),
      med_gr = stats::median(tg),
      med_tot = stats::median(tf + tg),
      newton_per_call = (o$torch_stats$n_newton - n_newt0) / 5,
      sub_per_call = ((o$torch_stats$n_sub %||% 0L) - n_sub0) / 5
    )
  }
  r1 <- run_split(o1)
  re <- run_split(oe)
  # 另測 ELGM autograd gr (關閉 grad_closed)
  re_ag <- NULL
  if (label == "grm_k5_10k") {
    re_ag <- {
      old <- options(jaba.torch_elgm_autograd = TRUE)
      on.exit(options(old), add = TRUE)
      oe2 <- torch_elgm_obj(b, p0, check = FALSE)
      run_split(oe2)
    }
  }
  cat(sprintf(
    "%-10s | D1  fn=%.4f gr=%.4f tot=%.4f (newt=%.1f sub=%.1f) | ELGM fn=%.4f gr=%.4f tot=%.4f (newt=%.1f) | sp_fn=%.2fx sp_gr=%.2fx sp_tot=%.2fx\n",
    label, r1$med_fn, r1$med_gr, r1$med_tot, r1$newton_per_call, r1$sub_per_call,
    re$med_fn, re$med_gr, re$med_tot, re$newton_per_call,
    r1$med_fn / re$med_fn, r1$med_gr / re$med_gr, r1$med_tot / re$med_tot
  ))
  if (!is.null(re_ag)) {
    cat(sprintf("  GRM ELGM(autograd gr): fn=%.4f gr=%.4f tot=%.4f (vs closed gr=%.4f)\n",
      re_ag$med_fn, re_ag$med_gr, re_ag$med_tot, re$med_gr))
  }
  invisible(list(d1 = r1, elgm = re, elgm_ag = re_ag))
}

prof_one("sem_10k", m_sem, dat_sem)
prof_one("twopl_10k", m_2pl, dat_2pl)
prof_one("grm_k5_10k", m_grm, dat_grm, inits = list(cut = ct))

# 額外微基準（記憶體內，不改 R/）：測試閉式累積 logit d1, d2, d3 vs 現行 elgm_ordlogit_ll autograd (R=60000, K=5)
R <- 60000L
s_t <- torch::torch_tensor(rnorm(R), dtype = torch::torch_float64())
c_mat <- ct[g$item, , drop = FALSE]
cut_t <- torch::torch_tensor(c_mat, dtype = torch::torch_float64())
yl_t <- torch::torch_tensor(as.integer(y_grm), dtype = torch::torch_long())

# 閉式累積 logit 導數（log p_k，k = 1..K）：
# P_k = sigmoid(c_k - s) - sigmoid(c_{k-1} - s)（c_0 = -Inf, c_K = +Inf）
# 對數密度：
#   k = 1:   log sigmoid(a),        a = c_1 - s => d1 = -(1 - p_a), d2 = -p_a(1-p_a), d3 = p_a(1-p_a)(1-2p_a)
#   k = K:   log(1 - sigmoid(b)),   b = c_{K-1} - s => d1 = p_b, d2 = -p_b(1-p_b), d3 = p_b(1-p_b)(1-2p_b)
#   1<k<K:   log(sigmoid(a) - sigmoid(b)) = log(1 - exp(b-a)) - log(1+e^{-a}) - log(1+e^{b}) (與 s 關聯只差常數 c_k - c_{k-1}!)
#   關鍵簡化：a - b = c_k - c_{k-1} 與 s 無關!!
#   所以 log(sigmoid(a) - sigmoid(b)) = log(1 - exp(b-a)) + a - softplus(a) - softplus(b)
#   對 s 求導（da/ds = db/ds = -1）直接等於兩個獨立的 Bernoulli log-sigmoid 導數和！
#   d/ds [a - softplus(a) - softplus(b)] = -1 + p_a + p_b  (其中 p_a = sigmoid(a), p_b = sigmoid(b)!)
#   d2/ds2 = -p_a(1-p_a) - p_b(1-p_b)
#   d3/ds3 =  p_a(1-p_a)(1-2p_a) + p_b(1-p_b)(1-2p_b) !!
ordlogit_closed <- function(s, cutv, yl, n_cat) {
  # 取每個觀測的左右切點（邊界用 +/-Inf）
  inf_col <- torch::torch_full(c(s$shape[1], 1L), Inf, dtype = torch::torch_float64())
  c_pad <- torch::torch_cat(list(-inf_col, cutv, inf_col), dim = 2L)
  c_lo <- torch::torch_gather(c_pad, 2L, yl$unsqueeze(2L))$squeeze(2L)
  c_hi <- torch::torch_gather(c_pad, 2L, (yl + 1L)$unsqueeze(2L))$squeeze(2L)
  a <- c_hi - s
  b <- c_lo - s
  # sigmoid(+Inf) = 1, sigmoid(-Inf) = 0；對於 k=1: b=-Inf => p_b=0；k=K: a=+Inf => p_a=1
  pa <- torch::torch_sigmoid(a)
  pb <- torch::torch_sigmoid(b)
  qa <- pa * (1 - pa)
  qb <- pb * (1 - pb)
  d1 <- pa + pb - 1
  d2 <- -(qa + qb)
  d3 <- qa * (1 - 2 * pa) + qb * (1 - 2 * pb)
  # ll（用穩定式子避免 Inf - Inf）
  is_first <- yl == 1L
  is_last <- yl == n_cat
  is_mid <- !(is_first | is_last)
  ll <- torch::torch_zeros_like(s)
  if (as.logical(is_first$any()$item())) {
    a1 <- a[is_first]
    ll[is_first] <- -torch::nnf_softplus(-a1)
  }
  if (as.logical(is_last$any()$item())) {
    bK <- b[is_last]
    ll[is_last] <- -torch::nnf_softplus(bK)
  }
  if (as.logical(is_mid$any()$item())) {
    am <- a[is_mid]; bm <- b[is_mid]
    ll[is_mid] <- am + torch::torch_log(-torch::torch_expm1(bm - am)) - torch::nnf_softplus(am) - torch::nnf_softplus(bm)
  }
  list(ll = ll, d1 = d1, d2 = d2, d3 = d3)
}

# 驗證閉式 d1, d2, d3 與現行 autograd 一致
ref <- torch::with_enable_grad({
  s_in <- s_t$detach()$requires_grad_(TRUE)
  ll <- elgm_ordlogit_ll(s_in, cut_t, yl_t, K)
  d1 <- torch::autograd_grad(torch::torch_sum(ll), list(s_in), create_graph = TRUE)[[1]]
  d2 <- torch::autograd_grad(torch::torch_sum(d1), list(s_in), create_graph = TRUE)[[1]]
  d3 <- torch::autograd_grad(torch::torch_sum(d2), list(s_in))[[1]]
  list(ll = ll$detach(), d1 = d1$detach(), d2 = d2$detach(), d3 = d3$detach())
})
cl <- torch::with_no_grad(ordlogit_closed(s_t, cut_t, yl_t, K))
cat(sprintf("\nClosed-form ordlogit check (R=%d, K=%d):\n", R, K))
cat(sprintf("  max|dll|=%.2e max|dd1|=%.2e max|dd2|=%.2e max|dd3|=%.2e\n",
  as.numeric((ref$ll - cl$ll)$abs()$max()$item()),
  as.numeric((ref$d1 - cl$d1)$abs()$max()$item()),
  as.numeric((ref$d2 - cl$d2)$abs()$max()$item()),
  as.numeric((ref$d3 - cl$d3)$abs()$max()$item())
))

t_ag2 <- stats::median(vapply(1:5, \(i) system.time({
  torch::with_enable_grad({
    s_in <- s_t$detach()$requires_grad_(TRUE)
    ll <- elgm_ordlogit_ll(s_in, cut_t, yl_t, K)
    d1 <- torch::autograd_grad(torch::torch_sum(ll), list(s_in), create_graph = TRUE)[[1]]
    d2 <- torch::autograd_grad(torch::torch_sum(d1), list(s_in), create_graph = FALSE)[[1]]
  })
})[["elapsed"]], numeric(1)))

t_ag3 <- stats::median(vapply(1:5, \(i) system.time({
  torch::with_enable_grad({
    s_in <- s_t$detach()$requires_grad_(TRUE)
    ll <- elgm_ordlogit_ll(s_in, cut_t, yl_t, K)
    d1 <- torch::autograd_grad(torch::torch_sum(ll), list(s_in), create_graph = TRUE)[[1]]
    d2 <- torch::autograd_grad(torch::torch_sum(d1), list(s_in), create_graph = TRUE)[[1]]
    d3 <- torch::autograd_grad(torch::torch_sum(d2), list(s_in))[[1]]
  })
})[["elapsed"]], numeric(1)))

t_cl <- stats::median(vapply(1:5, \(i) system.time({
  torch::with_no_grad(ordlogit_closed(s_t, cut_t, yl_t, K))
})[["elapsed"]], numeric(1)))

cat(sprintf("  Timing (R=%d, K=%d): autograd(d1+d2)=%.4fs, autograd(d1+d2+d3)=%.4fs, closed(ll+d1+d2+d3)=%.4fs (speedup %.1fx / %.1fx)\n",
  R, K, t_ag2, t_ag3, t_cl, t_ag2 / t_cl, t_ag3 / t_cl))
