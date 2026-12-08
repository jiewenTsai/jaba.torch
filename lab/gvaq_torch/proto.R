# proto.R：GVAQ 的純 R torch 實作（2026-12-09，不依賴 RTMB）
# 演算法照論文 imps_poster_rtmb 的 fit_va(rule = "gvaq")：高斯 q_i、每題在 eta = a theta 上做一維 15 點 GH、
#   聯合 Newton（Levenberg 阻尼加回溯）、SE 取 psi 的 Schur 補數。另附 rule = "gvem"（Jaakkola-Jordan 再下界）。
# 結構：x = (psi, Phi)。每人的 phi_i 只和 psi 相連，Hessian 是箭頭形，
#       每人區塊 D_i 用批次 solve，psi 用 Schur 補數，SE 也從同一個 Schur 補數來。
library(torch)

gh <- statmod::gauss.quad.prob(15, dist = "normal")
n_psi_of <- function(J, K, R) J + J * (R - 1) + K * (K - 1) / 2

dt64 <- torch_float64()
tt <- function(x) torch_tensor(x, dtype = dt64)$clone()
log_2pi <- log(2 * pi)

# 下三角（R 的 column-major lower.tri 順序）放進 row-major 攤平的 K x K 矩陣
lower_map <- function(K) {
  pos <- which(lower.tri(diag(K)), arr.ind = TRUE)
  M <- matrix(0, K * K, nrow(pos))
  flat_row <- (pos[, 1] - 1) * K + pos[, 2]
  M[cbind(flat_row, seq_len(nrow(pos)))] <- 1
  M
}

make_torch_va <- function(dat, rule) {
  Y <- dat$Y
  N <- nrow(Y)
  J <- ncol(Y)
  K <- dat$K
  R <- dat$R
  n_low <- K * (K - 1) / 2
  M_low <- tt(lower_map(K))
  eye_K <- tt(diag(K))
  gh_nodes <- tt(gh$nodes)$view(c(1, 1, -1))
  gh_w <- tt(gh$weights)$view(c(1, 1, -1))
  y_idx <- torch_tensor(Y + 1L, dtype = torch_long())$unsqueeze(3)
  dim_idx <- torch_tensor(dat$dim_of, dtype = torch_long())
  is_low <- tt(Y == 0)
  is_top <- tt(Y == R - 1)

  items <- function(psi) {
    a <- torch_exp(psi[1:J])
    b1 <- psi[(J + 1):(2 * J)]$unsqueeze(2)
    gaps <- torch_exp(psi[(2 * J + 1):(J * R)]$view(c(R - 2, J))$t())
    cuts <- torch_cumsum(torch_cat(list(b1, gaps), dim = 2), dim = 2)
    pad_lo <- torch_full(c(J, 1), -30, dtype = dt64)
    pad_hi <- torch_full(c(J, 1), 30, dtype = dt64)
    B <- torch_cat(list(pad_lo, cuts, pad_hi), dim = 2)
    w <- psi[(J * R + 1):(J * R + n_low)]
    W <- eye_K + torch_matmul(M_low, w)$view(c(K, K))
    L_R <- W / torch_sqrt((W^2)$sum(2, keepdim = TRUE))
    Sigma <- torch_matmul(L_R, L_R$t())
    list(a = a, B = B, R_inv = linalg_inv(Sigma), logdet_R = tt(2) * torch_log(torch_diagonal(L_R))$sum())
  }

  # E_q[log plogis] 的 Jaakkola-Jordan 下界，xi 取封閉解
  e_jj <- function(m, v) {
    xi <- torch_sqrt(m^2 + v)
    nnf_logsigmoid(xi) + (m - xi) / 2
  }

  neg_elbo <- function(psi, Phi) {
    it <- items(psi)
    m <- Phi[, 1:K]
    log_d <- Phi[, (K + 1):(2 * K)]
    L <- torch_diag_embed(torch_exp(log_d)) + torch_matmul(Phi[, (2 * K + 1):(2 * K + n_low)], M_low$t())$view(c(N, K, K))
    S <- torch_matmul(L, L$transpose(2, 3))
    diag_S <- (L^2)$sum(3)
    mu <- it$a * m[, dim_idx]
    v <- it$a^2 * diag_S[, dim_idx]
    B_full <- it$B$unsqueeze(1)$expand(c(N, J, R + 1))
    lo <- torch_gather(B_full, 3, y_idx)$squeeze(3)
    up <- torch_gather(B_full, 3, y_idx + 1L)$squeeze(3)
    if (rule == "gvaq") {
      eta <- mu$unsqueeze(3) + torch_sqrt(v)$unsqueeze(3) * gh_nodes
      log_p <- torch_log(torch_sigmoid(eta - lo$unsqueeze(3)) - torch_sigmoid(eta - up$unsqueeze(3)))
      ll_y <- (gh_w * log_p)$sum()
    } else {
      mid <- -mu + up + torch_log1p(-torch_exp(lo - up)) + e_jj(mu - lo, v) + e_jj(mu - up, v)
      bound <- is_low * e_jj(up - mu, v) + is_top * e_jj(mu - lo, v) + (1 - is_low - is_top) * mid
      ll_y <- bound$sum()
    }
    quad <- (torch_matmul(m, it$R_inv) * m)$sum()
    trace <- (S * it$R_inv$unsqueeze(1))$sum()
    # 常數先包成 float64 張量：R 純量乘 0 維 float64 張量會變 float32（knowledge/gotchas.md）
    ll_prior <- tt(-0.5) * (quad + trace + tt(N) * (it$logdet_R + tt(K * log_2pi)))
    entropy <- log_d$sum() + tt(N * K / 2 * (1 + log_2pi))
    -(ll_y + ll_prior + entropy)
  }
  list(neg_elbo = neg_elbo, items = items, N = N, J = J, K = K, R = R,
       n_psi = n_psi_of(J, K, R), n_phi = 2 * K + n_low)
}

# 目標值、梯度、箭頭形 Hessian：A = H_psi,psi，C_i = H_phi_i,psi，D_i = H_phi_i,phi_i
arrow_derivs <- function(va, psi_r, Phi_r, hessian = TRUE) {
  psi <- tt(psi_r)$requires_grad_(TRUE)
  Phi <- tt(Phi_r)$requires_grad_(TRUE)
  f <- va$neg_elbo(psi, Phi)
  if (f$dtype != dt64) stop("neg_elbo is not float64")
  g <- autograd_grad(f, list(psi, Phi), create_graph = hessian)
  out <- list(f = f$item(), g_psi = as.numeric(g[[1]]), g_Phi = as.matrix(g[[2]]))
  if (!hessian) return(out)
  n_psi <- va$n_psi
  n_phi <- va$n_phi
  A <- matrix(0, n_psi, n_psi)
  C <- array(0, c(va$N, n_phi, n_psi))
  for (k in seq_len(n_psi)) {
    hk <- autograd_grad(g[[1]][k], list(psi, Phi), retain_graph = TRUE)
    A[k, ] <- as.numeric(hk[[1]])
    C[, , k] <- as.matrix(hk[[2]])
  }
  D <- array(0, c(va$N, n_phi, n_phi))
  for (c in seq_len(n_phi)) {
    hc <- autograd_grad(g[[2]][, c]$sum(), Phi, retain_graph = TRUE)
    D[, c, ] <- as.matrix(hc[[1]])
  }
  c(out, list(A = A, C = C, D = D))
}

# 箭頭形線性系統：先批次消去每人的 phi_i，再解 psi 的 Schur 補數
arrow_solve <- function(d, lam) {
  n_psi <- length(d$g_psi)
  n_phi <- ncol(d$g_Phi)
  D <- tt(d$D) + lam * tt(diag(n_phi))$unsqueeze(1)
  chol_ok <- linalg_cholesky_ex(D)
  if (max(as.integer(chol_ok$info)) > 0) return(NULL)
  C <- tt(d$C)
  g_Phi <- tt(d$g_Phi)$unsqueeze(3)
  D_inv_C <- linalg_solve(D, C)
  D_inv_g <- linalg_solve(D, g_Phi)
  Ct <- C$transpose(2, 3)
  schur <- tt(d$A) + lam * tt(diag(n_psi)) - torch_matmul(Ct, D_inv_C)$sum(1)
  rhs <- tt(d$g_psi) - torch_matmul(Ct, D_inv_g)$sum(1)$squeeze(2)
  step_psi <- tryCatch(linalg_solve(schur, rhs), error = function(e) NULL)
  if (is.null(step_psi)) return(NULL)
  step_Phi <- (D_inv_g - torch_matmul(D_inv_C, step_psi$view(c(-1, 1))))$squeeze(3)
  list(psi = as.numeric(step_psi), Phi = as.matrix(step_Phi), schur = as.matrix(schur))
}

fit_torch_va <- function(dat, rule, x0, max_iter = 100, tol = 1e-6) {
  va <- make_torch_va(dat, rule)
  n_psi <- va$n_psi
  psi <- x0[1:n_psi]
  Phi <- t(matrix(x0[-(1:n_psi)], va$n_phi, va$N))
  t0 <- Sys.time()
  for (iter in 1:max_iter) {
    d <- arrow_derivs(va, psi, Phi)
    gmax <- max(abs(c(d$g_psi, d$g_Phi)))
    if (gmax < tol) break
    lam <- 0
    repeat {                                                    # Levenberg 阻尼，同 fit_va
      st <- arrow_solve(d, lam)
      if (!is.null(st) && sum(st$psi * d$g_psi) + sum(st$Phi * d$g_Phi) > 0) break
      lam <- max(2 * lam, 1e-3)
    }
    t_step <- 1
    repeat {
      f_new <- arrow_derivs(va, psi - t_step * st$psi, Phi - t_step * st$Phi, hessian = FALSE)$f
      if (isTRUE(f_new <= d$f) || t_step < 1e-8) break
      t_step <- t_step / 2
    }
    psi <- psi - t_step * st$psi
    Phi <- Phi - t_step * st$Phi
  }
  st0 <- arrow_solve(d, 0)
  if (is.null(st0)) {
    return(list(rule = rule, a = exp(psi[1:va$J]), se_a = rep(NA_real_, va$J), objective = -d$f, maxgrad = gmax,
                iter = iter, min_eig = NA_real_, max_eig = NA_real_,
                seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")), psi = psi,
       x_hat = list(psi = psi, Phi = Phi)))
  }
  P <- st0$schur                                                 # psi 的 profile information
  ev <- eigen((P + t(P)) / 2, symmetric = TRUE, only.values = TRUE)$values
  V <- if (min(ev) > 1e-8 * max(ev)) solve(P) else matrix(NA_real_, n_psi, n_psi)
  a <- exp(psi[1:va$J])
  list(rule = rule, a = a, se_a = a * sqrt(diag(V)[1:va$J]), objective = -d$f, maxgrad = gmax, iter = iter,
       min_eig = min(ev), max_eig = max(ev),
       seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")), psi = psi,
       x_hat = list(psi = psi, Phi = Phi))
}

# 和 fit_va 相同的起點（總分標準化）
start_x <- function(dat) {
  Y <- dat$Y
  N <- nrow(Y)
  J <- ncol(Y)
  K <- dat$K
  R <- dat$R
  psi0 <- c(rep(0, J), rep(-1, J), rep(log(2 / (R - 2 + 1e-9)), J * (R - 2)), rep(0, K * (K - 1) / 2))
  sum_by_dim <- sapply(seq_len(K), \(k) rowSums(Y[, dat$dim_of == k, drop = FALSE]))
  m0 <- scale(sum_by_dim)
  phi0 <- rbind(t(m0), matrix(log(.6), K, N), matrix(0, K * (K - 1) / 2, N))
  c(psi0, as.vector(phi0))
}
