# GRM 示範：同一份資料，jaba.torch 和 luz（以及不經過 luz 的 torch L-BFGS）各估一次
# 2026-12-14。需要 jaba.torch >= 0.3.0、luz、mirt（只當參照）。

suppressMessages({
  library(jaba.torch)
  library(torch)
  library(luz)
  library(mirt)
})
torch_set_num_threads(4L)

# ---- 0. 模擬資料 -------------------------------------------------------------
# 參數化跟 Stan 的 ordered_logistic 一樣：P(y > k) = logistic(a_j * theta - c_jk)
set.seed(2026)
N <- 1000L; J <- 10L; K <- 4L
a_true <- exp(rnorm(J, 0.2, 0.3))
c_true <- t(apply(matrix(rnorm(J * (K - 1), 0, 1.2), J), 1, sort))
theta  <- rnorm(N)
Y <- matrix(0L, N, J)
for (j in 1:J) {
  p_gt <- sapply(1:(K - 1), \(k) plogis(a_true[j] * theta - c_true[j, k]))
  Y[, j] <- 1L + rowSums(matrix(runif(N), N, K - 1) < p_gt)
}


# ---- 1. jaba.torch：寫模型，其他交給引擎 ----------------------------------------
# 資料是長格式：一列一筆作答
long <- expand.grid(person = 1:N, item = 1:J)
dat <- list(y = Y[cbind(long$person, long$item)],
            person = long$person, item = long$item, N = N, J = J)

grm <- jaba_model({
  a     ~ lognormal(0, 1, dim = J)                          # 鑑別度（ML 時先驗不進目標函數）
  cut   ~ normal(0, 3, dim = c(J, 3))                       # 閾值
  theta ~ normal(0, 1, dim = N) |> integrate(points = 21)  # 能力：21 點適應性求積積掉
  y     ~ ordered_logistic(a[item] * theta[person], cut[item, ])
})

t0 <- proc.time()[3]
fit_j <- jaba_fit(grm, data = dat, method = "ml",
                  inits = list(a = rep(1, J), cut = t(replicate(J, c(-1, 0, 1)))))
cat(sprintf("[jaba.torch] %.1f 秒，logLik = %.3f，外層優化器 = %s\n",
            proc.time()[3] - t0, -fit_j$nll, fit_j$optimizer))
a_jaba <- fit_j$report$a
head(fit_j$summary_orig)                                   # 原尺度的估計值和標準誤


# ---- 2. luz：自己寫邊際概似，交給訓練迴圈 ----------------------------------------
# 21 點 Gauss–Hermite（標準常態），用 Golub–Welsch 求
gauss_hermite <- function(n) {
  T <- matrix(0, n, n); b <- sqrt(seq_len(n - 1))
  T[cbind(1:(n - 1), 2:n)] <- b; T[cbind(2:n, 1:(n - 1))] <- b
  e <- eigen(T, symmetric = TRUE)
  list(x = e$values, w = e$vectors[1, ]^2)
}
gh <- gauss_hermite(21)
Q  <- length(gh$x)
x_q     <- torch_tensor(gh$x,      dtype = torch_float64())
log_w_q <- torch_tensor(log(gh$w), dtype = torch_float64())

grm_module <- nn_module(
  initialize = function() {
    # 都放在無約束空間：a = exp(log_a)，閾值 = c1 + 累加的 exp(gap)，保證遞增
    self$log_a <- nn_parameter(torch_zeros(J, dtype = torch_float64()))
    self$c1    <- nn_parameter(torch_full(c(J, 1), -1, dtype = torch_float64()))
    self$lgap  <- nn_parameter(torch_zeros(J, K - 2, dtype = torch_float64()))
  },
  cuts = function() {
    torch_cumsum(torch_cat(list(self$c1, torch_exp(self$lgap)), dim = 2), dim = 2)  # [J, K-1]
  },
  # y: [B, J]，值為 1..K；回傳每個人的邊際 log-lik，形狀 [B]
  forward = function(y) {
    B   <- y$size(1)
    a   <- torch_exp(self$log_a)
    eta <- x_q$view(c(Q, 1, 1)) * a$view(c(1, J, 1))               # [Q, J, 1]
    p_gt <- torch_sigmoid(eta - self$cuts()$unsqueeze(1))           # [Q, J, K-1]  P(y > k)
    ones  <- torch_ones(Q, J, 1, dtype = torch_float64())
    zeros <- torch_zeros(Q, J, 1, dtype = torch_float64())
    cum   <- torch_cat(list(ones, p_gt, zeros), dim = 3)            # [Q, J, K+1]
    log_p <- (cum[, , 1:K] - cum[, , 2:(K + 1)])$clamp(min = 1e-300)$log()   # [Q, J, K]
    # 取出每人每題實際作答那一類的 log 機率
    idx <- y$view(c(B, 1, J, 1))$expand(c(B, Q, J, 1))
    lp  <- log_p$unsqueeze(1)$expand(c(B, Q, J, K))$gather(4, idx)$squeeze(4)  # [B, Q, J]
    torch_logsumexp(lp$sum(dim = 3) + log_w_q, dim = 2)             # 對節點積分 → [B]
  }
)

# luz 要 dataset 和 loss；這裡 target 用不到，放一個假的
ds <- tensor_dataset(torch_tensor(Y, dtype = torch_long()), torch_zeros(N))
neg_marginal_ll <- function(input, target) -torch_mean(input)

torch_manual_seed(1)
t0 <- proc.time()[3]
fit_luz <- grm_module |>
  setup(loss = neg_marginal_ll, optimizer = optim_adam) |>
  set_opt_hparams(lr = 0.05) |>
  fit(ds, epochs = 300, verbose = FALSE,
      dataloader_options = list(batch_size = N, shuffle = FALSE))   # 全批次；改小就是小批次
m_luz <- fit_luz$model
ll_luz <- as.numeric(torch_sum(m_luz(torch_tensor(Y, dtype = torch_long()))))
cat(sprintf("[luz + Adam] %.1f 秒，logLik = %.3f（沒有標準誤）\n", proc.time()[3] - t0, ll_luz))
a_luz <- as.numeric(torch_exp(m_luz$log_a))

# 注意：setup(optimizer = optim_lbfgs) 在 luz 裡會報錯，
#   argument "closure" is missing —— luz 的訓練迴圈不會傳 closure。


# ---- 3. 同一個 module，不經過 luz，直接用 torch 的 L-BFGS ---------------------------
m_lb <- grm_module()
y_t  <- torch_tensor(Y, dtype = torch_long())
opt  <- optim_lbfgs(m_lb$parameters, lr = 1, max_iter = 200,
                    line_search_fn = "strong_wolfe",
                    tolerance_grad = 1e-9, tolerance_change = 1e-12)
t0 <- proc.time()[3]
invisible(opt$step(function() {
  opt$zero_grad()
  loss <- -torch_sum(m_lb(y_t))
  loss$backward()
  loss
}))
ll_lb <- as.numeric(torch_sum(m_lb(y_t)))
cat(sprintf("[torch L-BFGS] %.2f 秒，logLik = %.3f（沒有標準誤）\n", proc.time()[3] - t0, ll_lb))
a_lb <- as.numeric(torch_exp(m_lb$log_a))


# ---- 4. 對照 -------------------------------------------------------------------
fit_m <- mirt(as.data.frame(Y), 1, itemtype = "graded", verbose = FALSE)
a_mirt <- coef(fit_m, simplify = TRUE)$items[, 1]

print(round(cbind(true = a_true, mirt = a_mirt, jaba = a_jaba,
                  luz_adam = a_luz, torch_lbfgs = a_lb), 3))
