# 五個基準模式寫成新引擎的形式（lj、prior、資料張量、起始值）。資料與 from-sead/scripts/bench_models.R 的 make_data() 相同
# 參數化：sd 取 log，和 jaba.torch 相同。相關取 atanh（r = tanh(R)），jaba.torch 是 r = tanh(R_cpc / 2)，所以 R_cpc = 2 R。外層不加先驗（對應 method = "ml"）
# θ 一律寫成標準常態的 u：θ = sd · u 或 θ = L u
advb_model <- function(mod, dat) {
  n <- dat$N
  j <- dat$J
  nrm <- function(x, m, s) -0.5 * ((x - m) / s)$pow(2) - s$log() - 0.5 * log(2 * pi)
  bern <- function(y, eta) (y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L)
  std <- function(u) -0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * u$shape[3L] * log(2 * pi)
  three <- advb_t(3)
  if (mod == "rasch") {
    return(list(d = 1L, points = 10L, psi = "b", data = list(y = advb_t(matrix(dat$y, n, j))),
      par = list(sd_th = advb_t(0), mu_b = advb_t(0), sd_b = advb_t(0), b = advb_t(rep(0, j))),
      lj = function(par, u, d) bern(d$y, par$sd_th$exp() * u - par$b) + std(u),
      prior = function(par) -nrm(par$b, par$mu_b, par$sd_b$exp())$sum()))
  }
  if (mod == "twopl") {
    return(list(d = 1L, points = 10L, psi = "b", data = list(y = advb_t(matrix(dat$y, n, j))),
      par = list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j))),
      lj = function(par, u, d) bern(d$y, par$a$exp() * u - par$b) + std(u),
      prior = function(par) -nrm(par$b, 0, three)$sum()))
  }
  if (mod == "grm") {
    # P(y = k) = σ(η − c_lo) − σ(η − c_hi)，c_lo = cut[k − 1]（k = 1 時負無限大），c_hi = cut[k]（k = 4 時正無限大）
    # 寫成兩個各自對 ψ 線性的張量，讓 lumos 的逐列算法可以用（一列讀兩個切點，放在同一個張量裡會被它的檢查擋下）
    yy <- matrix(dat$y, n, j)
    sel <- function(k) {
      a <- array(0, c(n, j, 3L))
      ok <- which(k >= 1L & k <= 3L)
      a[cbind(row(yy)[ok], col(yy)[ok], k[ok])] <- 1
      advb_t(a)
    }
    big <- 40
    return(list(d = 1L, points = 10L, psi = "cut",
      data = list(lo = sel(yy - 1L), hi = sel(yy), lo0 = advb_t(ifelse(yy == 1L, -big, 0)), hi0 = advb_t(ifelse(yy == 4L, big, 0))),
      par = list(a = advb_t(rep(0, j)), cut = advb_t(matrix(c(-1, 0, 1), j, 3L, byrow = TRUE))),
      lj = function(par, u, d) {
        eta <- par$a$exp() * u
        clo <- (d$lo * par$cut)$sum(dim = 3L) + d$lo0
        chi <- (d$hi * par$cut)$sum(dim = 3L) + d$hi0
        (torch_sigmoid(eta - clo$unsqueeze(2L)) - torch_sigmoid(eta - chi$unsqueeze(2L)))$log()$sum(dim = 3L) + std(u)
      },
      prior = function(par) -nrm(par$cut, 0, three)$sum()))
  }
  # θ = L u，L 是相關矩陣的 Cholesky。不用 stack 組矩陣（純量參數在重播與 R 裡的形狀不同）
  corr2 <- function(z, u) {
    r <- z$tanh()$reshape(1L)
    torch_stack(list(u[, , 1L], r * u[, , 1L] + (1 - r$pow(2))$sqrt() * u[, , 2L]), dim = 3L)
  }
  if (mod == "a") {
    load <- advb_t(outer(seq_len(j), 1:2, \(i, k) as.numeric(dat$dim_of[i] == k)))
    x <- advb_t(dat$x)
    return(list(d = 2L, points = 7L, psi = "b", data = list(y = advb_t(matrix(dat$y, n, j))),
      par = list(R = advb_t(0), a = advb_t(rep(0, j)), beta = advb_t(0), sd_b = advb_t(0), b = advb_t(rep(0, j))),
      lj = function(par, u, d) {
        th <- corr2(par$R, u)
        bern(d$y, torch_matmul(th, load$t()) * par$a$exp() - par$b) + std(u)
      },
      prior = function(par) -nrm(par$b, par$beta * x, par$sd_b$exp())$sum()))
  }
  if (mod == "b") {
    # 每人 16 列：(item, k)，item 是 rep(1:8, 2)。評分者用 one-hot 當資料
    it <- rep(seq_len(j), 2L)
    load <- advb_t(outer(it, 1:2, \(i, k) as.numeric(dat$dim_of[i] == k)))
    pick <- advb_t(outer(it, seq_len(j), \(i, k) as.numeric(i == k)))
    rt <- array(0, c(n, 2L * j, dat$Rr))
    rt[cbind(rep(seq_len(n), 2L * j), rep(seq_len(2L * j), each = n), dat$rater)] <- 1
    return(list(d = 2L, points = 7L, psi = c("b", "s"), data = list(y = advb_t(matrix(dat$y, n, 2L * j)), rater = advb_t(rt)),
      par = list(R = advb_t(0), a = advb_t(rep(0, j)), sd_r = advb_t(0), b = advb_t(rep(0, j)), s = advb_t(rep(0, dat$Rr))),
      lj = function(par, u, d) {
        th <- corr2(par$R, u)
        off <- torch_matmul(pick, par$b) + torch_matmul(d$rater, par$s)
        bern(d$y, torch_matmul(th, load$t()) * torch_matmul(pick, par$a$exp()) - off$unsqueeze(2L)) + std(u)
      },
      prior = function(par) -(nrm(par$b, 0, three)$sum() + nrm(par$s, 0, par$sd_r$exp())$sum())))
  }
  stop("unknown model")
}
