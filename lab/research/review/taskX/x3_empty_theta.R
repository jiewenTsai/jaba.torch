# 任務 X 第 3 項：只在預試群出現的 θ 元素留在模組 1，真的不影響估計嗎？
# 推論：θ 的分配若是位置-尺度族、參數固定或只有位置／尺度，沒有資料的單位積分是常數（或和參數無關），不影響；
# 若分配有被估計的「形狀」參數（例如 t 的自由度），Laplace／求積在沒有資料的單位上的誤差會隨形狀參數變，
# 就會偏移模組 1 的估計。這裡用 θ ~ t(ν)、ν 被估計、θ 用 Laplace 層，量 from 版第一步對「只用校準群」的差。
suppressMessages(pkgload::load_all("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch", quiet = TRUE))
set.seed(11)
j_op <- 5
n_cal <- 300
n_pil <- 300
n <- n_cal + n_pil
b0 <- rnorm(j_op)
th <- rt(n, 5)
grid_op <- expand.grid(person = seq_len(n), item = seq_len(j_op))
y_op <- rbinom(nrow(grid_op), 1, plogis(th[grid_op$person] - b0[grid_op$item]))
pp <- n_cal + seq_len(n_pil)
y_pi <- rbinom(n_pil, 1, plogis(th[pp] - 0.5))
mods <- list(
  laplace = list(
    cut = jaba_model({
      b ~ normal(0, 3, dim = j_op) |> cut(se = "naive", from = y_op[cohort == 1])
      nu ~ gamma(2, 0.1)
      bj ~ normal(0, 3)
      theta ~ student_t(nu, 0, 1, dim = n) |> laplace()
      y_op ~ bernoulli(logit = theta[person] - b[item])
      y_pi ~ bernoulli(logit = theta[pp] - bj)
    }),
    cal = jaba_model({
      b ~ normal(0, 3, dim = j_op)
      nu ~ gamma(2, 0.1)
      theta ~ student_t(nu, 0, 1, dim = n) |> laplace()
      y_op ~ bernoulli(logit = theta[person] - b[item])
    })),
  quadrature = list(
    cut = jaba_model({
      b ~ normal(0, 3, dim = j_op) |> cut(se = "naive", from = y_op[cohort == 1])
      nu ~ gamma(2, 0.1)
      bj ~ normal(0, 3)
      theta ~ student_t(nu, 0, 1, dim = n) |> quadrature()
      y_op ~ bernoulli(logit = theta[person] - b[item])
      y_pi ~ bernoulli(logit = theta[pp] - bj)
    }),
    cal = jaba_model({
      b ~ normal(0, 3, dim = j_op)
      nu ~ gamma(2, 0.1)
      theta ~ student_t(nu, 0, 1, dim = n) |> quadrature()
      y_op ~ bernoulli(logit = theta[person] - b[item])
    })))
fit_one <- function(layer) {
  m_cut <- mods[[layer]]$cut
  m_cal <- mods[[layer]]$cal
  dat <- list(cohort = ifelse(grid_op$person <= n_cal, 1L, 2L), y_op = y_op, person = grid_op$person,
    item = grid_op$item, y_pi = y_pi, pp = pp, n = n, j_op = j_op)
  keep <- grid_op$person <= n_cal
  dcal <- list(y_op = y_op[keep], person = grid_op$person[keep], item = grid_op$item[keep], n = n_cal, j_op = j_op)
  f_cut <- tryCatch(suppressMessages(jaba(m_cut, data = dat, method = "ml")), error = function(e) e)
  f_cal <- tryCatch(suppressMessages(jaba(m_cal, data = dcal, method = "ml")), error = function(e) e)
  if (inherits(f_cut, "error") || inherits(f_cal, "error")) {
    cat(layer, "error:", if (inherits(f_cut, "error")) conditionMessage(f_cut) else "", "|",
      if (inherits(f_cal, "error")) conditionMessage(f_cal) else "", "\n")
    return(invisible())
  }
  s1 <- coef(f_cut$modular$stage1)
  s0 <- coef(f_cal)
  nm <- intersect(names(s1), names(s0))
  cat("\n== theta layer:", layer, "\n")
  print(rbind(from_stage1 = s1[nm], cal_only = s0[nm]), digits = 8)
  cat("max |diff| =", signif(max(abs(s1[nm] - s0[nm])), 3), "; stage-1 nll - cal-only nll =",
    signif(f_cut$modular$stage1$nll - f_cal$nll, 4), "\n")
}
fit_one("laplace")
fit_one("quadrature")
