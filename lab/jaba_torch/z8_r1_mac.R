# Z8 R1 精度與反例完整驗證腳本（Mac mini 單執行緒）
# 1. 原生純 Laplace 3 案（g338, g330, g223）對 TMB
# 2. 11 個交叉案轉純 Laplace 版（g039, g100, x001-x009）對同結構 TMB
# 3. 反例：反向尺寸（N_p = 30, N_i = 300）與近共線無錨點（theta[p] + b[i], sigma = 50）
# 4. 大尺寸合成案（N_p = 2000, N_i = 50, d_p = 1, d_i = 2, 50% 作答）對 TMB

suppressMessages(pkgload::load_all(".", quiet = TRUE))
ns_fork <- environment(jaba)
source("checks/golden/tools/guard_jaba_ns.R")
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)

ver <- read.csv("lab/research/review/taskZ6/z6_verdicts.csv", stringsAsFactors = FALSE)
reg <- read.csv("checks/golden/registry.csv", stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))

# 遞迴將 AST 中的 quadrature(...) 換成 laplace(...)
replace_quad_to_laplace <- function(e) {
  if (!is.call(e)) return(e)
  if (is.name(e[[1]]) && identical(as.character(e[[1]]), "quadrature")) {
    e[[1]] <- as.name("laplace")
  }
  for (i in seq_along(e)) {
    el <- e[[i]]
    if (!identical(el, quote(expr = ))) e[[i]] <- replace_quad_to_laplace(el)
  }
  e
}

build_golden <- function(id, force_pure_laplace = FALSE) {
  rrow <- reg[reg$id == id, , drop = FALSE]
  cs <- read_case(file.path("checks/golden", rrow$path), id, ns_fork)
  a <- cs$args
  if (!is.null(cs$seed)) assign(".Random.seed", cs$seed, envir = globalenv())
  keep <- intersect(names(a), setdiff(build_formals, c("method", "control", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  b <- c(a[which(nms == "" | is.na(nms))], a[keep])
  b$method <- NULL
  b$control <- NULL
  if (force_pure_laplace) {
    if (is.list(b[[1]]) && inherits(b[[1]], c("jaba_dsl", "jaba_model"))) {
      b[[1]]$expr <- replace_quad_to_laplace(b[[1]]$expr)
      if (!is.null(b[[1]]$code)) {
        b[[1]]$code <- gsub("\\bquadrature\\(", "laplace(", b[[1]]$code)
      }
      b$sr <- character(0)
      b$random <- NULL
    } else {
      # g100, x001-x009 等 BUGS 模式：先建一次抓出完整分層，再把 sr 全部移入 random
      m_tmp <- suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
      b$fixed <- m_tmp$layers$fixed
      b$random <- unique(c(m_tmp$layers$random, m_tmp$layers$sr))
      b$sr <- character(0)
      b$sr_grid <- NULL
      b$sr_adaptive <- NULL
      b$latent <- NULL
      b$layers <- NULL
    }
  }
  suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
}

check_r1 <- function(id, kind, m, use_direct_schur = FALSE) {
  t0 <- proc.time()[[3]]
  obj <- if (use_direct_schur) {
    torch_schur_obj(m)
  } else {
    torch_laplace_obj(m)
  }
  t_build <- proc.time()[[3]] - t0
  meta <- obj$jaba_torch_laplace
  p0 <- m$obj$par
  p1 <- 1.01 * p0 + 0.01
  c1_max <- 0
  c2_max <- 0
  fn_t_sec <- 0
  gr_t_sec <- 0
  for (p in list(p0, p1)) {
    f_tmb <- as.numeric(m$obj$fn(p))
    g_tmb <- as.numeric(m$obj$gr(p))
    t1 <- proc.time()[[3]]
    f_sch <- obj$with_tol(1e-12, as.numeric(obj$fn(p)))
    fn_t_sec <- fn_t_sec + proc.time()[[3]] - t1
    t2 <- proc.time()[[3]]
    g_sch <- obj$with_tol(1e-12, as.numeric(obj$gr(p)))
    gr_t_sec <- gr_t_sec + proc.time()[[3]] - t2
    c1 <- abs(f_sch - f_tmb) / max(1, abs(f_tmb))
    c2 <- max(abs(g_sch - g_tmb) / pmax(1, abs(g_tmb)))
    c1_max <- max(c1_max, c1)
    c2_max <- max(c2_max, c2)
  }
  pass <- is.finite(c1_max) && is.finite(c2_max) && c1_max <= 1e-10 && c2_max <= 1e-6
  data.frame(
    id = id,
    kind = kind,
    backend = meta$backend,
    n_comp = meta$n_comp %||% NA_integer_,
    n_p = meta$n_p %||% NA_integer_,
    d_p = meta$d_p %||% NA_integer_,
    m_max = meta$m_max %||% NA_integer_,
    c1 = c1_max,
    c2 = c2_max,
    pass = pass,
    sec_build = t_build,
    sec_fn2 = fn_t_sec,
    sec_gr2 = gr_t_sec,
    stringsAsFactors = FALSE
  )
}

rows <- list()

# 1. 原生純 Laplace 3 案
cat("=== 1. 原生純 Laplace 3 案 ===\n")
for (id in c("g338", "g330", "g223")) {
  m <- build_golden(id, force_pure_laplace = FALSE)
  # g223 每校 3 生（單塊 4 <= 8），直接用 torch_schur_obj 測試；g338/g330 走 torch_laplace_obj 自動委派
  res <- tryCatch(check_r1(id, "native_pure", m, use_direct_schur = (id == "g223")),
    error = function(e) { cat(id, "SKIP/REJECT:", conditionMessage(e), "\n"); NULL })
  if (!is.null(res)) {
    print(res)
    rows[[length(rows) + 1L]] <- res
  }
}

# 2. 11 個交叉案轉純 Laplace 版
cat("\n=== 2. 11 個交叉案轉純 Laplace 版 ===\n")
cross_11 <- c("g039", "g100", paste0("x00", 1:9))
for (id in cross_11) {
  m <- build_golden(id, force_pure_laplace = TRUE)
  res <- tryCatch(check_r1(id, "crossed_pure_lap", m, use_direct_schur = FALSE),
    error = function(e) { cat(id, "ERROR:", conditionMessage(e), "\n"); NULL })
  if (!is.null(res)) {
    print(res)
    rows[[length(rows) + 1L]] <- res
  }
}

# 3. 反例測試 1：反向尺寸（N_p = 30, N_i = 300）
cat("\n=== 3a. 反例：反向尺寸（N_p = 30, N_i = 300）===\n")
set.seed(20261208L)
n_p_rev <- 30L
n_i_rev <- 300L
person_rev <- rep(seq_len(n_p_rev), times = n_i_rev)
item_rev <- rep(seq_len(n_i_rev), each = n_p_rev)
th_rev <- rnorm(n_p_rev, 0, 0.8)
b_rev <- rnorm(n_i_rev, 0, 0.7)
y_rev <- rbinom(length(person_rev), 1L, plogis(-0.2 + th_rev[person_rev] - b_rev[item_rev]))
m_rev <- jaba(jaba_model({
  mu ~ normal(0, 5)
  s_p ~ half_normal(2)
  s_i ~ half_normal(2)
  theta ~ laplace(normal(0, s_p, dim = n_p))
  b ~ laplace(normal(0, s_i, dim = n_i))
  y ~ bernoulli(logit = mu + theta[person] - b[item])
}), list(y = y_rev, person = person_rev, item = item_rev, n_p = n_p_rev, n_i = n_i_rev))
res_rev <- check_r1("rev_30x300", "counter_reverse", m_rev, use_direct_schur = FALSE)
print(res_rev)
rows[[length(rows) + 1L]] <- res_rev

# 4. 反例測試 2：近共線無錨點（theta[p] + b[i], sigma = 50）
cat("\n=== 3b. 反例：近共線無錨點（sigma = 50）===\n")
set.seed(20261209L)
n_p_col <- 40L
n_i_col <- 12L
person_col <- rep(seq_len(n_p_col), times = n_i_col)
item_col <- rep(seq_len(n_i_col), each = n_p_col)
y_col <- rbinom(length(person_col), 1L, plogis(rnorm(n_p_col)[person_col] + rnorm(n_i_col)[item_col]))
m_col <- jaba(jaba_model({
  mu ~ normal(0, 5)
  theta ~ laplace(normal(0, 50, dim = n_p))
  b ~ laplace(normal(0, 50, dim = n_i))
  y ~ bernoulli(logit = mu + theta[person] + b[item])
}), list(y = y_col, person = person_col, item = item_col, n_p = n_p_col, n_i = n_i_col))
obj_col <- torch_laplace_obj(m_col)
f_col_tmb <- as.numeric(m_col$obj$fn(m_col$obj$par))
f_col_sch <- obj_col$with_tol(1e-12, as.numeric(obj_col$fn(m_col$obj$par)))
c1_col <- abs(f_col_sch - f_col_tmb) / max(1, abs(f_col_tmb))
cat(sprintf("collinear sigma=50: f_tmb = %.12f, f_schur = %.12f, c1 = %.3e, n_refine = %d, ok = %s\n",
  f_col_tmb, f_col_sch, c1_col, obj_col$torch_stats$n_refine, is.finite(f_col_sch)))

# 5. 大尺寸合成案（N_p = 2000, N_i = 50, d_p = 1, d_i = 2, 50% 作答）
cat("\n=== 4. 大尺寸合成案（N_p = 2000, N_i = 50, d_p = 1, d_i = 2, 50% 作答）===\n")
set.seed(20261210L)
n_p_big <- 2000L
n_i_big <- 50L
n_all <- n_p_big * n_i_big
keep_big <- sort(sample.int(n_all, as.integer(n_all * 0.5)))
person_big <- ((keep_big - 1L) %% n_p_big) + 1L
item_big <- ((keep_big - 1L) %/% n_p_big) + 1L
x_cov <- rnorm(n_p_big)
th_big <- rnorm(n_p_big, 0, 0.8)
z1_big <- rnorm(n_i_big, 0, 1)
z2_big <- rnorm(n_i_big, 0, 1)
r_true <- 0.35
u_int_big <- 0.6 * z1_big
u_slp_big <- 0.4 * (r_true * z1_big + sqrt(1 - r_true^2) * z2_big)
eta_big <- -0.1 + (0.3 + u_slp_big[item_big]) * x_cov[person_big] + th_big[person_big] + u_int_big[item_big]
y_big <- rbinom(length(keep_big), 1L, plogis(eta_big))
m_big <- jaba(jaba_model({
  mu ~ normal(0, 5)
  b_x ~ normal(0, 5)
  sigma_p ~ half_normal(2)
  s_int ~ half_normal(2)
  s_slope ~ half_normal(2)
  r ~ uniform(-1, 1)
  theta ~ laplace(normal(0, sigma_p, dim = n_p))
  z ~ laplace(normal(0, 1, dim = c(n_i, 2)))
  u_int <- s_int * z[item, 1]
  u_slope <- s_slope * (r * z[item, 1] + sqrt(1 - r^2) * z[item, 2])
  y ~ bernoulli(logit = mu + (b_x + u_slope) * x_p[person] + theta[person] + u_int)
}), list(y = y_big, person = person_big, item = item_big, x_p = x_cov, n_p = n_p_big, n_i = n_i_big))
res_big <- check_r1("synth_2000x50_d2", "synth_big", m_big, use_direct_schur = FALSE)
print(res_big)
rows[[length(rows) + 1L]] <- res_big

out <- do.call(rbind, rows)
write.csv(out, "lab/jaba_torch/z8_r1_mac.csv", row.names = FALSE)
cat("\n=== 總結 ===\n")
cat(sprintf("總案數: %d, R1 通過: %d / %d\n", nrow(out), sum(out$pass), nrow(out)))
cat(sprintf("max c1 = %.3e, max c2 = %.3e\n", max(out$c1), max(out$c2)))
