# jaba_cut() 與 jaba.rtmb 的 cut() 對照：32 個模式，theta 的平均數不是 0
# cr_rtmb 是 jaba.rtmb（96923b3，d8790d1 再跑一次相同；method = "ml"，cut(se = "corrected")）的結果：第二步加了什麼、測量式有沒有換算、兩步的對數概似
# （負值）、第二步的估計與標準誤（自然尺度，照 summary() 的順序，不含積掉的 u）。
# a_gpcm 的標準誤是 d8790d1 的：96923b3 的兩步修正在兩步的參數順序不同時對錯了欄

cr_data <- local({
  set.seed(1); N <- 500; J <- 5
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), x = rnorm(N) + 1)
  d$th <- 0.8 * d$x + 1.2 * rnorm(N); d$bs <- seq(-1, 1, length.out = J); d$as <- c(1, 1.3, 0.8, 1.5, 0.7)
  d$steps <- cbind(d$bs - 1, d$bs, d$bs + 1); d$off <- 0.8 * d$x
  n <- N * J; t <- d$th[d$p]; b <- d$bs[d$i]; a <- d$as[d$i]
  above <- \(e) 1L + rowSums(t + e > d$steps[d$i, ])
  d$yr <- rbinom(n, 1, plogis(t - b)); d$y2 <- rbinom(n, 1, plogis(a * (t - b))); d$yn <- rbinom(n, 1, plogis(a * t))
  d$ylog <- above(rlogis(n)); d$ypro <- above(rnorm(n))
  z <- cbind(0, t - d$steps[d$i, 1], 2 * t - rowSums(d$steps[d$i, 1:2]), 3 * t - rowSums(d$steps[d$i, ]))
  d$ypcm <- max.col(z - log(rexp(4 * n))); d$w <- rnorm(N, d$th, 1); d$yc <- rnorm(n, a * t + b, 1)
  d$ypo <- rpois(n, exp(0.5 * a * t - 0.5 * b)); d$ywe <- rweibull(n, 1.5, exp(a * t - b)); d$yga <- rgamma(n, 2, 2 / exp(a * t - b))
  d$k0 <- c(NA, NA, NA, NA, 1); d$z0 <- c(0, NA, NA, NA, NA); d$z2 <- c(-1, NA, NA, NA, 1); d$m1 <- c(1, NA, NA, NA, NA); d$same <- c("q", "r", "r", "s", "t")
  d$S <- 25L; d$sc <- rep(1:25, 20); d$ts <- d$th + rnorm(25, 0, 0.6)[d$sc]; d$ys <- rbinom(n, 1, plogis(d$ts[d$p] - b))
  H <- N / 2; d$H <- H; o <- d$p <= H; tg <- c(rnorm(H), rnorm(H, 1, 1.4)); yy <- rbinom(n, 1, plogis(tg[d$p] - b))
  d$g1 <- yy[o]; d$g2 <- yy[!o]; d$p1 <- d$p[o]; d$p2 <- d$p[!o] - H; d$i1 <- d$i[o]; d$i2 <- d$i[!o]; d$x1 <- d$x[1:H]; d$x2 <- d$x[H + 1:H]
  d$h <- c(1L, 1L, 2L, 2L, 2L)[d$i]; tm <- cbind(1 + rnorm(N), -0.5 + 1.8 * rnorm(N)); d$yh <- rbinom(n, 1, plogis(tm[cbind(d$p, d$h)] - b)); d$kh <- c(-1, NA, 0, NA, NA)
  d$c2 <- cos(seq_len(N)); d$grp <- rep(1:2, length.out = N); d$d0 <- c(0, NA)
  d
})
cr_a <- quote(a ~ lognormal(0, 1, dim = J) |> cut())
cr_b <- quote(b ~ normal(0, 5, dim = J) |> cut())
cr_b0 <- quote(b0 ~ normal(0, 5))
cr_g <- quote(g ~ normal(0, 5))
cr_sw <- quote(sw ~ half_normal(2))
cr_quad <- \(mu, s = quote(sw), n = quote(N)) bquote(normal(.(mu), .(s), dim = .(n)) |> quadrature(points = 21))
cr_bern <- \(e, y = quote(yr)) bquote(.(y) ~ bernoulli(logit = .(e), observed = TRUE))
cr_models <- list(
  rasch_b0 = list(cr_b, cr_b0, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(b0 + g * x)))), cr_bern(quote(theta[p] - b[i]))),
  rasch_nob0 = list(cr_b, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), cr_bern(quote(theta[p] - b[i]))),
  twopl_b0 = list(cr_a, cr_b, cr_b0, cr_g, bquote(theta ~ .(cr_quad(quote(b0 + g * x), 1))), cr_bern(quote(a[i] * (theta[p] - b[i])), quote(y2))),
  twopl_unit = list(cr_a, cr_b, cr_g, bquote(theta ~ .(cr_quad(quote(g * x), 1))), cr_bern(quote(a[i] * (theta[p] - b[i])), quote(y2))),
  twopl_auto = list(cr_a, cr_b, cr_g, quote(theta ~ normal(g * x, 1, dim = N)), cr_bern(quote(a[i] * theta[p] - b[i]), quote(y2))),
  a_ordlogit = list(quote(k ~ normal(0, 5, dim = c(J, 3)) |> ordered(axis = 2) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), quote(ylog ~ ordered_logistic(theta[p], k[i, ], observed = TRUE))),
  a_ordprobit = list(quote(k ~ normal(0, 5, dim = c(J, 3)) |> ordered(axis = 2) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), quote(ypro ~ ordered_probit(theta[p], k[i, ], observed = TRUE))),
  a_pcm = list(quote(k ~ normal(0, 5, dim = c(J, 3)) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), quote(ypcm ~ partial_credit(theta[p], k[i, ], observed = TRUE))),
  a_gpcm = list(cr_a, quote(k ~ normal(0, 5, dim = c(J, 3)) |> cut()), cr_g, bquote(theta ~ .(cr_quad(quote(g * x), 1))), quote(ypcm ~ partial_credit(theta[p], k[i, ], disc = a[i], observed = TRUE))),
  b_known = list(cr_a, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), cr_bern(quote(a[i] * (theta[p] - bs[i])), quote(y2))),
  no_intercept = list(cr_a, cr_g, bquote(theta ~ .(cr_quad(quote(g * x), 1))), cr_bern(quote(a[i] * theta[p]), quote(yn))),
  c_nonzero = list(cr_a, quote(b ~ normal(0, 5, dim = J) |> fix(k0) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), cr_bern(quote(a[i] * (theta[p] - b[i])), quote(y2))),
  d_fix0 = list(quote(b ~ normal(0, 5, dim = J) |> fix(z0) |> cut()), cr_b0, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(b0 + g * x)))), cr_bern(quote(theta[p] - b[i]))),
  d_fix0_nob0 = list(quote(b ~ normal(0, 5, dim = J) |> fix(z2) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), cr_bern(quote(theta[p] - b[i]))),
  d_fix2_slopes = list(cr_a, quote(b ~ normal(0, 5, dim = J) |> fix(z2) |> cut()), cr_b0, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(b0 + g * x)))), cr_bern(quote(a[i] * (theta[p] - b[i])), quote(y2))),
  marker = list(quote(l ~ normal(1, 5, dim = J) |> fix(m1) |> cut()), quote(n ~ normal(0, 5, dim = J) |> fix(z0) |> cut()), cr_b0, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(b0 + g * x)))), quote(yc ~ normal(l[i] * theta[p] + n[i], 1, observed = TRUE))),
  known_mean = list(cr_a, cr_b, cr_sw, bquote(theta ~ .(cr_quad(quote(off)))), cr_bern(quote(a[i] * (theta[p] - b[i])), quote(y2))),
  other_data = list(cr_a, cr_b, cr_b0, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(b0 + g * x)))), cr_bern(quote(a[i] * (theta[p] - b[i])), quote(y2)), quote(w ~ normal(theta, 1, observed = TRUE))),
  slopes_free = list(quote(a ~ lognormal(0, 1, dim = J)), cr_b, cr_g, bquote(theta ~ .(cr_quad(quote(g * x), 1))), quote(ypo ~ poisson(log = a[i] * theta[p] - b[i], observed = TRUE))),
  icept_free = list(cr_a, quote(b ~ normal(0, 5, dim = J)), cr_g, bquote(theta ~ .(cr_quad(quote(g * x), 1))), quote(ypo ~ poisson(log = a[i] * theta[p] - b[i], observed = TRUE))),
  two_groups = list(cr_b, quote(m2 ~ normal(0, 5)), quote(s1 ~ half_normal(2)), quote(s2 ~ half_normal(2)), bquote(th1 ~ .(cr_quad(0, quote(s1), quote(H)))), bquote(th2 ~ .(cr_quad(quote(m2), quote(s2), quote(H)))),
    cr_bern(quote(th1[p1] - b[i1]), quote(g1)), cr_bern(quote(th2[p2] - b[i2]), quote(g2))),
  two_groups_g = list(cr_b, cr_g, quote(s1 ~ half_normal(2)), quote(s2 ~ half_normal(2)), bquote(th1 ~ .(cr_quad(quote(g * x1), quote(s1), quote(H)))), bquote(th2 ~ .(cr_quad(quote(g * x2), quote(s2), quote(H)))),
    cr_bern(quote(th1[p1] - b[i1]), quote(g1)), cr_bern(quote(th2[p2] - b[i2]), quote(g2))),
  matrix = list(quote(b ~ normal(0, 5, dim = J) |> fix(kh) |> cut()), quote(g ~ normal(0, 5, dim = 2)), quote(s ~ half_normal(2, dim = 2)), quote(theta ~ normal(g, s, dim = c(N, 2)) |> quadrature(points = 21)), cr_bern(quote(theta[p, h] - b[i]), quote(yh))),
  dummy = list(cr_b, quote(dl ~ normal(0, 5, dim = 2) |> fix(d0) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), cr_bern(quote(theta[p] - b[i] + dl[grp[p]]))),
  covariate = list(quote(b ~ normal(0, 5, dim = J) |> fix(z0) |> cut()), quote(beta ~ normal(0, 5) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), cr_bern(quote(theta[p] - b[i] + beta * c2[p]))),
  determ = list(quote(b ~ normal(0, 5, dim = J) |> fix(z0) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), quote(eta <- theta[p]), quote(bb <- b[i]), cr_bern(quote(eta - bb))),
  weibull = list(cr_a, cr_b, cr_b0, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(b0 + g * x)))), quote(ywe ~ weibull(1.5, exp(a[i] * theta[p] - b[i]), observed = TRUE))),
  gamma = list(cr_a, cr_b, cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), quote(yga ~ gamma(2, 2 / exp(a[i] * theta[p] - b[i]), observed = TRUE))),
  poisson = list(cr_a, cr_b, cr_b0, cr_g, bquote(theta ~ .(cr_quad(quote(b0 + g * x), 1))), quote(ypo ~ poisson(log = a[i] * theta[p] - b[i], observed = TRUE))),
  schools = list(cr_b, quote(m ~ normal(0, 5)), quote(tau ~ half_normal(2)), cr_sw, quote(u ~ normal(m, tau, dim = S) |> laplace()), bquote(theta ~ .(cr_quad(quote(u[sc])))), cr_bern(quote(theta[p] - b[i]), quote(ys))),
  known_number = list(cr_b, cr_sw, bquote(theta ~ .(cr_quad(0))), cr_bern(quote(theta[p] - b[i]))),
  tie = list(quote(b ~ normal(0, 5, dim = J) |> tie(same) |> cut()), cr_g, cr_sw, bquote(theta ~ .(cr_quad(quote(g * x)))), cr_bern(quote(theta[p] - b[i])))
)

cr_rtmb <- list(
  rasch_b0 = list(added = "", mapped = FALSE, ll = c(1469.0543, 1429.40346),
    est = c(-0.689483, 0.676941, 1.19154),
    se = c(0.13148, 0.077375, 0.091587)),
  rasch_nob0 = list(added = "cut_loc_theta", mapped = FALSE, ll = c(1469.0543, 1429.40346),
    est = c(-0.689483, 0.676941, 1.19154),
    se = c(0.13148, 0.077375, 0.091587)),
  twopl_b0 = list(added = "cut_scale_theta", mapped = FALSE, ll = c(1445.56247, 1413.83146),
    est = c(0.906025, -0.445706, 0.439952),
    se = c(0.088904, 0.095399, 0.063915)),
  twopl_unit = list(added = "cut_loc_theta cut_scale_theta", mapped = FALSE, ll = c(1445.56247, 1413.83146),
    est = c(-0.445706, 0.906025, 0.439952),
    se = c(0.095399, 0.088904, 0.063915)),
  twopl_auto = list(added = "cut_loc_theta cut_scale_theta", mapped = FALSE, ll = c(1445.56392, 1413.83352),
    est = c(-0.445765, 0.906118, 0.439977),
    se = c(0.0954, 0.088823, 0.063908)),
  a_ordlogit = list(added = "cut_loc_theta", mapped = FALSE, ll = c(2943.00746, 2895.22304),
    est = c(-0.73643, 0.723542, 1.29679),
    se = c(0.12852, 0.073174, 0.076334)),
  a_ordprobit = list(added = "cut_loc_theta", mapped = FALSE, ll = c(2569.70367, 2506.39956),
    est = c(-0.746798, 0.734931, 1.23682),
    se = c(0.11284, 0.064691, 0.060745)),
  a_pcm = list(added = "cut_loc_theta", mapped = FALSE, ll = c(2737.73903, 2682.70021),
    est = c(-0.712601, 0.698303, 1.24844),
    se = c(0.11655, 0.068037, 0.072202)),
  a_gpcm = list(added = "cut_loc_theta cut_scale_theta", mapped = FALSE, ll = c(2734.57937, 2679.08022),
    est = c(-0.496789, 0.869237, 0.486379),
    se = c(0.081193, 0.056198, 0.049885)),
  b_known = list(added = "", mapped = FALSE, ll = c(1446.80734, 1415.2789),
    est = c(0.655116, 1.22316),
    se = c(0.076051, 0.12962)),
  no_intercept = list(added = "cut_scale_theta", mapped = FALSE, ll = c(1485.94569, 1441.98815),
    est = c(0.86296, 0.500749),
    se = c(0.086244, 0.052953)),
  c_nonzero = list(added = "cut_scale_theta", mapped = TRUE, ll = c(1445.56247, 1413.83152),
    est = c(0.650376, 0.676455, 1.39307),
    se = c(0.13039, 0.12283, 0.2833)),
  d_fix0 = list(added = "", mapped = FALSE, ll = c(1469.0543, 1429.40346),
    est = c(1.05897, 0.676942, 1.19154),
    se = c(0.15312, 0.077375, 0.091587)),
  d_fix0_nob0 = list(added = "", mapped = FALSE, ll = c(1469.41021, 1430.65166),
    est = c(0.757092, 1.21551),
    se = c(0.06579, 0.089598)),
  d_fix2_slopes = list(added = "", mapped = FALSE, ll = c(1445.56247, 1413.83149),
    est = c(0.16988, 0.561535, 1.15641),
    se = c(0.15157, 0.10067, 0.16179)),
  marker = list(added = "", mapped = FALSE, ll = c(4193.61276, 4125.97825),
    est = c(-0.931228, 0.736481, 1.2727),
    se = c(0.096729, 0.062743, 0.057472)),
  known_mean = list(added = "cut_loc_theta cut_scale_theta", mapped = TRUE, ll = c(1445.56247, 1413.83146),
    est = c(-0.445706, 0.549939, 1.6475),
    se = c(0.095399, 0.079893, 0.22105)),
  other_data = list(added = "cut_loc_theta cut_scale_theta", mapped = TRUE, ll = c(1445.56247, 2246.54184),
    est = c(-0.540769, 0.690537, 0.088313, 0.679187, 1.24564),
    se = c(0.079643, 0.065416, 0.098664, 0.066547, 0.060609)),
  slopes_free = list(added = "cut_loc_theta", mapped = FALSE, ll = c(4412.07681, 4347.46989),
    est = c(-0.619595, 0.59531, 0.829242, 0.459677, 1.01349, 0.429977, 0.607582),
    se = c(0.096627, 0.032048, 0.039933, 0.035938, 0.049134, 0.045319, 0.055558)),
  icept_free = list(added = "cut_scale_theta", mapped = FALSE, ll = c(4412.07681, 4347.47466),
    est = c(0.849299, -0.556423, -0.277214, -0.0793008, 0.330712, 0.464731, 0.515993),
    se = c(0.049529, 0.057983, 0.074067, 0.061254, 0.093613, 0.075086, 0.04773)),
  two_groups = list(added = "", mapped = FALSE, ll = c(1509.42726, 1509.42726),
    est = c(1.14566, 0.976241, 1.55036),
    se = c(0.15782, 0.11274, 0.14564)),
  two_groups_g = list(added = "cut_loc_th1", mapped = FALSE, ll = c(1509.42726, 1535.36415),
    est = c(0.267426, 0.133277, 1.08108, 1.65208),
    se = c(0.1472, 0.07646, 0.12286, 0.16207)),
  matrix = list(added = "", mapped = FALSE, ll = c(1373.46954, 1373.46954),
    est = c(1.12827, -0.584492, 1.22442, 1.56605),
    se = c(0.20444, 0.13328, 0.23231, 0.14364)),
  dummy = list(added = "cut_loc_theta", mapped = FALSE, ll = c(1468.70561, 1428.95857),
    est = c(-0.689809, 0.677161, 1.18944),
    se = c(0.13137, 0.077301, 0.091552)),
  covariate = list(added = "", mapped = FALSE, ll = c(1468.33088, 1473.71148),
    est = c(1.28239, 1.53288),
    se = c(0.10078, 0.1204)),
  determ = list(added = "", mapped = FALSE, ll = c(1469.0543, 1473.87998),
    est = c(1.28321, 1.53188),
    se = c(0.10076, 0.12037)),
  weibull = list(added = "", mapped = FALSE, ll = c(4840.93508, 4767.44609),
    est = c(-0.520499, 0.508795, 0.857525),
    se = c(0.074226, 0.042367, 0.040125)),
  gamma = list(added = "cut_loc_theta", mapped = FALSE, ll = c(5100.71032, 5025.73601),
    est = c(-0.525078, 0.513461, 0.854603),
    se = c(0.074144, 0.042338, 0.040035)),
  poisson = list(added = "cut_scale_theta", mapped = FALSE, ll = c(4412.07681, 4347.47468),
    est = c(0.849318, -0.526351, 0.516002),
    se = c(0.049313, 0.087116, 0.047657)),
  schools = list(added = "", mapped = FALSE, ll = c(1421.43693, 1405.36069),
    est = c(-0.00513332, 0.708566, 1.47922),
    se = c(0.19065, 0.13916, 0.10554)),
  known_number = list(added = "", mapped = FALSE, ll = c(1469.0543, 1469.0543),
    est = c(1.36896),
    se = c(0.095925)),
  tie = list(added = "cut_loc_theta", mapped = FALSE, ll = c(1477.20874, 1437.56224),
    est = c(-0.682903, 0.670468, 1.17564),
    se = c(0.1302, 0.076612, 0.090824))
)

cr_model <- function(statements) eval(bquote(jaba_model({ ..(unname(statements)) }), splice = TRUE))
cr_used <- function(statements, d = cr_data) d[names(d) %in% unlist(lapply(statements, all.vars))]
# 裝了有同一規則的 jaba.rtmb 時，兩個引擎拆出來的模組要一字不差
cr_same <- function(statements, d = cr_data) {
  if (!requireNamespace("jaba.rtmb", quietly = TRUE)) return(invisible())
  ns <- asNamespace("jaba.rtmb")
  if (!exists("cut_units", ns, inherits = FALSE)) return(invisible())
  one <- function(f) {
    r <- tryCatch(suppressMessages(f(cr_model(statements), cr_used(statements, d))), error = \(e) conditionMessage(e))
    if (is.character(r)) return(r)
    text <- \(m) sort(vapply(as.list(m$expr)[-1], \(e) paste(deparse(e), collapse = " "), ""))
    list(text(r$m1), text(r$m2), as.character(r$added), as.character(r$mapped), r$notes, r$loose)
  }
  expect_identical(one(cut_modules), one(get("cut_modules", ns)), label = paste(deparse(statements[[length(statements)]]), collapse = " "))
}

test_that("jaba_cut() and jaba.rtmb agree on 32 models: what is held, what is added, estimates and SEs", {
  skip_if_no_torch()
  expect_identical(names(cr_models), names(cr_rtmb))
  for (nm in names(cr_models)) {
    ref <- cr_rtmb[[nm]]
    f <- suppressMessages(jaba_cut(cr_model(cr_models[[nm]]), cr_used(cr_models[[nm]]), se = "corrected", threads = 1L))
    tab <- summary(f)
    tab <- tab[!grepl("^u[[]", tab$par), ]
    expect_identical(paste(f$added, collapse = " "), ref$added, label = nm)
    expect_identical(length(f$mapped) > 0, ref$mapped, label = nm)
    expect_equal(c(f$stage1$value, f$stage2$value), ref$ll, tolerance = 1e-5, label = nm)
    expect_equal(tab$estimate, ref$est, tolerance = 1e-3, label = nm)
    if (!is.null(ref$se)) expect_equal(tab$se, ref$se, tolerance = 2e-3, label = nm)
    cr_same(cr_models[[nm]])
  }
})

test_that("jaba_cut() stops where the two steps differ in large samples, with the message of jaba.rtmb", {
  set.seed(1)
  N <- 2500
  J <- 5
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), x = rnorm(N) + 1)
  d$grp <- 1L + (d$x > 1)
  d$gx <- d$grp - 1
  d$x2 <- cos(seq_len(N))
  d$y <- as.numeric((0.8 * d$x + 1.2 * rnorm(N))[d$p] > seq(-1, 1, length.out = J)[d$i])
  b <- quote(b ~ normal(0, 5, dim = J) |> cut())
  group <- quote(theta ~ normal(g * gx, 1, dim = N))
  resp <- \(e) bquote(y ~ bernoulli(logit = .(e), observed = TRUE))
  mods <- \(st, d) cut_modules(cr_model(st), cr_used(st, d))
  stops <- function(st, message, data = d) {
    expect_error(mods(st, data), message)
    cr_same(st, data)
  }
  runs <- function(st, data = d) {
    expect_no_error(m <- mods(st, data))
    cr_same(st, data)
    m
  }
  # 各組有自己的題目參數；共變量和 theta 的預測變數無關時不停
  dif <- quote(dif ~ normal(0, 5) |> cut())
  stops(list(dif, b, cr_g, group, resp(quote(theta[p] - b[i] - dif * (i == 2) * gx[p]))), "predictors of `theta` \\(`gx`\\).*one latent variable")
  runs(list(dif, b, cr_g, group, resp(quote(theta[p] - b[i] - dif * (i == 2) * x2[p]))))
  # 各組做不同的題本；題本隨機分派時不停
  book <- function(form) {
    keep <- ifelse(form[d$p] == 1, d$i <= 3, d$i >= 3)
    utils::modifyList(d, lapply(d[c("p", "i", "y")], `[`, keep))
  }
  rasch <- resp(quote(theta[p] - b[i]))
  stops(list(b, cr_g, group, rasch), "read different parameters", book(d$grp))
  set.seed(8)
  runs(list(b, cr_g, group, rasch), book(sample(2, N, TRUE)))
  # 一題讀到兩個相關的潛在變數；兩個潛在變數只以和出現；三維的陣列
  stops(list(quote(l ~ normal(0, 5) |> cut()), quote(r ~ normal(0, 5)), quote(v ~ normal(r * theta, 1, dim = N)), b, cr_g, group,
    resp(quote(theta[p] - b[i] + l * (i == 2) * v[p]))), "read both.*related")
  stops(list(quote(m ~ normal(0, 5)), quote(v ~ normal(m, 1, dim = N)), b, cr_g, group, resp(quote(theta[p] + v[p] - b[i]))), "read `theta` and `v` only together")
  stops(list(b, cr_g, quote(theta ~ normal(g, 1, dim = c(N, 2, 2))), resp(quote(theta[p, 1, 2] - b[i]))), "is an array")
})

test_that("jaba_cut() stops when the first step cannot determine a cut parameter", {
  skip_if_no_torch()
  # 只切斷 DIF：第一步只留第二組，題 3 的難度與 DIF 只以和出現
  set.seed(16)
  H <- 300
  J <- 4
  d <- list(H = H, J = J, q = rep(1:H, J), k = rep(1:J, each = H), only3 = c(0, 0, NA, 0))
  d$y1 <- rbinom(H * J, 1, plogis(rnorm(H)[d$q]))
  d$y2 <- rbinom(H * J, 1, plogis(rnorm(H, 1)[d$q] - 0.6 * (d$k == 3)))
  st <- \(b) list(bquote(b ~ .(b)), quote(dif ~ normal(0, 5, dim = J) |> fix(only3) |> cut()), quote(m2 ~ normal(0, 5)), quote(s1 ~ half_normal(2)),
    quote(s2 ~ half_normal(2)), quote(th1 ~ normal(0, s1, dim = H)), quote(th2 ~ normal(m2, s2, dim = H)),
    quote(y1 ~ bernoulli(logit = th1[q] - b[k], observed = TRUE)), quote(y2 ~ bernoulli(logit = th2[q] - b[k] - dif[k], observed = TRUE)))
  expect_error(jaba_cut(cr_model(st(quote(normal(0, 5, dim = J)))), d), "do not determine `dif`.*`dif` and `b` cannot be told apart.*cut\\(\\)` after the prior of `b`")
  expect_null(cut_modules(cr_model(st(quote(normal(0, 5, dim = J) |> cut()))), d)$loose)
  cr_same(st(quote(normal(0, 5, dim = J))), d)
})

test_that("jaba_cut(): a weak relation that the first step leaves out is printed with its size", {
  skip_if_no_torch()
  set.seed(15)
  N <- 2000
  J <- 6
  d <- list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N), x = rnorm(N))
  th <- 0.8 * d$x + 0.7 * rnorm(N)
  d$z <- 0.2 * d$x + sqrt(1 - 0.2^2) * rnorm(N)
  d$zi <- (d$i == 2) * d$z[d$p]
  d$h <- as.numeric(d$i == 2)
  d$y <- rbinom(N * J, 1, plogis(th[d$p] - seq(-1, 1, length.out = J)[d$i] - 0.5 * d$zi))
  st <- list(quote(b ~ normal(0, 5, dim = J) |> cut()), quote(dd ~ normal(0, 5) |> cut()), cr_g, cr_sw, quote(theta ~ normal(g * x, sw, dim = N) |> quadrature(points = 11)),
    quote(y ~ bernoulli(logit = theta[p] - b[i] - dd * zi, observed = TRUE)))
  size <- sprintf("theta.*weakly related to the predictors of `theta` \\(`x`\\), R\\^2 = %s", format(signif(cor(d$x, d$z)^2, 2)))
  expect_message(f <- jaba_cut(cr_model(st), cr_used(st, d), se = "naive"), size)
  out <- gsub(" +", " ", paste(capture.output(print(f)), collapse = " "))
  expect_match(out, paste0("note: .*", size))
  expect_match(out, "theta: the origin is the one stage 1 set")
  cr_same(st, d)
  # 沒有關聯時不印
  none <- utils::modifyList(d, list(zi = (d$i == 2) * rnorm(N)[d$p]))
  expect_null(cut_modules(cr_model(st), cr_used(st, none))$notes)
  # 一列讀到兩個弱相關的潛在變數
  two <- list(quote(b ~ normal(0, 5, dim = J) |> cut()), quote(l ~ normal(0, 5) |> cut()), cr_g, quote(r ~ normal(0, 5)), quote(theta ~ normal(g * x, 1, dim = N)),
    quote(v ~ normal(r * z, 1, dim = N)), quote(y ~ bernoulli(logit = theta[p] - b[i] + l * h * v[p], observed = TRUE)))
  expect_match(cut_modules(cr_model(two), cr_used(two, d))$notes, "read both `theta` and `v`, which are weakly related", all = FALSE)
  cr_same(two, d)
})
