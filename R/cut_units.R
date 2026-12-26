# cut() 兩步之間的原點與單位（dsl_cut.R 的 cut_modules() 用）
#
# 來源：jaba.rtmb 的 R/cut_units.R（3e329da），規則相同：第一步固定什麼、第二步加什麼、什麼時候停、印什麼。
# 「# ---- 和 jaba.rtmb 相同的函數 ----」以下照抄，兩邊要一起改（test-cut-shared.R 會提醒）；以上改成不需要 RTMB：各列的對數密度由 IR 直接算
# （cut_logdens()，不經過引擎），導數用七點的差分。適合搬到 jaba.ir，讓兩個引擎用同一份。
#
# 測量模組 p(y | theta, psi, xi)（psi 切斷、xi 沒有切斷）在 theta -> c + k * theta 之下，若有參數的變動能抵消，
# theta 的原點（c）或單位（k）就沒有定住。所有抵消得了的 (c, k) 是一個線性空間 L，由模式的導數算出來，和分配的種類、
# 參數怎麼寫（切點、tie()、fix()、資料裡的已知難度、決定性變數）無關：
#   第一步：theta ~ normal(m, s)。L 有單位的方向時 s = 1，有原點的方向時 m = 0；其餘的 m、s 由資料估計。
#   第二步：第一步的 psi 和結構模式的 theta 差 L 裡的一個變換。結構模式的參數自己吸收得了（自由的截距、自由的 SD），
#   或 psi 不受影響時，不用加；否則每個方向加一個參數：
#     位置：theta 的平均數加 cut_loc；單位：theta 的 SD 乘 cut_scale（平均數裡的係數吸收其餘的部分）；
#     這兩種寫法表示不了時（平均數裡有已知的部分、別的資料也讀 theta），theta 的分配照原樣，測量式讀
#     cut_loc + p + cut_scale * (theta - p)，p 是 L 裡不動的點。
#   幾個潛在變數的方向可以連在一起（兩組各一個 theta、共用題目：兩個原點一起動），L 照樣算得出來。
# 兩步在大樣本下仍然不同的情形由 cut_check_design() 停下。
#
# 只有 jaba.torch 有的：cut(from = )、潛在變數有 fix() 固定的元素、切斷的參數的先驗有未知數、類別的潛在變數。

# 主函數。mo（cut_modules() 給的）：stmts、peeled（全部敘述）、latent（模組 1 換掉分配的潛在變數）、prior（它們的平均數、
# SD、已知的平均數、欄數、jaba 加的名稱）、first（模組 1 其餘的敘述）、data1（模組 1 的資料）、obs1（模組 1 的觀測變數）、
# measure、obs（讀到 psi 的全部觀測式與它們的上游；沒寫 from 時和模組 1 相同）、psi、is_stoch、data、inits、mk。
# 回傳 m1（模組 1 裡潛在變數的敘述）、stmts（第二步改寫過的敘述）、added（第二步加的參數的敘述）、mapped（測量式讀換算過的
# 潛在變數）、starts（jaba 加的參數的起始值）、notes（要印出來的話）與 loose（測量模組定不出來的切斷的參數）
cut_units <- function(mo) {
  cells <- do.call(rbind, lapply(mo$latent, \(v) data.frame(var = v, col = seq_len(mo$prior[[v]]$n_col), known = mo$prior[[v]]$known)))
  own <- lapply(stats::setNames(nm = mo$latent), \(v) which(cells$var == v))
  # jaba 加的參數。size：欄數；at：固定的值（NA 是自由）
  normal_prior <- function(size, sd = 5) if (size == 1) call("normal", 0, sd) else call("normal", 0, sd, dim = size)
  sd_prior <- function(size) if (size == 1) quote(half_normal(1)) else call("half_normal", 1, dim = size)
  hold <- function(prior, at) if (all(is.na(at))) prior else call("fix", prior, if (length(at) == 1) at else as.call(c(as.name("c"), as.list(at))))
  tilde <- function(nm, rhs) call("~", as.name(nm), rhs)
  dist <- function(v, mu, s, kind) tilde(v, cut_wrap(mo$prior[[v]]$rebuild(mu, s, kind), mo$peeled[[v]]$wraps))
  starts <- list()
  start <- function(nm, at, value) starts[[nm]] <<- if (all(is.na(at))) rep(value, length(at))
  # 模組 1：潛在變數 v 的平均數 mean 與 SD sd（每欄一個，NA 是自由）
  first <- function(v, mean, sd) {
    pr <- mo$prior[[v]]
    out <- list()
    if (anyNA(mean) || length(unique(mean)) > 1) {
      mu <- as.name(pr$mean_name)
      out[[pr$mean_name]] <- tilde(pr$mean_name, hold(normal_prior(pr$n_col), mean))
      start(pr$mean_name, mean, 0)
    } else {
      mu <- mean[1]
    }
    one <- !anyNA(sd)
    if (one && pr$marked) {
      s <- 1
    } else {
      # 沒有寫積分管線時，看先驗有沒有未知數來決定是不是潛在變數；normal(0, 1) 沒有，每個人的 θ 會被當成一個參數來估。
      # SD 寫成固定在 1 的參數，和原模式一樣自動積掉
      s <- as.name(pr$sd_name)
      out[[pr$sd_name]] <- tilde(pr$sd_name, hold(sd_prior(if (one) 1 else pr$n_col), if (one) 1 else sd))
      if (!one) start(pr$sd_name, sd, 1)
    }
    out[[v]] <- dist(v, mu, s, "sd")
    out
  }
  # 結構模式：平均數加 loc、SD 乘 scale（名稱或式子；NULL 是不加）
  second <- function(v, loc = NULL, scale = NULL) {
    pr <- mo$prior[[v]]
    mu <- if (is.null(loc)) pr$mu else call("+", loc, pr$mu)
    s <- if (is.null(scale)) pr$scale else call("*", scale, pr$scale)
    dist(v, mu, s, pr$kind)
  }
  build <- function(stmts, data, soft = mo$psi) {
    m <- mo$mk(stmts)
    st <- c(starts, mo$inits)
    cut_probe(m, data, st[names(st) %in% all.vars(m$expr) & lengths(st) > 0], soft, mo$psi)
  }

  # 第一步：平均數與 SD 都自由時，哪些方向沒有定住
  wide1 <- do.call(c, lapply(mo$latent, \(v) first(v, rep(NA_real_, length(own[[v]])), rep(NA_real_, length(own[[v]])))))
  probe1 <- build(c(wide1, mo$first), mo$data1)
  null1 <- cut_null(probe1)
  s1 <- cut_step1(null1, cells, probe1$psi_par)
  # 方向的係數不能隨參數的值改變（換一個點再算一次）
  if (any(rowSums(s1$gen != 0) > 1)) {
    again <- cut_step1(cut_null(probe1, seed = 7), cells, probe1$psi_par)
    if (!isTRUE(all.equal(s1$gen, again$gen, tolerance = 1e-4))) cut_stop_map(mo$latent[1])
  }
  # fix() 固定潛在變數的元素：固定值定住原點，單位要兩個不同的固定值（或測量模組自己定）
  for (v in intersect(mo$held, mo$latent)) {
    if (any(s1$gen[s1$scale, own[[v]]] != 0)) cut_stop_held(v, mo)
  }

  # 第二步：原模式加上每欄的位置與 SD 倍數，停在 0 與 1
  wide2 <- mo$stmts
  extra <- list()
  for (v in mo$latent) {
    pr <- mo$prior[[v]]
    wide2[[v]] <- second(v, as.name(pr$loc_name), as.name(pr$scale_name))
    extra[[pr$loc_name]] <- tilde(pr$loc_name, normal_prior(pr$n_col))
    extra[[pr$scale_name]] <- tilde(pr$scale_name, sd_prior(pr$n_col))
    starts[[pr$loc_name]] <- rep(0, pr$n_col)
    starts[[pr$scale_name]] <- rep(1, pr$n_col)
  }
  name_of <- \(what) vapply(cells$var, \(v) mo$prior[[v]][[what]], "")
  probe2 <- build(c(extra, wide2), mo$data)
  null2 <- cut_null(probe2, hold = names(extra))
  s2 <- cut_step2(null2, cells, s1, name_of("loc_name"), name_of("scale_name"))
  index <- function(stmts, data) data[intersect(cut_index_names(stmts), names(data))]
  notes <- cut_check_design(probe1, null1, probe2, null2, mo$latent, mo$obs1,
    lapply(mo$prior, \(pr) intersect(unique(c(all.vars(pr$mu), all.vars(pr$scale))), names(mo$data))), mo$obs,
    labels = c(index(mo$first, mo$data1), index(mo$stmts, mo$data)))

  m1 <- do.call(c, lapply(mo$latent, \(v) first(v, s1$mean[own[[v]]], s1$sd[own[[v]]])))
  natural1 <- cut_natural(probe1, null1)
  out <- list(m1 = m1, stmts = list(), added = list(), mapped = unique(cells$var[s2$map]), starts = starts,
    notes = notes, loose = cut_loose(natural1, probe1$psi_par, natural1$labels) %||%
      cut_loose_elements(probe1, mo, \(v) build(c(wide1, mo$first), mo$data1, c(mo$psi, v))))
  if (!is.null(out$loose$elements)) out$loose$empty <- cut_empty(probe1, out$loose$elements, mo$obs1)
  if (length(s2$add) == 0) return(out)

  # 每個方向一個參數，名稱照它的樞紐：同一個矩陣的各欄合成一個向量
  n <- nrow(cells)
  gen <- s1$gen[s2$add, , drop = FALSE]
  is_scale <- s1$scale[s2$add]
  piv <- s1$pivot[s2$add]
  k <- gen[, seq_len(n), drop = FALSE]
  shift <- gen[, n + seq_len(n), drop = FALSE]
  # cut(from = )：第一步沒有用到的資料也讀 psi 時，測量式的換算要對它們也成立
  if (length(out$mapped) > 0 && mo$from) {
    whole <- cut_step1(cut_null(build(c(wide1, mo$first[setdiff(names(mo$first), mo$measure)], mo$stmts[mo$measure]), mo$data1)), cells, probe1$psi_par)
    b <- cut_span(t(whole$gen))
    if (any(!apply(gen, 1, cut_within, b))) cut_stop_map(out$mapped[1])
  }
  par <- ifelse(is_scale, name_of("scale_name")[piv], name_of("loc_name")[piv])
  for (nm in unique(par)) {
    i <- which(par == nm)
    v <- cells$var[piv[i[1]]]
    size <- length(own[[v]])
    # 沒有加參數的欄：位置固定在 0，尺度固定在 1
    at <- rep(if (is_scale[i[1]]) 1 else 0, size)
    at[cells$col[piv[i]]] <- NA
    out$added[[nm]] <- tilde(nm, hold(if (is_scale[i[1]]) sd_prior(size) else normal_prior(size), at))
    out$starts[[nm]] <- if (all(is.na(at))) rep(if (is_scale[i[1]]) 1 else 0, size)
  }
  times <- \(a, x) if (isTRUE(all.equal(a, 1))) x else call("*", a, x)
  add_up <- \(x) if (length(x) > 0) Reduce(\(a, b) call("+", a, b), x)
  # 每個潛在變數：位置（loc）、尺度（scale）與不動的點（p）。index：矩陣的欄（測量式裡用）
  parts_of <- function(v, index = NULL) {
    cell <- own[[v]]
    touch <- which(rowSums(k[, cell, drop = FALSE] != 0 | shift[, cell, drop = FALSE] != 0) > 0)
    # 矩陣的一欄只能有自己的方向；一個變數最多一個有不動點的尺度
    if (length(cell) > 1 && any(vapply(touch, \(i) !piv[i] %in% cell || sum(gen[i, ] != 0) > 1, NA))) cut_stop_array(v)
    ref <- \(i) if (is.null(index) || length(cell) == 1) as.name(par[i]) else call("[", as.name(par[i]), index)
    sc <- touch[is_scale[touch]]
    lo <- touch[!is_scale[touch]]
    if (length(cell) > 1) {
      sc <- sc[!duplicated(par[sc])]
      lo <- lo[!duplicated(par[lo])]
      return(list(loc = if (length(lo) > 0) ref(lo), scale = if (length(sc) > 0) ref(sc), p = 0))
    }
    p <- 0
    for (i in sc) {
      if (k[i, cell] == 0) cut_stop_map(v)
      if (shift[i, cell] != 0 && length(sc) > 1) cut_stop_map(v)
      p <- p - shift[i, cell] / k[i, cell]
    }
    scales <- lapply(sc, \(i) if (k[i, cell] == 1) ref(i) else call("^", ref(i), k[i, cell]))
    list(loc = add_up(lapply(lo, \(i) times(shift[i, cell], ref(i)))),
      scale = if (length(scales) > 0) Reduce(\(a, b) call("*", a, b), scales), p = p)
  }
  for (v in setdiff(mo$latent, out$mapped)) {
    x <- parts_of(v)
    if (!is.null(x$loc) || !is.null(x$scale)) out$stmts[[v]] <- second(v, x$loc, x$scale)
  }
  if (length(out$mapped) > 0) out$stmts <- c(out$stmts, cut_map_measure(mo, out$mapped, parts_of))
  out
}


# 訊息裡 jaba_cut() 加的名稱換成說明：它們不在使用者的模式裡
cut_own_names <- function(txt) {
  for (k in c("mean", "loc", "sd", "scale")) {
    txt <- gsub(sprintf("`cut_%s_([^`]*)`", k), sprintf("the %s of `\\1` that jaba_cut() estimates", if (k %in% c("mean", "loc")) "mean" else "SD"), txt)
  }
  txt
}

# 固定值只定住原點：說出斜率的名稱
cut_stop_held <- function(v, mo) {
  exprs <- lapply(mo$first, `[[`, 3)
  a <- unique(unlist(lapply(exprs, paired_names, ops = "*", a = v, b = setdiff(names(mo$first), mo$obs1))))
  a <- if (length(a) > 0) a[1] else mo$psi[1]
  stop(sprintf(paste0("jaba_cut: fix() holds `%s` at one value only, which does not set its scale while `%s` is free. ",
    "Fix two or more different values, or fix an element of `%s` in place of `%s`"), v, a, a, v), call. = FALSE)
}

# ---- 由 IR 直接算的部分（jaba.rtmb 用 RTMB 的導數）----

# 一個模組，準備好逐列計算：
#   ir、layers；p、names、lower、upper：外層參數的自由向量（gen_program() 的尺度）；soft：先驗有未知數的切斷的參數。
#   第一步把它們用 Laplace 積掉，但是它們的先驗不能用來定原點（題數少時先驗的平均和題目的平均不同），
#   所以這裡當成參數，它們自己的先驗不算；
#   latent：潛在變數；eval：各列的計算計畫；psi_par：切斷的參數在外層參數裡的名稱（tie() 的是 <名稱>_free）
# as_par：當成參數的（切斷的參數；cut_loose_elements() 加上先驗有未知數的難度）
cut_probe <- function(model, data, inits, as_par, psi = as_par) {
  prog <- tryCatch(suppressWarnings(suppressMessages(gen_plan(model, data, inits = inits))), error = function(e) {
    # 訊息裡可能有 jaba_cut() 加的名稱：換成使用者的
    stop("cut_fit: a module could not be turned into a function: ", cut_own_names(conditionMessage(e)), call. = FALSE)
  })
  ir <- prog$meta$ir
  lay <- ir$layer$vars
  tie <- prog$meta$tr$tie %||% list()
  soft <- intersect(c(as_par, unlist(lapply(tie[intersect(names(tie), as_par)], `[[`, "free_var"))), c(lay$random, lay$sr))
  psi_par <- unique(unlist(lapply(psi, \(v) if (is.null(tie[[v]])) v else tie[[v]]$free_var)))
  # 進目標函數的隨機列，加上被加總的類別自己的列
  rows <- which(ir$row_stoch & ir$layer$row_in_obj)
  rows <- union(rows, unlist(lapply(ir$layer$mz_list, `[[`, "z_gid")))
  rows <- setdiff(rows, ir_var_rows(ir, soft))
  # 設限的資料：反應是 NA 的那一列由它的分配引數代表
  code <- rows[vapply(rows, \(g) identical(ir$decls[[ir$row_decl[g]]]$dist, "dinterval"), NA)]
  if (length(code) > 0) {
    y <- unique(unlist(lapply(code, \(g) ir_stoch_parents(ir, g))))
    rows <- union(setdiff(rows, code), y[!ir$row_obs[y]])
  }
  rows <- sort(rows)
  # 外層參數只留有列讀到的（例如只有切斷的參數的先驗用到的 SD 就沒有）
  reads <- lapply(stats::setNames(nm = c(names(ir$layer$transform), soft)), \(v) cut_row_reads(ir, v, rows))
  reads <- reads[vapply(reads, nrow, 1L) > 0]
  names_p <- names(prog$par)
  list(ir = ir, layers = lay, latent = setdiff(c(lay$random, lay$sr), soft), soft = soft, reads = reads, psi_par = psi_par,
    p = unname(prog$par), names = names_p, lower = unname(prog$lower), upper = unname(prog$upper), rows = rows, eval = cut_eval_plan(ir, rows))
}

# 對數密度，一次一批列：x 是長度 n 的向量，引數是長度 n 的向量，或 n x C 的矩陣（切點、類別機率）。
# 名稱是 IR 的分配名稱。常數項可以省略（只用導數），但是不能省略和引數有關的項
cut_logdens <- local({
  lse <- function(z) {
    m <- do.call(pmax, lapply(seq_len(ncol(z)), \(j) z[, j]))
    m + log(rowSums(exp(z - m)))
  }
  pick <- function(z, x) z[cbind(seq_along(x), x)]
  # 序位：上下切點減 eta；diff 是中間類別的 log(F(u) - F(l))
  ordinal <- function(x, eta, cut, low, diff) {
    cut <- as.matrix(cut) - eta
    k <- ncol(cut) + 1
    out <- numeric(length(x))
    i <- x == 1
    out[i] <- low(cut[i, 1], TRUE)
    i <- x == k
    out[i] <- low(cut[i, k - 1], FALSE)
    i <- which(x > 1 & x < k)
    if (length(i) > 0) out[i] <- diff(cut[cbind(i, x[i])], cut[cbind(i, x[i] - 1)])
    out
  }
  # sum_{h < x} disc * (eta - cut[h]) 減去 log 總和
  credit <- function(x, a) {
    step <- as.matrix(a$disc * (a$eta - as.matrix(a$cut)))
    z <- cbind(0, step)
    for (j in seq_len(ncol(step))) z[, j + 1] <- z[, j] + step[, j]
    pick(z, x) - lse(z)
  }
  bern <- \(x, f) ifelse(x == 1, f(TRUE), f(FALSE))
  list(
    dnorm = \(x, a) stats::dnorm(x, a$mean, a$sd, log = TRUE),
    dlnorm = \(x, a) stats::dlnorm(x, a$meanlog, a$sdlog, log = TRUE),
    dt = \(x, a) stats::dt((x - a$mu) / a$sigma, a$df, log = TRUE) - log(a$sigma),
    dlogis = \(x, a) stats::dlogis(x, a$location, a$scale, log = TRUE),
    dexp = \(x, a) stats::dexp(x, a$rate, log = TRUE),
    dgamma = \(x, a) stats::dgamma(x, shape = a$shape, scale = a$scale, log = TRUE),
    dinvgamma = \(x, a) -a$shape * log(a$rate) - lgamma(a$shape) - (a$shape + 1) * log(x) - 1 / (a$rate * x),
    dweib = \(x, a) stats::dweibull(x, a$shape, a$scale, log = TRUE),
    dbeta = \(x, a) stats::dbeta(x, a$shape1, a$shape2, log = TRUE),
    dunif = \(x, a) stats::dunif(x, a$min, a$max, log = TRUE),
    dbern = \(x, a) bern(x, \(one) if (one) log(a$prob) else log1p(-a$prob)),
    dbern_logit = \(x, a) bern(x, \(one) stats::plogis(a$eta, lower.tail = one, log.p = TRUE)),
    dbern_probit = \(x, a) bern(x, \(one) stats::pnorm(a$eta, lower.tail = one, log.p = TRUE)),
    dbern_cloglog = \(x, a) bern(x, \(one) if (one) log(-expm1(-exp(a$eta))) else -exp(a$eta)),
    dbin = \(x, a) x * log(a$prob) + (a$size - x) * log1p(-a$prob),
    dbin_logit = \(x, a) x * stats::plogis(a$eta, log.p = TRUE) + (a$size - x) * stats::plogis(-a$eta, log.p = TRUE),
    dbin_probit = \(x, a) x * stats::pnorm(a$eta, log.p = TRUE) + (a$size - x) * stats::pnorm(-a$eta, log.p = TRUE),
    dpois = \(x, a) x * log(a$lambda) - a$lambda,
    dpois_log = \(x, a) x * a$log_lambda - exp(a$log_lambda),
    dnegbin = \(x, a) lgamma(x + a$size) - lgamma(a$size) + a$size * log(a$prob) + x * log1p(-a$prob),
    dzipois = \(x, a) ifelse(x == 0, log(a$zi + (1 - a$zi) * exp(-a$lambda)), log1p(-a$zi) + x * log(a$lambda) - a$lambda),
    dshash = \(x, a) {
      z <- (x - a$mu) / a$sigma
      u <- a$tau * asinh(z) - a$nu
      stats::dnorm(sinh(u), log = TRUE) + abs(u) + log1p(exp(-2 * abs(u))) + log(a$tau) - 0.5 * log1p(z^2) - log(a$sigma)
    },
    dald = \(x, a) {
      u <- (x - a$mu) / a$sigma
      log(a$tau * (1 - a$tau) / a$sigma) - u * (a$tau - (u < 0))
    },
    dloglik = \(x, a) a$ll,
    dcat = \(x, a) log(pick(as.matrix(a$prob), x)) - log(rowSums(as.matrix(a$prob))),
    dcatlogit = \(x, a) pick(as.matrix(a$z), x) - lse(as.matrix(a$z)),
    dordlogit = \(x, a) ordinal(x, a$eta, a$cut, \(q, lower) stats::plogis(q, lower.tail = lower, log.p = TRUE),
      \(u, l) log(-expm1(l - u)) + stats::plogis(-l, log.p = TRUE) + stats::plogis(u, log.p = TRUE)),
    dordprobit = \(x, a) ordinal(x, a$eta, a$cut, \(q, lower) stats::pnorm(q, lower.tail = lower, log.p = TRUE), \(u, l) {
      # 兩個都在右尾時用右尾相減
      hi <- ifelse(l > 0, -l, u)
      lo <- ifelse(l > 0, -u, l)
      hi <- stats::pnorm(hi, log.p = TRUE)
      hi + log(-expm1(stats::pnorm(lo, log.p = TRUE) - hi))
    }),
    dpcm = credit,
    dtppcm = credit,
    dmnorm = \(x, a) vapply(seq_len(nrow(x)), \(i) {
      row <- \(v) if (is.list(v)) v[[i]] else v[i, ]
      r <- chol(as.matrix(a$cov[[i]]))
      z <- backsolve(r, x[i, ] - as.vector(row(a$mean)), transpose = TRUE)
      -sum(z^2) / 2 - sum(log(diag(r)))
    }, 0)
  )
})
# 截斷的分配要的 F(q)
cut_logdens_cdf <- list(
  dnorm = \(q, a) stats::pnorm(q, a$mean, a$sd),
  dlnorm = \(q, a) stats::plnorm(q, a$meanlog, a$sdlog),
  dt = \(q, a) stats::pt((q - a$mu) / a$sigma, a$df),
  dlogis = \(q, a) stats::plogis(q, a$location, a$scale),
  dexp = \(q, a) stats::pexp(q, a$rate),
  dgamma = \(q, a) stats::pgamma(q, shape = a$shape, scale = a$scale),
  dweib = \(q, a) stats::pweibull(q, a$shape, a$scale),
  dbeta = \(q, a) stats::pbeta(q, a$shape1, a$shape2)
)

# rows（隨機列）與它們要用的決定性列，依計算順序分批：同一層、同一個宣告的列一次算完（row_values()），算不完的一列一列算
cut_eval_plan <- function(ir, rows) {
  up <- ir_ancestors(ir, rows)
  g <- sort(c(up[!ir$row_stoch[up]], rows))
  if (length(g) == 0) return(list(groups = list(), fun = baseenv(), n_row = ir_n_rows(ir)))
  lev <- ir_row_levels(ir, g)
  key <- paste(lev, ir$row_decl[g])
  elems <- vector("list", ir_n_rows(ir))
  for (v in names(ir$def)) {
    e <- which(!is.na(ir$def[[v]]))
    parts <- split(e, ir$def[[v]][e])
    elems[as.integer(names(parts))] <- parts
  }
  groups <- lapply(split(g, factor(key, levels = unique(key[order(lev, ir$row_decl[g])]))), \(b) {
    d <- ir$decls[[ir$row_decl[b[1]]]]
    el <- elems[b]
    dist <- d$dist
    args <- if (d$type == "stoch") ir_dist_args(d)
    design <- lapply(args, cut_linear)
    # 連結函數接近 0 或 1 時機率的 log 沒有精度：直接用連結的那一邊
    link <- if (dist %in% c("dbern", "dbin") && is.call(args$prob) && length(args$prob) == 2) {
      f <- c(ilogit = "logit", expit = "logit", plogis = "logit", iprobit = "probit", phi = "probit", pnorm = "probit", icloglog = "cloglog")[
        as.character(args$prob[[1]])[1]]
      if (!is.na(f) && paste0(dist, "_", f) %in% names(cut_logdens)) paste0(dist, "_", f)
    } else if (identical(dist, "dpois") && is.call(args$lambda) && identical(args$lambda[[1]], as.name("exp"))) {
      "dpois_log"
    }
    if (length(link) == 1) {
      from <- if (link == "dpois_log") "lambda" else "prob"
      args[[if (link == "dpois_log") "log_lambda" else "eta"]] <- args[[from]][[2]]
      args[[from]] <- NULL
      dist <- link
    }
    bounds <- if (isTRUE(d$truncated)) as.list(d$rhs)[intersect(names(as.list(d$rhs)), c("lower_", "upper_"))]
    list(rows = b, n = length(b), d = d, dist = dist, target = d$target, stoch = d$type == "stoch",
      el = if (length(unique(lengths(el))) == 1) matrix(unlist(el), length(b), byrow = TRUE) else el,
      grid = as.list(as.data.frame(d$grid[b - ir$gid0[ir$row_decl[b[1]]], , drop = FALSE])),
      args = if (d$type == "stoch") c(args, bounds) else list(value = d$rhs), design = c(design, bounds), slow = new.env(parent = emptyenv()))
  })
  # mixture() 展開後的函數，和使用者寫在工作環境裡的函數
  mix <- function(lw, lps) {
    v <- lw + lps
    m <- max(v)
    if (!is.finite(m)) m else m + log(sum(exp(v - m)))
  }
  lpdf <- lapply(cut_logdens, \(f) function(x, ...) f(x, lapply(list(...), \(v) if (length(v) > 1) matrix(v, 1) else v)))
  names(lpdf) <- paste0("lpdf_", names(cut_logdens))
  known <- list2env(c(lpdf, list(log_mix = \(p, a, b) mix(log(c(p, 1 - p)), c(a, b)), log_mix_k = \(w, ...) mix(log(w), c(...)),
    inprod = \(a, b) sum(a * b))), parent = ir_fun_env())
  names_all <- unique(unlist(lapply(ir$decls, \(d) all.names(d$rhs))))
  mine <- names_all[!names_all %in% c(names(ir$vars), names(ir$inputs)) & !vapply(names_all, exists, NA, envir = known, mode = "function")]
  user <- Filter(is.function, sapply(mine, \(f) tryCatch(gen_user_fun(f), error = \(e) NULL), simplify = FALSE))
  list(groups = unname(groups), fun = list2env(user, parent = known), n_row = ir_n_rows(ir))
}

# 引數是連結函數的反函數（plogis(E)、pnorm(E)、exp(E)、手寫的 logistic）時，回傳裡面的線性預測式 E，其餘照原樣。
# 看各列讀到什麼時用：機率是共變量的曲線函數，會讓 cut_related() 的 R^2 偏大（同 jaba.rtmb 的 cut_row_args()）
cut_linear <- function(e) {
  strip <- function(x) {
    while (is.call(x) && identical(x[[1]], as.name("(")) && length(x) == 2) x <- x[[2]]
    x
  }
  inner <- function(x, funs = "exp") {
    x <- strip(x)
    if (is.call(x) && length(x) == 2 && is.name(x[[1]]) && as.character(x[[1]]) %in% funs) x[[2]]
  }
  known <- inner(e, c("exp", "ilogit", "expit", "plogis", "iprobit", "phi", "pnorm", "icloglog"))
  if (!is.null(known)) return(known)
  # 1 / (1 + exp(A)) 與 exp(E) / (1 + exp(E))
  x <- strip(e)
  if (!is.call(x) || !identical(x[[1]], as.name("/"))) return(e)
  den <- strip(x[[3]])
  if (!is.call(den) || !identical(den[[1]], as.name("+")) || length(den) != 3) return(e)
  one <- which(c(identical(strip(den[[2]]), 1), identical(strip(den[[3]]), 1)))
  a <- if (length(one) == 1) inner(den[[4 - one]])
  if (is.null(a)) return(e)
  if (identical(strip(x[[2]]), 1)) return(call("-", call("(", a)))
  if (identical(inner(x[[2]]), a)) a else e
}

# 一個引數在一批列的值：長度 n 的向量、n x C 的矩陣，或（每列一個矩陣時）list
cut_eval_arg <- function(e, b, name, env) {
  if (is.null(b$slow[[name]])) {
    v <- row_values(e, b$grid, b$n, env)
    if (!is.null(v)) return(v)
    b$slow[[name]] <- TRUE
  }
  v <- lapply(seq_len(b$n), \(r) eval(e, lapply(b$grid, `[`, r), env))
  if (all(lengths(v) == 1)) return(as.numeric(unlist(v)))
  if (any(vapply(v, is.matrix, NA)) || length(unique(lengths(v))) > 1) return(v)
  matrix(as.numeric(unlist(v)), b$n, byrow = TRUE)
}

# 照計算順序走一遍。fold(b, x, a)：一批隨機列的值 x 與引數 a 縮成每列一個數
cut_eval <- function(pr, values, fold = cut_fold_density) {
  ir <- pr$ir
  env <- list2env(c(ir$inputs[setdiff(names(ir$inputs), names(values))], values), parent = pr$eval$fun)
  out <- rep(NA_real_, pr$eval$n_row)
  for (b in pr$eval$groups) {
    e <- if (b$stoch && identical(fold, cut_fold_design)) b$design else b$args
    a <- lapply(stats::setNames(nm = names(e)), \(nm) cut_eval_arg(e[[nm]], b, nm, env))
    x <- env[[b$target]]
    if (!b$stoch) {
      if (is.matrix(b$el)) x[as.vector(b$el)] <- as.vector(as.matrix(a$value)) else for (r in seq_len(b$n)) x[b$el[[r]]] <- as.vector(a$value[[r]])
      assign(b$target, x, envir = env)
      next
    }
    x <- if (is.matrix(b$el)) matrix(x[as.vector(b$el)], b$n) else lapply(b$el, \(e) x[e])
    if (is.matrix(x) && ncol(x) == 1) x <- as.vector(x)
    out[b$rows] <- suppressWarnings(fold(b, x, a))
  }
  out
}
cut_fold_density <- function(b, x, a) {
  f <- cut_logdens[[b$dist]]
  cdf <- cut_logdens_cdf[[b$dist]]
  trunc <- isTRUE(b$d$truncated)
  if (is.null(f) || trunc && is.null(cdf) || is.list(x)) return(cut_fold_args(b, x, a))
  out <- f(x, a)
  if (trunc) out <- out - log(cdf(a$upper_ %||% Inf, a) - cdf(a$lower_ %||% -Inf, a))
  # 沒有值的（設限的資料）
  none <- is.na(rowSums(as.matrix(x)))
  if (any(none)) out[none] <- cut_fold_args(b, 0 * x, a)[none]
  out
}
# 不認識的分配：x 與每個引數都不能變。每一列乘上不同的常數再相加
cut_fold_args <- function(b, x, a) {
  out <- 0
  a <- c(list(x), a)
  for (j in seq_along(a)) {
    v <- if (is.list(a[[j]])) vapply(a[[j]], \(m) sum(cos(seq_along(m)) * as.vector(m)), 0) else a[[j]]
    v <- as.matrix(v)
    v[is.na(v)] <- 0
    for (k in seq_len(ncol(v))) out <- out + (1.5 + cos(1.7 * b$rows + 2.3 * j + 0.9 * k)) * v[, k]
  }
  out
}
# 每一列的引數縮成一個數（各引數乘上不同的常數再相加，每一列的常數相同）。引數用 cut_linear() 換過
cut_fold_design <- function(b, x, a) {
  weight <- sqrt(c(2, 3, 5, 7, 11, 13, 17, 19, 23, 29))
  out <- 0
  for (j in seq_along(a)) {
    v <- a[[j]]
    out <- out + weight[j] * if (is.list(v)) vapply(v, \(m) sum(cos(seq_along(m)) * m), 0) else if (is.matrix(v)) as.vector(v %*% cos(seq_len(ncol(v)))) else v
  }
  out
}

# 外層參數的自由向量 p、先驗有未知數的切斷的參數與潛在變數的值 -> 全部變數的值
cut_values_at <- function(pr, p, lat = list()) {
  v <- transform_values(pr$ir, stats::setNames(p, pr$names), with_jacobian = FALSE)$values
  for (nm in names(lat)) v[[nm]][] <- lat[[nm]]
  v
}

# 一個模組在隨機的點上的線性系統。未知數：每個潛在變數（每一欄）的 k、c，與外層參數的變動 X。
# 每一列的對數密度 l_r 都不變（潛在變數自己那一列差變數變換的 Jacobian）：
#   sum(dl_r/dtheta * (c + k * theta)) + k * (r 是 theta 的一列) + sum(dl_r/dpar * X) = 0。
# 只看總和不夠：常態模式的總和只透過幾個充分統計量讀 theta，會多出假的解。所以各列乘上隨機的權數再相加，一個方程式
# 用一組權數；全部成立的解是零空間。hold：不擾動的外層參數（留在起始值）。
# 導數是沿著一個未知數的差分，一次得到全部的列。沒有一列同時讀到的參數（各題的難度）一起移動，題目再多也只要幾次
cut_null <- function(pr, hold = character(), seed = 1) {
  sim_with_seed(seed, cut_null_run(pr, hold))
}
cut_null_run <- function(pr, hold) {
  ir <- pr$ir
  rows <- pr$rows
  # 每一列自己一組；加總類別的列合成一組
  gid <- seq_len(ir_n_rows(ir))
  mz <- ir$layer$mz_list[[1]]
  if (!is.null(mz)) {
    z <- unit_labels(ir, character(), mz$z)$unit_gid
    gid[!is.na(z)] <- (length(gid) + z)[!is.na(z)]
  }
  in_class <- rows[gid[rows] > length(gid)]
  gid <- match(gid, unique(gid[rows]))
  n_g <- max(gid, na.rm = TRUE)
  # 各組的對數密度
  classes <- if (!is.null(mz)) {
    el <- which(ir$def[[mz$z]] %in% mz$z_gid & !(ir$observed[[mz$z]] %||% FALSE))
    lapply(seq_len(mz$n_class), \(k) list(el = el, at = if (mz$multi) mz$state_tab[k, mz$attr_of[match(ir$def[[mz$z]][el], mz$z_gid)]] else k))
  }
  dens <- function(values) {
    if (is.null(classes)) {
      out <- numeric(n_g)
      out[gid[rows]] <- cut_eval(pr, values)[rows]
      return(out)
    }
    one <- vapply(classes, \(s) {
      values[[mz$z]][s$el] <- s$at
      l <- cut_eval(pr, values)[rows]
      as.vector(rowsum(l, factor(gid[rows], levels = seq_len(n_g))))
    }, numeric(n_g))
    out <- one[, 1]
    i <- unique(gid[in_class])
    m <- apply(one[i, , drop = FALSE], 1, max)
    out[i] <- m + log(rowSums(exp(one[i, , drop = FALSE] - m)))
    out
  }
  # 潛在變數的各欄
  cols <- do.call(rbind, lapply(pr$latent, \(v) {
    idx <- ir$layer$idx[[v]]
    data.frame(var = v, col = (idx - 1L) %/% ir$vars[[v]]$dims[1] + 1L, elem = idx, own = gid[ir$def[[v]][idx]])
  }))
  parts <- split(cols, interaction(cols$var, cols$col, drop = TRUE, lex.order = TRUE))
  own <- lapply(parts, \(x) tabulate(x$own[!is.na(x$own)], n_g))
  key <- do.call(rbind, lapply(parts, \(x) x[1, c("var", "col")]))
  par <- cut_par_moves(pr, gid)
  units <- cut_par_units(pr)
  start <- cut_random_point(pr, dens, hold, parts, units)
  if (is.null(start)) {
    stop("jaba_cut: the likelihood of a module is not finite near the starting values, so jaba cannot see what sets ",
      "the origin and the unit of the latent variable; give `inits` close to the scale of the data", call. = FALSE)
  }
  k <- length(parts)
  n_col <- 2 * k + nrow(par$table)
  n_eq <- n_col + 12L
  # 列少的時候多換幾組潛在變數的值
  n_draw <- min(max(3, ceiling(3 * n_eq / n_g)), 400)
  per <- ceiling(n_eq / n_draw)
  a <- NULL
  for (try in seq_len(4 * n_draw)) {
    lat <- start$draw()
    base <- dens(cut_values_at(pr, start$p, lat))
    ok <- is.finite(base)
    # 沿著一個方向的導數。move(t) 是移動 t 之後的值
    along <- function(move) {
      best <- NULL
      for (h in c(1e-2, 1e-3, 1e-4, 1e-5)) {
        l <- vapply(h * c(1, 2, 3, -1, -2, -3), \(t) dens(move(t)), base)
        d <- matrix(l, n_g)[, 1:3, drop = FALSE] - matrix(l, n_g)[, 4:6, drop = FALSE]
        d7 <- as.vector(d %*% c(3 / 4, -3 / 20, 1 / 60)) / h
        d5 <- as.vector(d[, 1:2, drop = FALSE] %*% c(2 / 3, -1 / 12)) / h
        good <- is.finite(d7) & abs(d7 - d5) < 1e-9 * (1 + abs(base) + abs(d7))
        if (is.null(best) || sum(good & ok) > sum(best$good & ok)) best <- list(d = d7, good = good)
        if (sum(best$good & ok) > 0.98 * sum(ok)) break
      }
      ok <<- ok & best$good
      ifelse(best$good, best$d, 0)
    }
    d_lat <- lapply(parts, \(x) {
      v <- x$var[1]
      now <- lat[[v]][x$elem]
      size <- max(stats::sd(now), 1e-3 * max(abs(now)), 1e-8, na.rm = TRUE)
      move <- \(by) \(t) {
        lat[[v]][x$elem] <- now + t * by
        cut_values_at(pr, start$p, lat)
      }
      list(k = along(move(now)), c = along(move(size)) / size)
    })
    d_par <- lapply(par$moves, \(m) {
      if (is.null(m$var)) {
        now <- start$p[m$at]
        by <- pmax(abs(now), units[m$at])
        d <- along(\(t) {
          p <- start$p
          p[m$at] <- now + t * by
          cut_values_at(pr, p, lat)
        })
      } else {
        now <- lat[[m$var]][m$at]
        by <- pmax(abs(now), 1)
        d <- along(\(t) {
          lat[[m$var]][m$at] <- now + t * by
          cut_values_at(pr, start$p, lat)
        })
      }
      list(d = d, by = by)
    })
    if (sum(ok) < 0.5 * n_g) next
    # exp(eta) 的分配（Poisson、Weibull、gamma）各列的導數可以差 1e12 倍，小的列就看不見了。每一列自己都成立，
    # 所以權數除以那一列對數密度的大小
    small <- ifelse(ok, 1 / (1 + abs(base)), 0)
    w <- matrix(stats::rnorm(n_g * per), n_g) * small
    eq <- matrix(0, per, n_col)
    for (j in seq_len(k)) {
      eq[, j] <- crossprod(w, d_lat[[j]]$k + own[[j]])
      eq[, k + j] <- crossprod(w, d_lat[[j]]$c)
    }
    for (m in seq_along(par$moves)) {
      to <- par$moves[[m]]
      hit <- which(!is.na(to$group))
      if (length(hit) == 0) next
      s <- rowsum(w[hit, , drop = FALSE] * d_par[[m]]$d[hit], to$group[hit])
      i <- as.integer(rownames(s))
      eq[, 2 * k + to$col[i]] <- t(s / d_par[[m]]$by[i])
    }
    a <- rbind(a, eq)
    if (nrow(a) >= n_eq) break
  }
  if (is.null(a) || nrow(a) < n_eq) stop("jaba_cut: the likelihood of a module is not finite at most values of the latent variable", call. = FALSE)
  size <- sqrt(colMeans(a^2))
  size[size == 0] <- 1
  s <- svd(sweep(a, 2, size, "/"), nu = 0)
  z <- s$v[, s$d < 1e-7 * max(s$d), drop = FALSE] / size
  # 正交的基底。k、c 與 hold（位置與 SD 倍數）用 theta 自己的單位，其餘的參數用和它們相當的單位；不然單位差很多的
  # 方向混在一起時，小的方向會被當成誤差
  theta_unit <- c(seq_len(2 * k), 2 * k + which(par$table$name %in% hold))
  unit <- size / stats::median(size[seq_len(2 * k)])
  unit[theta_unit] <- 1
  if (ncol(z) > 0) {
    z <- z * unit
    z <- qr.Q(qr(sweep(z, 2, sqrt(colSums(z^2)), "/"))) / unit
  }
  list(k = z[seq_len(k), , drop = FALSE], c = z[k + seq_len(k), , drop = FALSE], par = z[-seq_len(2 * k), , drop = FALSE],
    key = key, par_names = par$table$name, d = s$d / max(s$d), point = start$values,
    p = start$p, units = units)
}

# 外層參數怎麼移動。table：每個參數一列（name）。moves：一次移動的一批參數，沒有兩個影響同一組列：
#   var（先驗有未知數的切斷的參數；NULL 是自由向量裡的）、at（位置）、col（table 的第幾列）、group（每一組列屬於這一批的第幾個）
cut_par_moves <- function(pr, gid) {
  ir <- pr$ir
  n_g <- max(gid, na.rm = TRUE)
  table <- NULL
  moves <- list()
  for (v in names(pr$reads)) {
    soft <- v %in% pr$soft
    tr <- ir$layer$transform[[v]]
    at <- if (soft) ir$layer$idx[[v]] else which(pr$names == v)
    if (length(at) == 0) next
    # 一塊：一起決定的元素（有序的切點、機率、共變數矩陣），其餘每個元素自己一塊。size：各塊有幾個參數
    blocks <- if (soft) as.list(at) else tr$info$blocks %||% as.list(tr$info$idx)
    if (is.list(blocks[[1]])) {
      size <- vapply(blocks, \(b) length(b$lt), 1L)
      blocks <- lapply(blocks, `[[`, "pos")
    } else {
      size <- lengths(blocks) - (!soft && tr$kind == "simplex")
    }
    before <- cumsum(c(0, size))
    reads <- pr$reads[[v]]
    block_of <- integer(length(ir$values[[v]]))
    block_of[unlist(blocks)] <- rep(seq_along(blocks), lengths(blocks))
    pairs <- unique(data.frame(g = gid[reads$row], b = block_of[reads$elem]))
    groups <- split(pairs$g[pairs$b > 0], factor(pairs$b[pairs$b > 0], levels = seq_along(blocks)))
    # 不共用列的塊同一批
    batch <- integer(length(blocks))
    taken <- list()
    for (b in seq_along(blocks)) {
      i <- 1L
      while (i <= length(taken) && any(taken[[i]][groups[[b]]] > 0L)) i <- i + 1L
      if (i > length(taken)) taken[[i]] <- integer(n_g)
      taken[[i]][groups[[b]]] <- b
      batch[b] <- i
    }
    n0 <- NROW(table)
    for (i in seq_along(taken)) {
      mine <- which(batch == i)
      for (j in seq_len(max(size[mine]))) {
        b <- mine[size[mine] >= j]
        col <- before[b] + j
        group <- match(taken[[i]], b)
        moves[[length(moves) + 1L]] <- list(var = if (soft) v, at = at[col], col = n0 + col, group = group)
      }
    }
    table <- rbind(table, data.frame(name = rep(v, length(at))))
  }
  list(table = table %||% data.frame(name = character()), moves = moves)
}

# cut_null() 的 par 換成自然尺度的元素，每列一個，labels 是元素的名稱：有序的切點在自由向量裡是相差的 log，k[3, 2] 一個
# 切點移動時兩個相差都變，照自由向量看會說成兩個切點
cut_natural <- function(pr, null) {
  one <- lapply(unique(null$par_names), \(v) {
    x <- null$par[null$par_names == v, , drop = FALSE]
    if (v %in% pr$soft) return(list(x = x, elem = pr$ir$layer$idx[[v]], var = v))
    # 方向是在 cut_null() 的隨機點算的
    p <- null$p[pr$names == v]
    value <- \(p_v) as.vector(cut_values_at(pr, replace(null$p, pr$names == v, p_v))[[v]])
    out <- vapply(seq_len(ncol(x)), \(j) {
      size <- max(abs(x[, j]) / pmax(1, abs(p)))
      if (size == 0) return(0 * value(p))
      h <- 1e-4 / size
      (value(p + h * x[, j]) - value(p - h * x[, j])) / (2 * h)
    }, value(p))
    n <- length(value(p))
    list(x = matrix(out, n), elem = seq_len(n), var = v)
  })
  null$par <- do.call(rbind, lapply(one, `[[`, "x")) %||% null$par
  null$par_names <- unlist(lapply(one, \(o) rep(o$var, nrow(o$x)))) %||% character()
  null$labels <- unlist(lapply(one, \(o) ir_elem_names(pr$ir, o$var, o$elem)))
  null
}

# 每個外層參數動多少才算「動一點」：它的係數是收入（4 萬）時，動 0.01 就讓線性預測式動 400、exp() 溢位。
# 在起始值上看各列的分配引數動多快（各列裡的方均根，沒動的列不算），大於 1 的除以它。
# 步長要很小：係數動 0.001 時收入已經讓線性預測式動 45，機率停在 0 或 1、exp() 溢位，看到的速度就不對。
# 引數是機率時，動多快和起始的機率有關；潛在變數也動得了那一列時，除以潛在變數動 1 的變動，就是線性預測式的單位。
# 先一個變數的元素一起動；動得都不大時就不用一個一個看。每個宣告最多抽 max_row 列
cut_par_units <- function(pr, max_row = 2000) {
  out <- rep(1, length(pr$p))
  rows <- unlist(lapply(split(pr$rows, pr$ir$row_decl[pr$rows]), \(r) if (length(r) > max_row) r[sample.int(length(r), max_row)] else r))
  rows <- sort(rows)
  sub <- pr
  sub$eval <- cut_eval_plan(pr$ir, rows)
  args <- function(move, shift = 0) {
    tryCatch({
      values <- cut_values_at(sub, pr$p + move)
      # cut_values_at() 只換外層參數；潛在變數要自己放，不然讀到它的列都是 NA
      for (v in c(pr$soft, pr$latent)) values[[v]][pr$ir$layer$idx[[v]]] <- 0.3 + if (v %in% pr$latent) shift else 0
      suppressWarnings(cut_eval(sub, values, cut_fold_design)[rows])
    }, error = \(e) NULL)
  }
  base <- args(0)
  if (is.null(base)) return(out)
  h <- 1e-9
  speed <- \(x) abs(x - base) / (h * pmax(1, abs(base)))
  by_lat <- args(0, h)
  by_lat <- if (is.null(by_lat)) 0 * base else speed(by_lat)
  link <- ifelse(is.finite(by_lat) & by_lat > 1e-3, pmin(by_lat, 1), 1)
  change <- function(move) {
    x <- args(h * move)
    if (is.null(x)) return(0)
    x <- speed(x) / link
    x[is.finite(x)]
  }
  for (v in unique(pr$names)) {
    at <- which(pr$names == v)
    if (max(change(replace(0 * out, at, sample(c(-1, 1), length(at), TRUE))), 0) < 3) next
    for (j in at) {
      x <- change(replace(0 * out, j, 1))
      x <- x[x > 0]
      if (length(x) > 0) out[j] <- 1 / max(1, sqrt(mean(x^2)))
    }
  }
  out
}

# 外層參數的隨機點與潛在變數的抽樣函數。外層參數從起始值擾動（起始值常有 0 或相等的值，看起來會像多一種不變）
# units：cut_par_units() 給的單位，沒有界限的參數用它
cut_random_point <- function(pr, dens, hold, parts, units) {
  ir <- pr$ir
  x0 <- pr$p
  lo <- pr$lower
  hi <- pr$upper
  move <- !pr$names %in% hold
  # 潛在變數先照先驗抽；都算不出有限值時（先驗的 SD 是 1、負荷量是 100），改在 0 附近越抽越小。不變的方向在哪一點都一樣
  tries <- expand.grid(rep = 1:3, size = c(1, 0.4, 0.1, 0.02), near = c(NA, 1, 0.1, 0.01, 0.001))
  for (i_try in seq_len(nrow(tries))) {
    size <- tries$size[i_try]
    near <- tries$near[i_try]
    z <- 0.5 * size * stats::rnorm(length(x0))
    x <- x0 + z * units
    # 靠近界限的從界限量起（log 尺度的參數，界限在很遠的地方，照一般的走）
    low <- is.finite(lo) & !is.finite(hi) & x0 - lo < 2
    x[low] <- lo[low] + ifelse(x0[low] > lo[low], x0[low] - lo[low], 1) * exp(z[low])
    up <- is.finite(hi) & !is.finite(lo) & hi - x0 < 2
    x[up] <- hi[up] - ifelse(x0[up] < hi[up], hi[up] - x0[up], 1) * exp(z[up])
    both <- is.finite(lo) & is.finite(hi)
    p <- pmin(pmax((x0[both] - lo[both]) / (hi[both] - lo[both]), 0.2), 0.8)
    x[both] <- lo[both] + (hi[both] - lo[both]) * stats::plogis(stats::qlogis(p) + z[both])
    x[!move] <- x0[!move]
    values <- tryCatch(cut_values_at(pr, x), error = \(e) NULL)
    if (is.null(values)) next
    # 潛在變數的位置與大小照先驗抽一次；抽不出來時用標準常態
    values <- cut_draw_latent(pr, values, c(pr$soft, pr$latent, pr$layers$marginalize))
    soft <- lapply(stats::setNames(nm = pr$soft), \(v) {
      out <- values[[v]]
      i <- ir$layer$idx[[v]]
      # 一個群體的平均與 SD 不能讓它們看起來有關係
      out[i] <- out[i] * exp(0.2 * stats::rnorm(length(i)))
      out
    })
    values[pr$soft] <- soft
    base <- lapply(parts, \(q) {
      b <- as.numeric(values[[q$var[1]]])[q$elem]
      if (!is.na(near) || !all(is.finite(b))) b <- (if (is.na(near)) 1 else near) * stats::rnorm(length(b))
      list(var = q$var[1], elem = q$elem, x = b, sd = if (length(b) > 1 && stats::sd(b) > 0) stats::sd(b) else if (is.na(near)) 1 else near, pos = all(b > 0) && length(b) > 5)
    })
    draw <- function() {
      lat <- c(soft, values[pr$latent])
      for (b in base) {
        z <- stats::rnorm(length(b$elem))
        lat[[b$var]][b$elem] <- if (b$pos) sample(b$x) * exp(0.3 * stats::rnorm(1) + 0.3 * z) else
          b$sd * stats::rnorm(1) + exp(0.4 * stats::rnorm(1)) * (mean(b$x) + b$sd * z)
      }
      lat
    }
    ok <- tryCatch(mean(is.finite(dens(cut_values_at(pr, x, draw())))) > 0.98 && mean(is.finite(dens(cut_values_at(pr, x, draw())))) > 0.98,
      error = \(e) FALSE)
    if (isTRUE(ok)) return(list(p = x, draw = draw, values = values))
  }
  NULL
}

# 每個分配的平均數與變異數（潛在變數的位置用）
cut_moments <- list(
  dnorm = \(a) list(m = a$mean, v = a$sd^2),
  dlnorm = \(a) list(m = exp(a$meanlog + a$sdlog^2 / 2), v = expm1(a$sdlog^2) * exp(2 * a$meanlog + a$sdlog^2)),
  dt = \(a) list(m = a$mu, v = a$sigma^2 * ifelse(a$df > 2, a$df / (a$df - 2), 3)),
  dlogis = \(a) list(m = a$location, v = a$scale^2 * pi^2 / 3),
  dexp = \(a) list(m = 1 / a$rate, v = 1 / a$rate^2),
  dgamma = \(a) list(m = a$shape * a$scale, v = a$shape * a$scale^2),
  dweib = \(a) {
    m <- a$scale * gamma(1 + 1 / a$shape)
    list(m = m, v = a$scale^2 * gamma(1 + 2 / a$shape) - m^2)
  },
  dbeta = \(a) {
    s <- a$shape1 + a$shape2
    list(m = a$shape1 / s, v = a$shape1 * a$shape2 / (s^2 * (s + 1)))
  },
  dunif = \(a) list(m = (a$min + a$max) / 2, v = (a$max - a$min)^2 / 12),
  dbern = \(a) list(m = a$prob, v = a$prob * (1 - a$prob))
)
# 截斷在 [lo, hi] 的常態
cut_moments_trunc <- function(a) {
  lo <- a$lower_ %||% -Inf
  hi <- a$upper_ %||% Inf
  al <- (lo - a$mean) / a$sd
  be <- (hi - a$mean) / a$sd
  z <- stats::pnorm(be) - stats::pnorm(al)
  t1 <- (stats::dnorm(al) - stats::dnorm(be)) / z
  t2 <- (ifelse(is.finite(al), al * stats::dnorm(al), 0) - ifelse(is.finite(be), be * stats::dnorm(be), 0)) / z
  list(m = a$mean + a$sd * t1, v = a$sd^2 * (1 + t2 - t1^2))
}

# 走過變數 vars 的列（與它們要用的決定性列），上游的先放好。draw = TRUE：從分配抽；FALSE：放在平均數。
# 回傳 values、m 與 v（每個元素的平均數與變異數；算不出來是 NA）。fix() 固定的元素沒有列，不動
cut_walk_latent <- function(pr, values, vars, draw) {
  ir <- pr$ir
  rows <- ir_var_rows(ir, vars)
  rows <- rows[ir$row_stoch[rows] & !ir$row_obs[rows]]
  pl <- cut_eval_plan(ir, rows)
  env <- list2env(c(ir$inputs[setdiff(names(ir$inputs), names(values))], values), parent = pl$fun)
  m <- lapply(values[vars], \(x) rep(NA_real_, length(x)))
  v <- m
  for (b in pl$groups) {
    a <- tryCatch(lapply(stats::setNames(nm = names(b$args)), \(nm) cut_eval_arg(b$args[[nm]], b, nm, env)), error = \(e) NULL)
    x <- env[[b$target]]
    if (is.null(a)) next
    if (!b$stoch) {
      if (is.matrix(b$el)) x[as.vector(b$el)] <- as.vector(as.matrix(a$value)) else for (r in seq_len(b$n)) x[b$el[[r]]] <- as.vector(a$value[[r]])
      assign(b$target, x, envir = env)
      next
    }
    trunc <- isTRUE(b$d$truncated)
    new <- NULL
    mo <- NULL
    if (b$dist == "dmnorm" && is.matrix(b$el)) {
      row <- \(z, r) if (is.list(z)) as.vector(z[[r]]) else z[r, ]
      mo <- list(m = t(vapply(seq_len(b$n), \(r) row(a$mean, r), numeric(ncol(b$el)))),
        v = t(vapply(seq_len(b$n), \(r) diag(as.matrix(a$cov[[r]])), numeric(ncol(b$el)))))
      if (draw) new <- mo$m + t(vapply(seq_len(b$n), \(r) as.vector(crossprod(chol(as.matrix(a$cov[[r]])), stats::rnorm(ncol(b$el)))), numeric(ncol(b$el))))
    } else if (b$dist %in% names(cut_moments) && (!trunc || b$dist == "dnorm")) {
      mo <- if (trunc) cut_moments_trunc(a) else cut_moments[[b$dist]](a)
      if (draw) {
        new <- if (!trunc) do.call(sim_rng[[b$dist]], c(list(b$n), a)) else {
          p1 <- stats::pnorm(a$lower_ %||% -Inf, a$mean, a$sd)
          p2 <- stats::pnorm(a$upper_ %||% Inf, a$mean, a$sd)
          stats::qnorm(p1 + stats::runif(b$n) * (p2 - p1), a$mean, a$sd)
        }
      }
    }
    if (is.null(mo)) {
      # 不認識的分配：值照舊
      if (draw && b$dist %in% names(sim_prob) && is.matrix(b$el)) new <- rep(1, b$n)
    } else {
      m[[b$target]][as.vector(b$el)] <- rep_len(as.vector(mo$m), length(b$el))
      v[[b$target]][as.vector(b$el)] <- rep_len(as.vector(mo$v), length(b$el))
      if (!draw) new <- mo$m
    }
    if (!is.null(new) && is.matrix(b$el)) x[as.vector(b$el)] <- as.vector(new)
    assign(b$target, x, envir = env)
  }
  list(values = lapply(stats::setNames(nm = names(values)), \(nm) env[[nm]]), m = m, v = v)
}
cut_draw_latent <- function(pr, values, vars) {
  if (length(vars) == 0) return(values)
  suppressWarnings(cut_walk_latent(pr, values, vars, TRUE)$values)
}


# ---- 兩步在大樣本下仍然不同的情形 ----
# 第一步給 theta 的每個元素同一個常態分配，而且幾個潛在變數互相獨立。所以下面三種模式的第一步不一致，停下來：
#   1. 元素讀到的測量參數或共變量，和結構部分給它的平均數或 SD 有關（各組有自己的題目參數、各組做不同的題本）：
#      各組的差異會進到切斷的參數裡；
#   2. 一列資料讀到兩個在結構部分相關的潛在變數（跨因素負荷）：第一步把相關當作 0；
#   3. 兩個潛在變數只以固定的組合出現：第一步分不開。
# pr1、null1：測量模組與它的 cut_null()（用裡面的隨機點）；pr2、null2：原模式。latent：分配被換掉的潛在變數；obs1：測量模組的
# 觀測變數（cut(from = ) 切過的名稱不同），obs：使用者的名稱；predictors：每個潛在變數的分配裡讀到的資料的名稱；labels：data 裡
# 用作索引的變數。
# 每個預測變項、每個讀到的共變量各看各的（參數動一點時的變動），不看它們在隨機係數下的和：和裡數字大的會蓋掉其他的。
# 回傳關聯小、只印出來的情形
cut_check_design <- function(pr1, null1, pr2, null2, latent, obs1, predictors, obs = obs1, labels = list(), seed = 2, max_elem = 20000) {
  sim_with_seed(seed, cut_check_design_run(pr1, null1, pr2, null2, latent, obs1, predictors, obs, labels, max_elem))
}
cut_check_design_run <- function(pr1, null1, pr2, null2, latent, obs1, predictors, obs, labels, max_elem) {
  ir1 <- pr1$ir
  ir2 <- pr2$ir
  all1 <- pr1$latent
  all2 <- pr2$latent
  rows1 <- intersect(ir_var_rows(ir1, obs1), pr1$rows)
  reads <- lapply(stats::setNames(all1, all1), \(v) {
    x <- cut_row_reads(ir1, v, rows1)
    x$col <- (x$elem - 1L) %/% ir1$vars[[v]]$dims[1] + 1L
    # 每欄最多看 max_elem 個元素（弱的關聯要夠多的元素才看得出來）
    keep <- unlist(lapply(split(x$elem, x$col), \(e) {
      e <- unique(e)
      if (length(e) > max_elem) e[sample.int(length(e), max_elem)] else e
    }))
    x[x$elem %in% keep, ]
  })
  rows <- unique(unlist(lapply(reads[latent], `[[`, "row")))
  # 結構部分給每個元素的平均數與 SD（上游的潛在變數放在平均數），與每個參數動一點時的變動
  up <- ir_ancestors(ir2, ir_var_rows(ir2, latent))
  up <- intersect(pr2$names, vapply(ir2$decls, \(d) d$target, "")[unique(ir2$row_decl[up])])
  moved <- which(pr2$names %in% up)
  # 每個元素只讀一個、而且很多個的（每校一個截距）：像學校的隨機效果，抽一組來看
  many <- Filter(\(u) {
    x <- cut_row_reads(ir2, u, ir_var_rows(ir2, latent))
    length(unique(x$elem)) >= 20 && !anyDuplicated(x$row)
  }, up)
  moments <- cut_directions(\(move) {
    p <- null2$p
    p[moved] <- p[moved] + move
    tryCatch({
      mo <- suppressWarnings(cut_walk_latent(pr2, cut_values_at(pr2, p, null2$point[all2]), all2, FALSE))
      c(unlist(mo$m[latent], use.names = FALSE), sqrt(unlist(mo$v[latent], use.names = FALSE)))
    }, error = \(e) NULL)
  }, pr2$names[moved], null2$units[moved], many)
  size <- lengths(ir2$values[latent])
  struct <- function(v, elem) {
    if (is.null(moments)) return(NULL)
    i <- sum(size[seq_len(match(v, latent) - 1)]) + elem
    x <- cbind(moments[i, , drop = FALSE], moments[sum(size) + i, , drop = FALSE])
    # fix() 固定的元素沒有分配
    if (length(ir2$held[[v]]) > 0) x[elem %in% ir2$held[[v]], ] <- NA
    x
  }
  at <- function(shift = NULL, by = 1e-4) {
    values <- null1$point
    for (v in all1) values[[v]][] <- 0.3
    if (!is.null(shift)) {
      cols <- (seq_along(values[[shift$var]]) - 1L) %/% ir1$vars[[shift$var]]$dims[1] + 1L
      values[[shift$var]][cols == shift$col] <- 0.3 + by
    }
    values
  }
  row_args <- \(values) cut_eval(pr1, values, cut_fold_design)[rows]
  args <- tryCatch(row_args(at()), error = \(e) NULL)
  if (is.null(args) || !all(is.finite(args))) return(NULL)
  notes <- NULL
  # 測量參數 u 動一點時各列的變動：row、elem（u 的第幾個元素；0 是隨機的方向）、change
  slow <- any(vapply(pr1$eval$groups, \(b) length(ls(b$slow)) > 0, NA))
  args_moved <- function(u, move) {
    x <- cut_slope(\(h) {
      values <- at()
      values[[u]][] <- values[[u]] + h * move
      row_args(values)
    }, args)
    if (all(is.finite(x))) x
  }
  changes <- lapply(names(pr1$reads), \(u) {
    x <- cut_row_reads(ir1, u, rows)
    if (nrow(x) == 0) return(NULL)
    n_u <- length(ir1$values[[u]])
    unit <- 1 / max(1 / null1$units[pr1$names == u], 1)
    if (!anyDuplicated(x$row)) {
      d <- args_moved(u, unit)
      return(if (!is.null(d)) list(data.frame(row = x$row, elem = x$elem, change = d[match(x$row, rows)])))
    }
    elem <- sort(unique(x$elem))
    k <- if (slow) 3 else 30
    w <- if (length(elem) <= k) diag(length(elem)) else matrix(stats::rnorm(k * length(elem)), k)
    lapply(seq_len(nrow(w)), \(i) {
      d <- args_moved(u, unit * replace(numeric(n_u), elem, w[i, ]))
      if (!is.null(d)) data.frame(row = rows, elem = 0L, change = d)
    })
  })
  changes <- Filter(Negate(is.null), unlist(changes, recursive = FALSE))
  # 每個元素讀到的：一個參數一欄（元素很多時用 31 個隨機的組合）。除以同一列對潛在變數（eff）的變動，就和連結函數無關：
  # poisson() 的引數是 exp(eta)，共變量 z 的係數動一點時變動 z * exp(eta)，除完是 z
  read_changes <- function(x, elem, eff) {
    do.call(cbind, lapply(changes, \(ch) {
      by <- eff[match(ch$row, rows)]
      ch$change <- ifelse(abs(by) > 1e-10, ch$change / by, 0)
      i <- match(ch$row, x$row)
      one <- if (anyDuplicated(x$row)) merge(ch, x[c("row", "elem")], by = "row", suffixes = c("", ".x")) else
        data.frame(elem = ch$elem, change = ch$change, elem.x = x$elem[i])[!is.na(i), ]
      if (nrow(one) == 0) return(NULL)
      e <- match(one$elem.x, elem)
      u <- match(one$elem, unique(one$elem))
      out <- matrix(0, length(elem), min(max(u), 31))
      if (max(u) <= 30) {
        cell <- rowsum(one$change, (u - 1) * length(elem) + e)
        out[as.integer(rownames(cell))] <- cell
      } else {
        w <- matrix(stats::rnorm(31 * max(u)), max(u))
        cell <- rowsum(one$change * w[u, ], e)
        out[as.integer(rownames(cell)), ] <- cell
      }
      out
    }))
  }
  # 索引在各元素上的值：長度是人數，或是某個觀測變數的列數（每個人的各列都一樣時）
  label_of <- function(v, x, elem) {
    n_v <- ir1$vars[[v]]$dims[1]
    k <- ir1$row_decl[x$row]
    r <- x$row - ir1$gid0[k]
    lapply(labels, \(g) {
      if (length(g) == n_v) return(g[(elem - 1) %% n_v + 1])
      if (length(unique(k)) > 1 || length(g) != sum(ir1$row_decl == k[1])) return(NULL)
      one <- unique(data.frame(elem = x$elem, g = g[r]))
      if (nrow(one) == length(elem)) one$g[match(elem, one$elem)]
    })
  }
  # 1. 讀到的參數與共變量
  for (v in latent) for (j in unique(reads[[v]]$col)) {
    x <- reads[[v]][reads[[v]]$col == j, ]
    elem <- sort(unique(x$elem))
    y <- struct(v, elem)
    if (is.null(y)) next
    has <- is.finite(rowSums(y))
    if (!any(has)) next
    elem <- elem[has]
    y <- y[has, , drop = FALSE]
    x <- x[x$elem %in% elem, ]
    # 每個元素讀到幾列、引數的和，與每個測量參數動一點時的變動（一個參數一欄，同樣的題本有同樣的值）
    eff <- cut_slope(\(h) row_args(at(list(var = v, col = j), h)), args)
    sums <- cbind(tabulate(match(x$elem, elem)), as.vector(rowsum(args[match(x$row, rows)], x$elem)), read_changes(x, elem, eff))
    sums <- sums[, colSums(!is.finite(sums)) == 0, drop = FALSE]
    rel <- cut_related(y, sums, cut_n_units(sums, label_of(v, x, elem)))
    if (rel$strong) cut_stop_groups(v, predictors[[v]], obs)
    if (rel$r2 > 0) notes <- c(notes, cut_text_weak(v, predictors[[v]], obs, rel$r2))
  }
  # 2、3. 同一列讀到的兩個潛在變數
  cells <- unique(do.call(rbind, lapply(all1, \(v) if (nrow(reads[[v]]) > 0) data.frame(var = v, col = unique(reads[[v]]$col)))))
  if (NROW(cells) < 2) return(unique(notes))
  effect <- vapply(seq_len(nrow(cells)), \(i) row_args(at(cells[i, ])) - args, numeric(length(rows)))
  effect[abs(effect) < 1e-10] <- 0
  lat_rows <- ir_var_rows(ir2, all2)
  above <- \(v, e) {
    r <- ir2$def[[v]][e]
    seen <- r
    repeat {
      up <- intersect(ir_stoch_parents(ir2, seen), lat_rows)
      if (all(up %in% seen)) return(seen)
      seen <- union(seen, up)
    }
  }
  for (i in seq_len(nrow(cells) - 1)) for (h in (i + 1):nrow(cells)) {
    v <- cells$var[i]
    w <- cells$var[h]
    if (!any(c(v, w) %in% latent)) next
    both <- which(effect[, i] != 0 & effect[, h] != 0)
    if (length(both) == 0) next
    pick <- \(k) reads[[cells$var[k]]][reads[[cells$var[k]]]$col == cells$col[k], c("row", "elem")]
    in_both <- \(x) x[x$row %in% rows[both], ]
    pairs <- unique(merge(in_both(pick(i)), in_both(pick(h)), by = "row")[c("row", "elem.x", "elem.y")])
    if (nrow(pairs) == 0) next
    label <- \(k) if (max(cells$col[cells$var == cells$var[k]]) > 1) sprintf("%s[, %d]", cells$var[k], cells$col[k]) else cells$var[k]
    pair_key <- unique(pairs[c("elem.x", "elem.y")])
    one_to_one <- !anyDuplicated(pair_key$elem.x) && !anyDuplicated(pair_key$elem.y)
    if (all(c(v, w) %in% latent) && one_to_one && all((effect[, i] != 0) == (effect[, h] != 0))) {
      ratio <- effect[both, i] / effect[both, h]
      if (diff(range(ratio)) < 1e-3 * max(abs(ratio))) cut_stop_sum(label(i), label(h))
    }
    some <- pair_key[sample.int(nrow(pair_key), min(30, nrow(pair_key))), ]
    linked <- any(mapply(\(a, b) length(intersect(above(v, a), above(w, b))) > 0, some$elem.x, some$elem.y))
    if (!linked && all(c(v, w) %in% latent)) {
      a <- struct(v, pair_key$elem.x)
      b <- struct(w, pair_key$elem.y)
      rel <- if (is.null(a) || is.null(b) || !all(is.finite(cbind(a, b)))) list(r2 = 0, strong = FALSE) else cut_related(a, b)
      linked <- rel$strong
      if (rel$r2 > 0 && !linked) notes <- c(notes, cut_text_cross(label(i), label(h), rel$r2))
    }
    if (linked) cut_stop_cross(label(i), label(h))
  }
  unique(notes)
}

# ---- 測量式改讀換算過的潛在變數：theta[...] 換成 loc + p + scale * (theta[...] - p) ----
cut_map_measure <- function(mo, mapped, parts_of) {
  # 觀測式與通往它的決定性敘述；後者也給別的敘述用時，兩邊要的尺度不同
  chain <- names(which(!mo$is_stoch[mo$measure]))
  hit <- mapped
  repeat {
    new <- chain[vapply(chain, \(x) uses_any(mo$stmts[[x]][[3]], hit), NA)]
    if (all(new %in% hit)) break
    hit <- union(hit, new)
  }
  shared <- vapply(setdiff(names(mo$stmts), c(mo$obs, chain)), \(x) uses_any(mo$stmts[[x]][[3]], intersect(hit, chain)), NA)
  if (any(shared)) cut_stop_map(mapped[1])
  change <- function(e, bare = TRUE) {
    if (is.name(e) && as.character(e) %in% mapped) {
      v <- as.character(e)
      if (mo$prior[[v]]$n_col > 1) cut_stop_array(v)
      return(value(e, parts_of(v)))
    }
    if (!is.call(e)) return(e)
    if (identical(e[[1]], as.name("[")) && is.name(e[[2]]) && as.character(e[[2]]) %in% mapped) {
      v <- as.character(e[[2]])
      many <- mo$prior[[v]]$n_col > 1
      if (many && (length(e) < 4 || identical(e[[4]], quote(expr = )))) cut_stop_array(v)
      return(value(e, parts_of(v, if (many) e[[4]])))
    }
    for (i in seq_along(e)[-1]) if (!identical(e[[i]], quote(expr = )) && !is.null(e[[i]])) e[[i]] <- change(e[[i]])
    e
  }
  value <- function(x, parts) {
    if (!is.null(parts$scale)) {
      if (parts$p != 0) x <- call("(", call("-", x, parts$p))
      x <- call("*", parts$scale, x)
      if (parts$p != 0) x <- call("+", parts$p, x)
    }
    if (!is.null(parts$loc)) x <- call("+", parts$loc, x)
    if (identical(x[[1]], as.name("["))) x else call("(", x)
  }
  out <- mo$stmts[intersect(names(mo$stmts), c(mo$obs, intersect(hit, chain)))]
  lapply(out, \(s) {
    s[[3]] <- change(s[[3]])
    s
  })
}

# 沒有切斷、先驗有未知數的難度 b ~ normal(mb, sb) 在第一步積掉了，cut_loose() 看不到它和 DIF 分不開：第一步的 DIF
# 只由那一題難度的先驗決定，而能把兩者分開的資料（另一組的作答）不在第一步裡。
# 所以對別的資料也讀到的、元素不多的潛在變數，把每個元素當作參數，只看資料的列（先驗不算），其他潛在變數不動：
# 切斷的參數和不到 max_moved 個元素一起動、資料的機率不變時，就是分不開。整欄一起平移不算（那是原點，第二步會處理）。
# probe_with(v)：把 v 也當成參數的 cut_probe()
cut_loose_elements <- function(pr, mo, probe_with, max_elem = 200, max_moved = 20) {
  chain <- names(which(!mo$is_stoch))
  outside <- setdiff(intersect(names(which(mo$is_stoch)), names(mo$data)), mo$obs)
  reads <- function(v) {
    hit <- v
    repeat {
      new <- setdiff(chain[vapply(chain, \(x) uses_any(mo$stmts[[x]][[3]], hit), NA)], hit)
      if (length(new) == 0) break
      hit <- c(hit, new)
    }
    any(vapply(outside, \(x) uses_any(mo$stmts[[x]][[3]], hit), NA))
  }
  cand <- Filter(\(v) length(pr$ir$layer$idx[[v]]) <= max_elem && reads(v), pr$latent)
  if (length(cand) == 0) return(NULL)
  pr <- probe_with(cand)
  null <- cut_null(pr)
  z <- null$par %*% cut_kernel(rbind(null$k, null$c))
  lat <- which(null$par_names %in% cand)
  part <- setdiff(seq_along(null$par_names), lat)
  if (ncol(z) == 0) return(NULL)
  # 整欄平移的方向
  of <- null$par_names[lat]
  group <- paste(of, unlist(lapply(unique(of), \(v) (pr$ir$layer$idx[[v]] - 1L) %/% pr$ir$vars[[v]]$dims[1])))
  centre <- \(x) x - rowsum(x, group)[group, , drop = FALSE] / as.vector(table(group)[group])
  z <- sweep(z, 2, sqrt(colSums(z^2)), "/")
  shift <- z %*% cut_kernel(centre(z[lat, , drop = FALSE]))
  z <- z %*% cut_kernel(crossprod(shift, z))
  if (ncol(z) == 0) return(NULL)
  # 參數動 1 時，潛在變數的元素至少要動多少（平方和；動一個元素是 1）
  e <- eigen(crossprod(z[lat, , drop = FALSE]), symmetric = TRUE)
  keep <- e$values > 1e-10 * max(e$values)
  half <- sweep(z %*% e$vectors[, keep, drop = FALSE], 2, sqrt(e$values[keep]), "/")
  gain <- rowSums(half[part, , drop = FALSE]^2)
  free <- part[null$par_names[part] %in% pr$psi_par & gain > 1 / max_moved]
  if (length(free) == 0) return(NULL)
  with <- unique(of[rowSums(abs(half[lat, , drop = FALSE] %*% t(half[free, , drop = FALSE]))) > 1e-6])
  list(cut = unique(null$par_names[free]), with = with, integrated = TRUE)
}

# ---- 和 jaba.rtmb 相同的函數 ----

# 潛在變數不動時，還有哪些切斷的參數可以動（測量模組只留讀到切斷參數的資料，難度與 DIF 只切斷 DIF 時就分不開）。
# 回傳 NULL，或 cut（這些參數）、with（一起動的、沒有切斷的參數）與 elements（切斷的參數裡會動的元素）。
# labels：各外層參數的元素名稱（k[3, 2]），和 null$par_names 對齊
cut_loose <- function(null, psi_par, labels = NULL) {
  w <- null$par %*% cut_kernel(rbind(null$k, null$c))
  if (ncol(w) == 0) return(NULL)
  is_loose <- apply(abs(w), 1, max) > 1e-6 * max(abs(w))
  moves <- unique(null$par_names[is_loose])
  if (!any(moves %in% psi_par)) return(NULL)
  list(cut = intersect(moves, psi_par), with = setdiff(moves, psi_par), elements = labels[is_loose & null$par_names %in% psi_par])
}

# 定不出來的切點 k[3, 2]：讀到它的作答裡有沒有沒人選的類別。elements：cut_loose() 的元素名稱。
# 回傳一個句子，或 NULL（不是有序的類別，或每個類別都有人選）
cut_empty <- function(m, elements, obs) {
  ir <- m$ir
  rows <- unlist(lapply(obs, \(v) ir_var_rows(ir, v)))
  rows <- rows[ir$row_stoch[rows] & ir_row_dist(ir, rows) %in% c("dordlogit", "dordprobit", "dpcm", "dtppcm")]
  if (length(rows) == 0) return(NULL)
  one <- function(label) {
    v <- sub("\\[.*", "", label)
    if (is.null(ir$vars[[v]])) return(NULL)
    e <- match(label, ir_elem_names(ir, v, seq_along(ir$values[[v]])))
    x <- cut_row_reads(ir, v, rows)
    of <- unique(x$row[x$elem %in% e])
    if (length(of) == 0) return(NULL)
    # 一列讀到的切點數加 1 是類別數
    n_cat <- max(tabulate(match(x$row[x$row %in% of], of))) + 1L
    y <- unlist(lapply(obs, \(o) as.numeric(ir$values[[o]])[which(ir$def[[o]] %in% of)]))
    none <- setdiff(seq_len(n_cat), y)
    if (length(none) > 0) paste(if (length(none) == 1) "category" else "categories", paste(none, collapse = " and "))
  }
  none <- lapply(stats::setNames(nm = elements), one)
  none <- none[lengths(none) > 0]
  if (length(none) == 0) return(NULL)
  by <- split(names(none), unlist(none))
  paste(vapply(names(by), \(k) sprintf("nobody chose %s of the item that reads %s", k, paste0("`", by[[k]], "`", collapse = ", ")), ""),
    collapse = "; ")
}

cut_text_loose <- function(loose) {
  bt <- \(x) paste0("`", x, "`", collapse = ", ")
  if (isTRUE(loose$integrated)) {
    one <- loose$with[1]
    return(sprintf(paste0("the data of the first step do not determine %s. The first step uses only the data that read the cut ",
      "parameters, and there only the prior of %s tells %s and %s apart. Give `%s` a prior with known numbers and cut it as well, ",
      "such as `%s ~ normal(0, 5, dim = ...) |> cut()`, or fit the model without cut()"), bt(loose$cut), bt(loose$with),
      bt(loose$cut), bt(loose$with), one, one))
  }
  if (!is.null(loose$empty)) {
    return(sprintf(paste0("the data of the first step do not determine %s: %s. Join empty categories with their neighbours, ",
      "or fit this item with fewer categories"), bt(loose$elements), loose$empty))
  }
  sprintf(paste0("the data of the first step do not determine %s. The first step uses only the data that read the cut ",
    "parameters%s"), bt(loose$cut), if (length(loose$with) == 0) "" else
    sprintf(", and there %s and %s cannot be told apart. Write `|> cut()` after the prior%s of %s as well, or fit the model without cut()",
      bt(loose$cut), bt(loose$with), if (length(loose$with) > 1) "s" else "", bt(loose$with)))
}

# 直欄張成的空間 -> 直欄獨立的基底
cut_span <- function(b, tol = 1e-6) {
  if (length(b) == 0) return(matrix(0, nrow(b), 0))
  size <- sqrt(colSums(b^2))
  b <- b[, size > 1e-9, drop = FALSE]
  if (ncol(b) == 0) return(b)
  s <- svd(sweep(b, 2, sqrt(colSums(b^2)), "/"))
  s$u[, s$d > tol * s$d[1], drop = FALSE]
}

# x 在 b 的直欄張成的空間裡嗎
cut_within <- function(x, b, tol = 1e-5) {
  if (ncol(b) == 0) return(sqrt(sum(x^2)) < tol)
  sqrt(sum((x - b %*% crossprod(b, x))^2)) < tol * max(sqrt(sum(x^2)), 1e-12)
}

# b x = 0 的解的基底
cut_kernel <- function(b, tol = 1e-6) {
  if (nrow(b) == 0 || ncol(b) == 0) return(diag(ncol(b)))
  s <- svd(b, nu = 0, nv = ncol(b))
  d <- c(s$d, rep(0, ncol(b) - length(s$d)))
  s$v[, d <= tol * max(d, 1), drop = FALSE]
}

# 基底（每列一個方向）的最簡列梯形：樞紐依欄的順序
cut_echelon <- function(b, tol = 1e-6) {
  piv <- integer()
  r <- 1L
  for (j in seq_len(ncol(b))) {
    if (r > nrow(b)) break
    i <- r - 1L + which.max(abs(b[r:nrow(b), j]))
    if (abs(b[i, j]) < tol) next
    b[c(r, i), ] <- b[c(i, r), ]
    b[r, ] <- b[r, ] / b[r, j]
    for (h in setdiff(seq_len(nrow(b)), r)) b[h, ] <- b[h, ] - b[h, j] * b[r, ]
    piv <- c(piv, j)
    r <- r + 1L
  }
  b <- b[seq_along(piv), , drop = FALSE]
  near <- abs(b - round(b)) < 1e-5
  b[near] <- round(b[near])
  list(b = b, pivot = piv)
}

# 第一步：null 是 theta ~ normal(m, s)、m 與 s 都自由的測量模組的 cut_null()。cells：要換分配的潛在變數的各欄
# （var、col、known：模式寫成一個數字的平均數，否則 NA）。回傳 gen（L 的基底，每列一個方向：前半是 k、後半是 c）、
# mean、sd（固定的值，NA 是自由）與 free（psi 不受影響的方向）
cut_step1 <- function(null, cells, psi_par) {
  at <- match(paste(cells$var, cells$col), paste(null$key$var, null$key$col))
  n <- nrow(cells)
  affine <- rbind(null$k[at, , drop = FALSE], null$c[at, , drop = FALSE])
  b <- cut_span(affine)
  # 平均數是已知的數字 m0：只剩 m0 不動的方向（c = -k * m0）
  fixed <- which(!is.na(cells$known))
  if (length(fixed) > 0 && ncol(b) > 0) {
    move <- b[n + fixed, , drop = FALSE] + cells$known[fixed] * b[fixed, , drop = FALSE]
    b <- b %*% cut_kernel(move)
  }
  e <- cut_echelon(t(b))
  k_piv <- e$pivot[e$pivot <= n]
  c_piv <- e$pivot[e$pivot > n] - n
  mean <- cells$known
  mean[setdiff(c_piv, fixed)] <- 0
  sd <- rep(NA_real_, n)
  sd[k_piv] <- 1
  # psi 不動的方向（每個參數的單位不同，先除以自己最大的變動）
  moves <- null$par[null$par_names %in% psi_par, , drop = FALSE]
  moves <- moves / pmax(apply(abs(moves), 1, max, 0), 1e-6)
  free <- cut_span(affine %*% cut_kernel(moves))
  list(gen = e$b, scale = e$pivot <= n, pivot = ifelse(e$pivot <= n, e$pivot, e$pivot - n), mean = mean, sd = sd, free = free)
}

# 第二步：哪些方向要加參數、加在哪裡。null 是原模式（psi 自由）加上 theta 的 loc（0）與 SD 倍數（1）的 cut_null()；
# loc、scale 是這些參數的名稱（和 cells 對齊，同名的第幾個由欄決定）。
# 回傳 add（s1$gen 的哪幾列）與 map（cells 的哪幾個要在測量式換算）
cut_step2 <- function(null, cells, s1, loc, scale) {
  n <- nrow(cells)
  at <- match(paste(cells$var, cells$col), paste(null$key$var, null$key$col))
  affine <- rbind(null$k[at, , drop = FALSE], null$c[at, , drop = FALSE])
  par_at <- \(names) mapply(\(nm, j) which(null$par_names == nm)[j], names, cells$col)
  extra <- null$par[c(par_at(scale), par_at(loc)), , drop = FALSE]
  both <- cut_span(rbind(affine, extra))
  affine <- both[seq_len(2 * n), , drop = FALSE]
  extra <- both[2 * n + seq_len(2 * n), , drop = FALSE]
  # 加的參數只照 patterns（每欄一種）動時，做得到的方向
  reach <- function(patterns) {
    w <- cut_kernel(cbind(extra, -patterns))
    cut_span(cbind(affine %*% w[seq_len(ncol(affine)), , drop = FALSE], s1$free))
  }
  have <- reach(matrix(0, 2 * n, 0))
  add <- integer()
  for (i in order(s1$scale)) {
    g <- s1$gen[i, ]
    if (cut_within(g, cut_span(cbind(have, t(s1$gen[add, , drop = FALSE]))))) next
    add <- c(add, i)
  }
  if (length(add) == 0) return(list(add = add, map = rep(FALSE, n)))
  # 寫在 theta 的分配上：位置加在平均數，單位只乘 SD
  pattern <- t(s1$gen[add, , drop = FALSE])
  pattern[n + seq_len(n), s1$scale[add]] <- 0
  can <- reach(pattern)
  map <- rep(FALSE, n)
  uses <- \(i) s1$gen[i, seq_len(n)] != 0 | s1$gen[i, n + seq_len(n)] != 0
  for (i in add) if (!cut_within(s1$gen[i, ], can)) map <- map | uses(i)
  repeat {
    more <- map
    for (i in add) if (any(uses(i) & more)) more <- more | uses(i)
    if (identical(more, map)) break
    map <- more
  }
  list(add = add, map = map)
}

# 哪個元素 elem（變數 v 的）經過決定性的列影響哪個觀測列 row
cut_row_reads <- function(ir, v, rows) {
  sel <- ir$reads$var == v
  now <- data.frame(row = ir$reads$row[sel], elem = ir$reads$elem[sel])
  out <- now[0, ]
  while (nrow(now) > 0) {
    now <- unique(now)
    out <- rbind(out, now[now$row %in% rows, ])
    now <- now[!ir$row_stoch[now$row], ]
    kids <- merge(now, data.frame(row = ir$edges$from, to = ir$edges$to), by = "row")
    now <- data.frame(row = kids$to, elem = kids$elem)
  }
  unique(out)
}

# f(h) 在 h = 0 的導數，每列一個。base 是 f(0)。直線的列（連結函數裡面的線性預測式都是）用 1 步的差分，只有捨入的
# 誤差；其餘的列用五點的差分。單邊的差分誤差是 1e-5，和日期（儒略日、1970 年起的秒數）的差異一樣大，分不出來
cut_slope <- function(f, base, h = 1e-3) {
  at <- \(h) tryCatch(suppressWarnings(f(h)), error = \(e) rep(NA_real_, length(base)))
  up <- at(1)
  down <- at(-1)
  out <- (up - down) / 2
  curved <- !((abs((up - base) + (down - base)) <= 1e-11 * (abs(up) + abs(down))) %in% TRUE)
  if (any(curved)) out[curved] <- ((8 * (at(h) - at(-h)) - (at(2 * h) - at(-2 * h))) / (12 * h))[curved]
  out
}

# y 的各欄（每個預測變項一欄）和 x 的各欄（讀到的東西）的關聯，各列一個元素。r2：y 的各欄的線性組合能被 x 解釋的
# 最大的 R^2（第一個典型相關的平方；y 只有一欄時就是迴歸的 R^2），不是巧合才算，沒有時是 0。x 的不同的列很少時當作
# 類別。n：獨立的單位數（x 是學校的變數時是學校數）。strong：R^2 到 0.1 而且 p < 1e-6 時停下來，其餘的印出來。
# 第一步的偏誤和相關成比例，相關 0.15 的共變量在 20000 人時已經讓它的係數差 0.06；但 R^2 大不一定差得多，所以不全部停
cut_related <- function(y, x, n = nrow(as.matrix(y))) {
  tidy <- function(z, least = 1e-8) {
    z <- as.matrix(z)
    z <- z[, apply(z, 2, \(v) diff(range(v)) > max(least * max(abs(v)), 1e-8)), drop = FALSE]
    # 很多欄時（每題一欄）換成 60 個隨機的組合
    if (ncol(z) > 60) z <- sweep(z, 2, apply(z, 2, stats::sd), "/") %*% matrix(stats::rnorm(ncol(z) * 60), ncol(z))
    z
  }
  y <- tidy(y)
  # x 是差分（cut_slope()）得到的：差異不到數值的 1e-7 的欄是差分的誤差，不是讀到的東西
  x <- tidy(x, 1e-7)
  none <- list(r2 = 0, strong = FALSE)
  if (ncol(y) == 0 || ncol(x) == 0 || nrow(y) < 4) return(none)
  basis <- function(z) {
    q <- qr(sweep(scale(z, scale = FALSE), 2, apply(z, 2, stats::sd), "/"), tol = 1e-6)
    qr.Q(q)[, seq_len(q$rank), drop = FALSE]
  }
  y <- basis(y)
  # 捨入到每欄全距的 8 位；捨入到數值的 8 位時，日期會併成幾十類
  kind <- cut_kinds(apply(x, 2, \(v) round((v - min(v)) / diff(range(v)), 8)))
  if (max(kind) <= n / 5) {
    df <- max(kind) - 1
    fit <- (rowsum(y, kind) / tabulate(kind))[kind, , drop = FALSE]
  } else {
    # 連同常數一起分解：扣掉前面的欄以後剩下不到數值的 1e-7 的欄也是誤差。用沒有捨入的值，捨入會多出一欄
    q <- qr(cbind(1, x), tol = 1e-7)
    x <- qr.Q(q)[, seq_len(q$rank)[-1], drop = FALSE]
    df <- ncol(x)
    fit <- x %*% crossprod(x, y)
  }
  r2 <- pmin(eigen(crossprod(fit), symmetric = TRUE, only.values = TRUE)$values, 1)
  # Pillai 的跡的 F 近似；y 一欄時就是迴歸的 F 檢定
  q <- ncol(y)
  s <- min(q, df)
  err <- n - 1 - df
  df2 <- s * (err - q + s)
  if (df2 <= 0) return(none)
  v <- sum(r2) / s
  p <- if (v > 1 - 1e-12) 0 else stats::pf(v / (1 - v) * df2 / (s * max(q, df)), s * max(q, df), df2, lower.tail = FALSE)
  list(r2 = if (p < 1e-4) r2[1] else 0, strong = r2[1] >= 0.1 && p < 1e-6)
}

# 不同的列編號（數字直接比，幾萬列時比貼成文字快得多）
cut_kinds <- function(x) {
  kind <- rep(1L, nrow(x))
  for (j in seq_len(ncol(x))) {
    id <- (kind - 1) * nrow(x) + match(x[, j], unique(x[, j]))
    kind <- match(id, unique(id))
  }
  kind
}

# 模式裡用在索引的名稱（person、school[person]）
cut_index_names <- function(stmts) {
  walk <- function(e) {
    if (!is.call(e)) return(NULL)
    kids <- unlist(lapply(as.list(e)[-1], \(a) if (!identical(a, quote(expr = ))) walk(a)))
    if (!identical(e[[1]], as.name("["))) return(kids)
    c(kids, unlist(lapply(as.list(e)[-(1:2)], \(a) if (!identical(a, quote(expr = ))) all.vars(a))))
  }
  unique(unlist(lapply(stmts, walk)))
}

# x 的獨立的單位數：模式裡有一個索引（學校），x 在每一群裡都一樣時，是群數（人各讀各的共變量時是人數）。
# 不到 20 群的當作固定的組（年級），不是抽出來的單位。label：每個索引在各元素上的值
cut_n_units <- function(x, label) {
  n <- nrow(x)
  kind <- cut_kinds(signif(x, 8))
  for (g in label) {
    if (is.null(g) || anyNA(g)) next
    size <- length(unique(g))
    if (size >= 20 && size < n && !anyDuplicated(unique(cbind(g, kind))[, 1])) n <- size
  }
  n
}

# 參數動一點時，f(move) 的變動：每個參數一欄。元素很多的變數用幾個隨機的方向
cut_directions <- function(f, names, unit, many = character()) {
  h <- 1e-3
  base <- f(numeric(length(names)))
  if (is.null(base)) return(NULL)
  out <- list(base)
  for (v in unique(names)) {
    at <- which(names == v)
    w <- if (v %in% many) matrix(stats::rnorm(length(at)), 1) else if (length(at) > 60) {
      matrix(stats::rnorm(60 * length(at)), 60)
    } else {
      diag(length(at))
    }
    for (i in seq_len(nrow(w))) {
      x <- f(replace(numeric(length(names)), at, h * w[i, ] * unit[at]))
      if (!is.null(x)) out <- c(out, list((x - base) / h))
    }
  }
  do.call(cbind, out)
}

cut_text_weak <- function(v, predictors, obs, r2) {
  by <- if (length(predictors) > 0) sprintf(" (`%s`)", paste(predictors, collapse = "`, `")) else ""
  sprintf(paste0("the items or covariates that the elements of `%s` read in `%s` are weakly related to the predictors of `%s`%s, ",
    "R^2 = %s. The first step leaves these predictors out, so the cut parameters can be off, also in large samples. Compare ",
    "them with a fit without cut()"), v, paste(obs, collapse = "`, `"), v, by, format(signif(r2, 2)))
}

cut_text_cross <- function(v, w, r2) {
  sprintf(paste0("some observations read both `%s` and `%s`, which are weakly related in the structural part, R^2 = %s. The first ",
    "step takes them as independent, so the cut parameters can be off, also in large samples. Compare them with a fit without ",
    "cut()"), v, w, format(signif(r2, 2)))
}

cut_stop_groups <- function(v, predictors, obs) {
  by <- if (length(predictors) > 0) sprintf(" (`%s`)", paste(predictors, collapse = "`, `")) else ""
  stop(sprintf(paste0("jaba_model: cut(): the elements of `%s` read different parameters or covariates in `%s`, and this goes ",
    "together with the predictors of `%s`%s. The first step leaves these predictors out, so the cut parameters would take up ",
    "these differences. If the predictors are groups, write one latent variable for each group, such as `%s1` and `%s2`, with ",
    "the common items in both. Otherwise fit the model without cut()"), v, paste(obs, collapse = "`, `"), v, by, v, v), call. = FALSE)
}

cut_stop_cross <- function(v, w) {
  stop(sprintf(paste0("jaba_model: cut(): some observations read both `%s` and `%s`, which are related in the structural part. ",
    "The first step takes them as independent, so the cut parameters would be wrong. Let each observation read one of the two, ",
    "or fit the model without cut()"), v, w), call. = FALSE)
}

cut_stop_sum <- function(v, w) {
  stop(sprintf(paste0("jaba_model: cut(): the observations read `%s` and `%s` only together, so the first step cannot tell them ",
    "apart. Write one latent variable for the measurement part, or fit the model without cut()"), v, w), call. = FALSE)
}

cut_stop_array <- function(v) {
  stop(sprintf(paste0("jaba_model: cut(): `%s` is an array, and the two steps need a mean and an SD for each of its columns, which ",
    "jaba cannot write here. Write one latent vector for each column, or fit the model without cut()"), v), call. = FALSE)
}

cut_stop_map <- function(v) {
  stop(sprintf(paste0("jaba_model: cut(): the first step sets the origin or the unit of `%s`, and jaba cannot carry this over to ",
    "the structural part of this model. Fit the model without cut()"), v), call. = FALSE)
}
