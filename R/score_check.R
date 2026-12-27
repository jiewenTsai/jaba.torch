# 從擬合好的模式生資料，與共用層近似的分數檢查
#   jaba_simulate()：外層參數固定在估計值，照 IR 的拓撲順序抽潛在變項與反應
#   jaba_score_check()：對每份生成的資料叫 lumos::lumos_layer_score()，彙整成每個參數、每一層的偏誤（SE 單位）

# 每個分配一次抽 n 個。引數是長度 n（或 1）的向量，和 IR 的引數名稱相同
sim_rng <- list(
  dnorm = \(n, mean, sd) stats::rnorm(n, mean, sd),
  dlnorm = \(n, meanlog, sdlog) stats::rlnorm(n, meanlog, sdlog),
  dt = \(n, df, mu, sigma) mu + sigma * stats::rt(n, df),
  dlogis = \(n, location, scale) stats::rlogis(n, location, scale),
  dexp = \(n, rate) stats::rexp(n, rate),
  dgamma = \(n, shape, scale) stats::rgamma(n, shape = shape, scale = scale),
  dweib = \(n, shape, scale) stats::rweibull(n, shape, scale),
  dbeta = \(n, shape1, shape2) stats::rbeta(n, shape1, shape2),
  dunif = \(n, min, max) stats::runif(n, min, max),
  dbern = \(n, prob) stats::rbinom(n, 1L, prob),
  dbin = \(n, prob, size) stats::rbinom(n, size, prob),
  dpois = \(n, lambda) stats::rpois(n, lambda),
  dnegbin = \(n, prob, size) stats::rnbinom(n, size = size, prob = prob),
  dzipois = \(n, lambda, zi) stats::rpois(n, lambda) * (stats::runif(n) >= zi)
)
# 引數含整列（切點、步驟、類別機率）的分配：一列一個類別機率向量
sim_prob <- list(
  dordlogit = \(eta, cut) diff(c(0, stats::plogis(cut - eta), 1)),
  dordprobit = \(eta, cut) diff(c(0, stats::pnorm(cut - eta), 1)),
  dpcm = \(eta, cut, disc) sim_softmax(c(0, cumsum(disc * (eta - cut)))),
  dtppcm = \(eta, cut, disc) sim_softmax(c(0, cumsum(disc * (eta - cut)))),
  dcat = \(prob) prob / sum(prob),
  dcatlogit = \(z) sim_softmax(z)
)
sim_softmax <- function(x) {
  e <- exp(x - max(x))
  e / sum(e)
}

# 生資料要用的東西，只準備一次：IR、每一批（同一層、同一個宣告）的列、要抽的變數
sim_plan <- function(fit) {
  jc <- fit$jaba_call
  fail <- function(...) stop("jaba_simulate: ", ..., call. = FALSE)
  if (is.null(jc) || !inherits(jc$model, "jaba_dsl")) fail("needs a fit of jaba_fit() with a jaba_model()")
  tr <- jaba.ir::dsl_translate(jc$model, jc$data, coords = jc$coords)
  data <- as.list(jc$data)
  constants <- tr$constants %||% list()
  for (v in names(tr$data)) if (!is.null(constants[[v]])) constants[[v]] <- tr$data[[v]] else data[[v]] <- tr$data[[v]]
  used <- all.names(tr$code)
  dat_all <- c(data[names(data) %in% used], constants[names(constants) %in% used])
  mod <- fit$spec$module
  nat <- lapply(mod$transform$to_natural(fit$par), as.numeric)
  # 綁在一起的參數由模組給自然尺度的值。fix() 固定的元素在 IR 裡是常數，外層變數的也在 nat 裡
  ir0 <- jaba.ir::ir_compile(tr$code, dat_all)
  outer <- setdiff(intersect(names(nat), names(ir0$vars)), names(dat_all))
  for (v in outer) {
    n <- prod(ir0$vars[[v]]$dims)
    if (length(nat[[v]]) != n) fail("parameter `", v, "` is only partly estimated; this is not supported yet")
    ir0$values[[v]][] <- nat[[v]]
  }
  g <- seq_len(jaba.ir::ir_n_rows(ir0))
  # 外層參數已有值，它們的先驗列不抽
  tgt <- vapply(ir0$decls, `[[`, character(1), "target")[ir0$row_decl]
  # fix(as_data = TRUE) 另外有一份固定值當作先驗的觀測值：固定的元素不重抽，這一份也不抽
  copies <- unlist(lapply(tr$held, `[[`, "data_var"), use.names = FALSE)
  g <- g[!(tgt %in% c(outer, copies) & ir0$row_stoch)]
  lev <- jaba.ir::ir_row_levels(ir0, g)
  key <- paste(lev, ir0$row_decl[g])
  grp <- split(g, factor(key, levels = unique(key[order(lev, ir0$row_decl[g])])))
  drawn <- unique(tgt[g][ir0$row_stoch[g]])
  for (rows in grp) {
    d <- ir0$decls[[ir0$row_decl[rows[1L]]]]
    if (!ir0$row_stoch[rows[1L]]) next
    if (isTRUE(d$truncated)) fail("truncated distributions are not supported (`", d$target, "`)")
    if (!(d$dist %in% c(names(sim_rng), names(sim_prob)))) fail("no generator for ", d$dist, "() (`", d$target, "`)")
  }
  obs <- intersect(drawn, names(dat_all))
  for (v in obs) if (anyNA(dat_all[[v]])) fail("`", v, "` has missing values; this is not supported yet")
  # 使用者寫在工作環境裡、沒有登記的函數，擬合時也找得到
  own <- Filter(is.function, sapply(setdiff(used, names(dat_all)), gen_user_fun, simplify = FALSE))
  # tie()：抽的是 <name>_free，使用者的變數（元素照它的位置，fix() 固定的也在裡面）一起給
  tied <- names(Filter(\(t) (t$free_var %||% "") %in% drawn, tr$tie %||% list()))
  list(ir = ir0, groups = grp, observed = obs, latent = c(setdiff(drawn, obs), intersect(tied, names(ir0$values))), data = data, funs = own)
}

# 一批列的引數：每個引數一個向量（每列一個數）。式子能一次算完的（row_values()）一次算完，其他的一列一列算。
# by_row，或某個引數在一列裡不是一個數：改回傳每列一個 list
sim_args <- function(ir, rows, values, by_row) {
  d <- ir$decls[[ir$row_decl[rows[1L]]]]
  ex <- jaba.ir::ir_dist_args(d)
  nms <- stats::setNames(names(ex), names(ex))
  if (!by_row) {
    grid <- as.list(as.data.frame(d$grid[rows - ir$gid0[d$id], , drop = FALSE]))
    env <- list2env(c(ir$inputs, values), parent = jaba.ir::ir_fun_env())
    a <- lapply(nms, \(nm) row_values(ex[[nm]], grid, length(rows), env) %||%
      unlist(lapply(rows, \(g) jaba.ir::ir_row_param(ir, g, nm, values))))
    if (all(lengths(a) == length(rows)) && !any(vapply(a, is.matrix, logical(1)))) return(a)
  }
  lapply(rows, \(g) lapply(nms, \(nm) jaba.ir::ir_row_param(ir, g, nm, values)))
}

# 一份資料：values 是全部變數的值
sim_once <- function(pl) {
  old <- options(jaba.ir.custom_funs = utils::modifyList(getOption("jaba.ir.custom_funs", list()), pl$funs))
  on.exit(options(old))
  ir <- pl$ir
  values <- ir$values
  for (rows in pl$groups) {
    if (!ir$row_stoch[rows[1L]]) {
      values <- jaba.ir::ir_calculate(ir, rows, values)
      next
    }
    d <- ir$decls[[ir$row_decl[rows[1L]]]]
    n <- length(rows)
    if (d$dist %in% names(sim_prob)) {
      x <- vapply(sim_args(ir, rows, values, TRUE), \(a) {
        p <- do.call(sim_prob[[d$dist]], a)
        sample.int(length(p), 1L, prob = p)
      }, integer(1))
    } else {
      a <- sim_args(ir, rows, values, FALSE)
      x <- if (is.null(names(a))) vapply(a, \(b) do.call(sim_rng[[d$dist]], c(list(1L), b)), 0) else do.call(sim_rng[[d$dist]], c(list(n), a))
    }
    if (anyNA(x)) stop("jaba_simulate: could not draw `", d$target, "` at the estimates", call. = FALSE)
    def <- ir$def[[d$target]]
    values[[d$target]][match(rows, def)] <- x
  }
  values
}

# 在自己的亂數種子下執行，不動使用者的亂數狀態
sim_with_seed <- function(seed, expr) {
  has <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old <- if (has) get(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(if (has) assign(".Random.seed", old, envir = globalenv()) else
    if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) rm(".Random.seed", envir = globalenv()))
  set.seed(seed)
  force(expr)
}

sim_data <- function(pl, values) {
  out <- pl$data
  for (v in pl$observed) out[[v]][] <- values[[v]]
  out
}

#' Simulate data sets from a fitted model
#'
#' Draws the latent variables and the observed variables from the model with the outer parameters at their estimates.
#' Covariates, indices and the design stay as in the data of the fit. Elements held by `|> fix()` keep their values, also
#' with `as_data = TRUE`.
#'
#' @param fit A fit of [jaba_fit()].
#' @param nsim Number of data sets.
#' @param seed Seed; the random number state of the session is left alone.
#' @return A list of `nsim` elements, each with `data` (as the `data` argument of [jaba_fit()]) and `latent` (the drawn
#'   latent variables).
#' @export
jaba_simulate <- function(fit, nsim = 1L, seed = 1L) {
  pl <- sim_plan(fit)
  sim_with_seed(seed, lapply(seq_len(nsim), \(i) {
    v <- sim_once(pl)
    list(data = sim_data(pl, v), latent = v[pl$latent])
  }))
}

#' Check the shared-layer approximation by simulation
#'
#' With crossed or shared latent variables the marginal likelihood is approximated on the shared layer, by the Laplace
#' method or by collapsed variational inference. This check measures how far that moves the estimates. It simulates
#' data sets from the fitted model, and for each one compares, at the generating values, the gradient of the
#' objective the fit used with the gradient of the exact marginal likelihood ([lumos::lumos_layer_score()]). No model
#' is refitted. The mean difference, multiplied by the covariance matrix of the fit, is the bias of the estimates to
#' first order, in units of their standard errors.
#'
#' The bias is split into the part from the shared layer and the part from the number of quadrature points of the unit
#' layer. Sampling error is reported as `mcse`; when it is too large to decide, raise `nsim` first.
#'
#' What it does not tell: whether the model is right for the data, how the estimates behave when the bias is not small
#' (it is a first-order value), and the bias that maximum likelihood itself has in small samples.
#'
#' @param fit A fit of [jaba_fit()] with `method = "mml"` or `"map"`, standard errors, and a shared layer.
#' @param nsim Number of simulated data sets.
#' @param n_draws Length of the reference chain for each data set.
#' @param points_ref Quadrature points of the reference (default: those of the fit plus 6).
#' @param limit Bias, in standard errors, that counts as large.
#' @param seed Seed of the simulation.
#' @param threads Number of threads.
#' @return An object of class `jaba_score_check` with `table` (one row per outer parameter), `accept` (acceptance rate of
#'   the reference chain for each data set), `failed`, and the gradients of every data set in `gradients`.
#' @examples
#' \dontrun{
#' fit <- jaba_fit(model, data)
#' jaba_score_check(fit)
#' }
#' @export
jaba_score_check <- function(fit, nsim = 100L, n_draws = 200L, points_ref = NULL, limit = 0.1, seed = 1L, threads = NULL) {
  fail <- function(...) stop("jaba_score_check: ", ..., call. = FALSE)
  if (!inherits(fit, "lumos_fit")) fail("`fit` must come from jaba_fit()")
  sp <- fit$spec
  if (!length(sp$psi)) fail("the model has no shared layer; the quadrature check of the fit (fit$records$quad_check) covers the unit layer")
  if (is.null(fit$vcov)) fail("the fit has no standard errors")
  if (length(fit$records$fixed)) fail("fits with fixed parameters are not supported yet")
  nsim <- as.integer(nsim)
  if (is.na(nsim) || nsim < 10L) fail("`nsim` must be at least 10")
  # 模式裡寫的方法沒有照用的，檢查的是實際用的方法：說一次
  if (length(fit$records$marks)) message("jaba_score_check: ", paste(fit$records$marks, collapse = ". "))
  threads <- as.integer(threads %||% attr(fit$engine$um_fn, "um_threads", exact = TRUE) %||% 1L)
  t0 <- proc.time()[[3L]]
  pl <- sim_plan(fit)
  jc <- fit$jaba_call
  th <- setdiff(names(fit$par), sp$psi)
  bayes <- isTRUE(sp$module$bayes)
  outer <- if (bayes) do.call(jaba_map_outer, c(list(jc$model), jc$map, list(data = jc$data))) else list()
  # 生資料與參考鏈的種子要分開：同一個種子時，鏈的提議就是生出潛在變項的那串亂數，提議不再和資料獨立，結果會偏
  seeds <- sim_with_seed(seed, matrix(sample.int(.Machine$integer.max, 2L * nsim), nsim, 2L))
  one <- function(i) {
    v <- sim_with_seed(seeds[i, 1L], sim_once(pl))
    gm <- gen_model(jc$model, sim_data(pl, v), inits = jc$inits %||% list(), bayes = bayes, points = jc$points,
      coords = jc$coords, outer = outer, check = FALSE)
    if (inherits(gm, "gen_refused")) stop(attr(gm, "why"))
    lumos_layer_score(fit, gm$data, psi0 = unlist(lapply(sp$psi, \(s) as.numeric(v[[s]])), use.names = FALSE),
      n_draws = n_draws, points_ref = points_ref, seed = seeds[i, 2L], threads = threads, module = gm)
  }
  res <- lapply(seq_len(nsim), \(i) tryCatch(suppressWarnings(one(i)), error = \(e) conditionMessage(e)))
  bad <- vapply(res, is.character, logical(1))
  why <- unique(unlist(res[bad]))
  if (sum(!bad) < 10L) fail("only ", sum(!bad), " of ", nsim, " data sets could be evaluated: ", why[1L])
  res <- res[!bad]
  G <- lapply(stats::setNames(nm = c("method", "reference", "reference_coarse", "start")), \(k) do.call(rbind, lapply(res, `[[`, k)))
  P <- ncol(G$method)
  V <- fit$vcov[seq_len(P), seq_len(P), drop = FALSE]
  se <- sqrt(diag(V))
  # 目標是負的對數概似：偏誤 = -V * E[梯度差]，換成 SE 單位
  # 停在先驗界限上的參數沒有 SE（0），也就沒有以 SE 為單位的偏誤：NA
  shift <- \(D) -sweep(D %*% V, 2L, ifelse(se > 0, se, NA), "/")
  mc <- \(B) apply(B, 2L, stats::sd) / sqrt(nrow(B))
  tot <- shift(G$method - G$reference)
  sh <- shift(G$method - G$reference_coarse)
  un <- shift(G$reference_coarse - G$reference)
  nm <- casewise_labels(sp$module, th, vapply(fit$par, \(t) as.integer(t$numel()), integer(1)))
  b <- colMeans(tot)
  m <- mc(tot)
  tab <- data.frame(parameter = nm, bias = b, mcse = m, lower = b - 1.96 * m, upper = b + 1.96 * m,
    shared = colMeans(sh), unit = colMeans(un))
  tab$verdict <- ifelse(pmax(abs(tab$lower), abs(tab$upper)) < limit, "ok",
    ifelse(tab$lower > limit | tab$upper < -limit, "large", "unclear"))
  tab$verdict[!(se > 0)] <- "at bound"
  rownames(tab) <- NULL
  structure(list(table = tab, method = if (identical(sp$psi_method, "cvi")) "cvi" else "laplace", limit = limit,
    nsim = length(res), n_draws = n_draws, accept = vapply(res, `[[`, 0, "accept"), failed = sum(bad),
    failures = why, gradients = G, seconds = proc.time()[[3L]] - t0), class = "jaba_score_check")
}

#' @export
print.jaba_score_check <- function(x, digits = 3L, ...) {
  cat(sprintf("Shared-layer check of the %s fit: %d simulated data sets, %.0f s\n",
    if (x$method == "cvi") "collapsed variational" else "Laplace", x$nsim, x$seconds))
  cat(sprintf("Bias of the estimates in standard errors, from the shared layer and from the quadrature points of the unit layer.\n"))
  t <- x$table
  num <- vapply(t, is.numeric, logical(1))
  t[num] <- lapply(t[num], \(v) formatC(v, digits = digits, format = "f"))
  print(t, row.names = FALSE)
  if (x$failed > 0L) cat(sprintf("%d data sets could not be evaluated and were left out: %s\n", x$failed, x$failures[1L]))
  if (stats::median(x$accept) < 0.1) {
    cat(sprintf("The reference chain accepts %.0f%% of its proposals (median): mcse is large for that reason; raise n_draws.\n", 100 * stats::median(x$accept)))
  }
  big <- x$table$parameter[x$table$verdict == "large"]
  unc <- x$table$parameter[x$table$verdict == "unclear"]
  if (length(big)) {
    # 建議看誤差主要來自哪一層：每人層是節點不夠，共用層才是近似方法的問題
    b <- x$table[x$table$verdict == "large", ]
    from_unit <- abs(b$unit) > abs(b$shared)
    cat(sprintf("Larger than %.2f SE: %s.\n", x$limit, paste(big, collapse = ", ")))
    if (any(from_unit)) cat(sprintf("  %s: mostly from the unit layer; raise `points`.\n", paste(big[from_unit], collapse = ", ")))
    if (any(!from_unit)) cat(sprintf("  %s: mostly from the shared layer; %s.\n", paste(big[!from_unit], collapse = ", "),
      if (x$method == "laplace") "consider psi = \"cvi\"" else "consider more draws, cvi = list(S = ...)"))
  }
  if (length(unc)) cat(sprintf("Not decided at %d data sets: %s. Raise nsim.\n", x$nsim, paste(unc, collapse = ", ")))
  edge <- x$table$parameter[x$table$verdict == "at bound"]
  if (length(edge)) cat(sprintf("On a bound of the prior, without a standard error, so not checked: %s.\n", paste(edge, collapse = ", ")))
  if (!length(big) && !length(unc)) cat(sprintf("All %sparameters are within %.2f SE.\n", if (length(edge)) "other " else "", x$limit))
  invisible(x)
}
