# torch_laplace_quad（|> laplace() 疊在 |> integrate() 上）的逐單位對數概似與 Laplace IS 檢查
#
# 單位是求積的單位（例如受試者 p）。Laplace 變數 b（例如隨機試題難度）被好幾個單位共用，
# 所以 log p(y | ψ) 不能拆成各單位的和。我們的定義（理由見 plans/eng/notes.md）：
#   ll_p(ψ, b) = log ∫ p(y_p | θ_p, b, ψ) p(θ_p | b, ψ) dθ_p        （θ_p 用求積積掉）
#   Σ_p ll_p(ψ, b) = log p(y | ψ, b)
# jaba_log_lik() 的第 s 列用一組聯合抽樣 (ψ_s, b_s)：ψ_s 來自 torch_draws()，
# b_s | ψ_s ~ N(b̂(ψ_s), H(ψ_s)^{-1}) 是內層 Laplace 的高斯近似。這和 MCMC 的 log_lik 一樣
# （以所有參數與共用的隨機效果為條件），PSIS-LOO 估的是「同一批題目、新的一位受試者」的預測。
# 只屬於單一單位的 Laplace 元素（例如每人一個 u_p）若當條件，留一法就失去意義，所以直接報錯。

# 由眾數與 Hessian 抽 u = û + L⁻ᵀ ε（打包形狀）。eps_fn(n) 給 n 個標準常態
lq_offset <- function(li, H, eps) {
  if (li$is_block && li$d_u == 1L) {
    return(eps / torch::torch_sqrt(H))
  }
  L <- torch::linalg_cholesky(H)
  if (li$is_block) {
    return(torch::linalg_solve_triangular(L$transpose(2L, 3L), eps$unsqueeze(3L), upper = TRUE)$squeeze(3L))
  }
  torch::linalg_solve_triangular(L$t(), eps$unsqueeze(2L), upper = TRUE)$squeeze(2L)
}

# 打包形狀裡真正的 Laplace 元素（補齊的位置為 0）
lq_active_mask <- function(li, shape) {
  m <- torch::torch_ones(shape, dtype = dt64())
  if (isTRUE(li$has_pad)) m$reshape(c(-1L))$index_fill_(1L, li$pad_pos_t, 0.0)
  m
}

# 掛上 env$unit_ll_draw、env$laplace_is_check。o_mix 是 torch_laplace_prog_obj()，q_inner 是 torch_quad_obj(allow_random = TRUE)
# n_refresh > 0：每次取內層狀態前先換求積中心幾輪（中心放到這組 ψ 的 Laplace 眾數上）。只給私有物件用
# （Schur 的巢狀物件，1 點求積對中心很敏感）；擬合自己的物件不換，以免改動擬合的狀態
lq_attach_unit_ll <- function(o_mix, q_inner, n_refresh = 0L) {
  li <- o_mix$laplace_inner
  env <- o_mix$env
  if (is.null(li) || !is.function(q_inner$eval_unit_fn)) return(o_mix)
  env$unit_n_obs <- q_inner$env$unit_n_obs
  own <- new.env(parent = emptyenv())
  if (n_refresh > 0L && is.function(o_mix$refresh_centers)) {
    state0 <- li$state
    li$state <- function(p_num) {
      for (r in seq_len(n_refresh)) {
        sh <- o_mix$refresh_centers(p_num)
        if (is.finite(sh) && sh < 1e-8) break
      }
      state0(p_num)
    }
    o_mix$laplace_inner <- li
  }

  # 每個 Laplace 元素碰到幾個求積單位：逐一擾動，看哪些單位的 ll 變了（只做一次）
  check_shared <- function(p_num) {
    if (!is.null(own$checked)) return(invisible(TRUE))
    n_out <- q_inner$env$n_outer_obs %||% 0L
    if (n_out > 0L) {
      stop(sprintf(paste0("jaba_log_lik: %d observed values are not inside any integrate() unit, so a per-unit ",
        "log-likelihood would leave them out. jaba_log_lik() and jaba_cpo() need every observation to belong to ",
        "an integrate() unit"), n_out), call. = FALSE)
    }
    st <- li$state(p_num)
    p_t <- tt(unname(as.numeric(p_num)))
    u_flat <- li$unpack(st$u)
    torch::with_no_grad({
      ll0 <- as.numeric(q_inner$eval_unit_fn(p_t, li$split(u_flat))$to(device = "cpu"))
      n_touch <- integer(li$K)
      for (k in seq_len(li$K)) {
        e_k <- torch::torch_zeros(li$K, dtype = dt64())
        e_k[k] <- 0.5
        llk <- as.numeric(q_inner$eval_unit_fn(p_t, li$split(u_flat + e_k))$to(device = "cpu"))
        n_touch[k] <- sum(abs(llk - ll0) > 1e-9 * (1 + abs(ll0)))
      }
    })
    if (length(ll0) > 1L && any(n_touch == 1L)) {
      stop(sprintf(paste0("jaba_log_lik: %d of the %d laplace() elements each belong to a single integrate() unit ",
        "(for example one effect per person). A per-unit log-likelihood would condition on them, and ",
        "leave-one-out would no longer leave the unit out. Not supported yet: put these effects in integrate() ",
        "together with the unit's other latent variables"), sum(n_touch == 1L), li$K), call. = FALSE)
    }
    own$checked <- TRUE
    own$n_touch <- n_touch
    invisible(TRUE)
  }

  # p_num：外層參數一列；draw = TRUE 時 b ~ N(b̂, H⁻¹)（用 R 的亂數），FALSE 時 b = b̂
  env$unit_ll_draw <- function(p_num, draw = TRUE) {
    check_shared(p_num)
    st <- li$state(p_num)
    if (!is.finite(st$max_g) || st$max_g > 1e-3) {
      warning(sprintf("jaba_log_lik: inner Laplace mode did not converge at a parameter draw (max |g| = %.3g)", st$max_g),
        call. = FALSE)
    }
    p_t <- tt(unname(as.numeric(p_num)))
    torch::with_no_grad({
      u_pk <- st$u
      if (isTRUE(draw)) {
        shape <- u_pk$shape
        eps <- tt(stats::rnorm(prod(shape)))$reshape(shape) * lq_active_mask(li, shape)
        u_pk <- u_pk + lq_offset(li, st$H, eps)
      }
      as.numeric(q_inner$eval_unit_fn(p_t, li$split(li$unpack(u_pk)), fresh = TRUE)$to(device = "cpu"))
    })
  }

  # Laplace IS 檢查：Laplace 變數整塊（共用的 b 是一個區塊；區塊對角時每塊各算）用重要性抽樣修正
  # Δ = log E_q[p(y, b | ψ) / q(b)] − log p̂_Laplace(y | ψ)。區塊對角時 Σ_u Δ_u
  env$laplace_is_check <- function(p_num, S = 200L, proposal = c("defensive_t6", "gaussian"), seed = 20261213L) {
    proposal <- match.arg(proposal)
    S <- as.integer(S)
    st <- li$state(p_num)
    p_t <- tt(unname(as.numeric(p_num)))
    local_seed(seed)
    shape <- st$u$shape
    n_blk <- if (li$is_block) li$n_unit else 1L
    d_blk <- if (li$is_block) li$d_u else li$K
    act <- as.matrix(lq_active_mask(li, shape)$reshape(c(n_blk, d_blk))$to(device = "cpu"))
    dims_u <- rowSums(act)
    nu <- 6
    f_hat <- as.numeric(st$f$to(device = "cpu"))
    # 每塊的 −log p(y, b̂ | ψ)：區塊對角時要逐塊，這裡只能拿到總和，所以區塊情形以總和計（S × 1）
    lr <- matrix(NA_real_, S, 1L)
    lq <- numeric(S)
    torch::with_no_grad({
      hld <- as.numeric(li$half_logdet(st$H)$to(device = "cpu"))
      for (s in seq_len(S)) {
        eps <- matrix(stats::rnorm(n_blk * d_blk), n_blk, d_blk) * act
        sc <- rep(1, n_blk)
        if (proposal == "defensive_t6" && s > S %/% 2L) sc <- 1 / sqrt(stats::rchisq(n_blk, nu) / nu)
        eps <- eps * sc
        q2 <- rowSums(eps^2)
        lg <- -0.5 * q2 - dims_u * (0.5 * log(2 * pi))
        if (proposal == "defensive_t6") {
          lt6 <- lgamma(0.5 * (nu + dims_u)) - lgamma(0.5 * nu) - 0.5 * dims_u * log(nu * pi) -
            0.5 * (nu + dims_u) * log1p(q2 / nu)
          top <- pmax(lg, lt6)
          lq_b <- top + log(0.5 * exp(lg - top) + 0.5 * exp(lt6 - top))
        } else {
          lq_b <- lg
        }
        eps_t <- tt(as.numeric(t(eps)))$reshape(shape)
        u_s <- st$u + lq_offset(li, st$H, eps_t)
        f_s <- as.numeric(li$eval_joint(p_t, u_s)$to(device = "cpu"))
        # log q(b) = Σ 標準化密度 + log|L|（z = û + L⁻ᵀ ε 的 Jacobian）
        lr[s, 1L] <- -f_s - (sum(lq_b) + hld)
      }
    })
    ps <- jaba_psis(lr)
    top <- max(lr[, 1L])
    lme <- top + log(mean(exp(lr[, 1L] - top)))
    log_lap <- -(f_hat + hld - li$const_log2pi)
    w <- exp(lr[, 1L] - top)
    var_c <- stats::var(w) / S / mean(w)^2
    list(delta = lme - log_lap, delta_se = sqrt(var_c), delta_unit = lme - log_lap, pareto_k = ps$pareto_k,
      n_eff = ps$n_eff, k_threshold = ps$k_threshold, S = S, proposal = proposal, engine = ps$engine,
      n_dim = li$K)
  }
  o_mix
}


# torch_schur（交叉的純 Laplace，例如學生 u_p 與老師 v_k 都 laplace()）的逐單位對數概似與 IS 檢查。
# 單位是 Schur 分割的 p 側（塊小、塊數多的那一側，例如學生）。i 側（例如老師）是共用效果，當條件。
# 和 torch_laplace_quad 同一個定義：ll_p(ψ, v) = log ∫ p(y_p | u_p, v, ψ) p(u_p | ψ) du_p。
# 做法：把 p 側變數改成自適應求積、i 側照舊 Laplace，接到 lq_attach_unit_ll()。
#   log_lik：p 側用 1 點自適應求積，也就是每單位的 Laplace，和使用者選的 laplace() 一致
#   laplace_check：p 側用每維 default_quad_points(d) 點（接近精確），i 側用重要性抽樣，
#   和擬合的聯合 Laplace 比，所以兩層的 Laplace 誤差一起檢查
# 交叉 Laplace 的共用側資訊：通用 Laplace 的 laplace_schur（P4），或舊的 Schur 樣板（torch_schur）。沒有時 NULL
lq_schur_info <- function(fit) {
  ob <- fit$objective
  if (!is.null(ob$laplace_schur)) return(ob$laplace_schur)
  fl <- ob$env$fast_laplace
  if (identical(fit$backend, "torch_schur") && !is.null(fl)) {
    return(list(p_vars = fl$jaba_torch_laplace$p_vars, d_p = fl$jaba_torch_laplace$d_p %||% 1L,
      draw_random = fl$env$draw_random))
  }
  NULL
}

lq_schur_nested <- function(fit, points) {
  env <- fit$objective$env
  key <- paste0("schur_nested_", points)
  if (!is.null(env[[key]])) return(env[[key]])
  info <- lq_schur_info(fit)
  prog <- env$program %||% fit$objective$program
  if (is.null(prog) || is.null(info$p_vars)) {
    stop("jaba_log_lik: this torch_schur fit does not carry its program; refit with jaba_fit()", call. = FALSE)
  }
  ir <- prog$meta$ir
  lay <- ir$layer$vars
  p_vars <- info$p_vars
  i_vars <- setdiff(lay$random, p_vars)
  if (length(i_vars) == 0L) {
    stop("jaba_log_lik: the torch_schur fit has no shared (i-side) laplace() variables", call. = FALSE)
  }
  if (isTRUE(info$d_p > 6L)) {
    stop(sprintf("jaba_log_lik: the units of this torch_schur fit have %d laplace() elements each; at most 6 are supported",
      info$d_p), call. = FALSE)
  }
  ir2 <- jaba.ir::ir_layer(ir, prog$meta$data_used, fixed = lay$fixed, random = i_vars, sr = p_vars,
    marginalize = lay$marginalize, log_par = lay$log_par, pd_par = lay$pd_par, bayes = isTRUE(ir$layer$bayes))
  prog2 <- torch_program(ir2, map = prog$meta$map %||% list())
  prog2$meta$map <- prog$meta$map
  prog2$meta$tr <- prog$meta$tr
  prog2$meta$data_used <- prog$meta$data_used
  if (!identical(names(prog2$par), names(prog$par))) {
    stop("jaba_log_lik: could not rebuild the torch_schur model with the same outer parameters", call. = FALSE)
  }
  q_inner <- torch_quad_obj(prog2, points = as.integer(points), adaptive = TRUE, he_mode = "none", allow_random = TRUE)
  o2 <- torch_laplace_prog_obj(prog2, he_mode = "none", eval_joint_fn = q_inner$eval_joint_fn,
    refresh_inner_fn = q_inner$refresh_centers)
  o2 <- lq_attach_unit_ll(o2, q_inner, n_refresh = 10L)
  o2$q_inner <- q_inner
  o2$p_vars <- p_vars
  o2$i_vars <- i_vars
  env[[key]] <- o2
  o2
}

# log_lik：(ψ, v) 用擬合本身的聯合 Laplace（v ~ N(v̂, S⁻¹)），每個單位的 u_p 用自適應 GH 積掉，
# 點數和 C 格（laplace_quad）的預設相同：每維 default_quad_points(d_p)，每次重新找中心。
# points = 1L 就是每單位 Laplace，只給測試用（恆等式：單位加回去等於聯合 Laplace）
lq_schur_unit_ll <- function(fit, points = NULL) {
  env <- fit$objective$env
  info <- lq_schur_info(fit)
  d_p <- info$d_p %||% 1L
  if (is.null(points)) points <- default_quad_points(d_p)
  key <- paste0("schur_unit_ll_draw_", points)
  if (is.function(env[[key]])) return(env[[key]])
  fast_env <- list(draw_random = info$draw_random)
  if (!is.function(fast_env$draw_random)) {
    stop("jaba_log_lik: this torch_schur fit cannot draw its shared effects; refit with jaba_fit()", call. = FALSE)
  }
  o1 <- lq_schur_nested(fit, points)
  q1 <- o1$q_inner
  checked <- FALSE
  fn <- function(p_num, draw = TRUE) {
    dr <- fast_env$draw_random(as.numeric(p_num), draw = draw)
    p_t <- tt(unname(as.numeric(p_num)))
    u_list <- lapply(dr$values[o1$i_vars], tt)
    ll <- torch::with_no_grad(as.numeric(q1$eval_unit_fn(p_t, u_list, fresh = TRUE)$to(device = "cpu")))
    if (!checked) {
      if ((q1$env$n_outer_obs %||% 0L) > 0L) {
        stop(sprintf("jaba_log_lik: %d observed values are not inside any unit of the torch_schur fit", q1$env$n_outer_obs),
          call. = FALSE)
      }
      checked <<- TRUE
    }
    ll
  }
  attr(fn, "unit_n_obs") <- q1$env$unit_n_obs
  attr(fn, "centre_shift") <- tryCatch(lq_schur_centre_shift(fit, o1, fast_env), error = function(e) NA_real_)
  attr(fn, "unit_integration") <- sprintf("adaptive Gauss-Hermite, %d points per dimension over %s; conditional on %s",
    as.integer(points), paste(o1$p_vars, collapse = ", "), paste(o1$i_vars, collapse = ", "))
  env[[key]] <- fn
  fn
}

lq_schur_is_check <- function(fit, S, proposal, seed) {
  d_p <- lq_schur_info(fit)$d_p %||% 1L
  pts <- default_quad_points(d_p)
  o2 <- lq_schur_nested(fit, pts)
  p <- as.numeric(fit$par)
  r <- o2$env$laplace_is_check(p, S = S, proposal = proposal, seed = seed)
  # r$delta 是相對巢狀物件自己的 Laplace（log_lap = -o2$fn）；換成相對擬合的聯合 Laplace（-fit$objective$fn）
  st <- o2$laplace_inner$state(p)
  fn_nested <- as.numeric(o2$fn(p))
  fn_joint <- as.numeric(fit$objective$fn(p))
  r$delta_inner_layer <- fn_joint - fn_nested
  r$delta <- r$delta - fn_nested + fn_joint
  r$delta_unit <- NULL
  r$unit_points <- pts
  r$delta_shared_layer <- r$delta - r$delta_inner_layer
  r$layer_vars <- list(unit = o2$p_vars, shared = o2$i_vars)
  r
}

# 共用效果的中心差：log_lik 抽 v 用聯合 Laplace 的眾數 v̂_joint，但每個單位的 u_p 是用求積精確積掉的，
# 精確積掉 u 之後 v 的眾數 v̂_nested 會稍有不同。回傳 max |v̂_nested − v̂_joint| ÷ sd(v)，sd 取 S⁻¹ 對角線開根號
lq_schur_centre_shift <- function(fit, o_nested, fast_env) {
  p <- as.numeric(fit$par)
  li <- o_nested$laplace_inner
  st <- li$state(p)
  v_nested <- as.numeric(li$unpack(st$u)$to(device = "cpu"))
  dr <- fast_env$draw_random(p, draw = FALSE)
  v_joint <- unlist(dr$values[o_nested$i_vars], use.names = FALSE)
  sd_v <- unlist(dr$sd[o_nested$i_vars], use.names = FALSE)
  if (length(v_nested) != length(v_joint)) return(NA_real_)
  ok <- is.finite(sd_v) & sd_v > 0
  max(abs(v_nested[ok] - v_joint[ok]) / sd_v[ok])
}
