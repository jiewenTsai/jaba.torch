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
lq_attach_unit_ll <- function(o_mix, q_inner) {
  li <- o_mix$laplace_inner
  env <- o_mix$env
  if (is.null(li) || !is.function(q_inner$eval_unit_fn)) return(o_mix)
  own <- new.env(parent = emptyenv())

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

