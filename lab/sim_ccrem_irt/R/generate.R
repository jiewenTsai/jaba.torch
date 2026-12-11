# CCREM 交叉隨機效果 IRT 模擬研究：設計表、固定物件與資料生成器
# 依據：lab/sim_ccrem_irt/protocol.md (v1, 2026-12-10)

create_ccrem_design <- function() {
  SimDesign::createDesign(
    P = c(100L, 300L, 1000L),
    I = c(15L, 30L),
    sigma_i = c(0.6, 1.2),
    design_type = c("complete", "sparse50")
  )
}

create_ccrem_pilot_design <- function() {
  SimDesign::createDesign(
    P = c(100L, 300L),
    I = c(15L, 30L),
    sigma_i = 0.6,
    design_type = c("complete", "sparse50")
  )[c(1L, 3L, 6L, 8L), , drop = FALSE]
}

make_ccrem_fixed_objects <- function(run_hmc = TRUE, hmc_max_P = 300L,
                                     hmc_chains = 2L, hmc_iter = 1000L,
                                     hmc_warmup = 500L) {
  m_ccrem <- jaba.ir::jaba_model({
    mu ~ normal(0, 5)
    sigma_p ~ pc_sd(1, 0.01)
    sigma_i ~ pc_sd(1, 0.01)
    u_p ~ normal(0, sigma_p, dim = P) |> laplace()
    u_i ~ normal(0, sigma_i, dim = I) |> laplace()
    y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
  })

  list(
    model = m_ccrem,
    mu_true = 0.25,
    sigma_p_true = 1.0,
    run_hmc = isTRUE(run_hmc),
    hmc_max_P = as.integer(hmc_max_P),
    hmc_chains = as.integer(hmc_chains),
    hmc_iter = as.integer(hmc_iter),
    hmc_warmup = as.integer(hmc_warmup)
  )
}

# 產生平衡 50% 矩陣抽樣（確保每位受試者至少作答半數試題，且每題皆有充足作答人數）
build_sparse50_pairs <- function(P, I) {
  k_per_p <- as.integer(ceiling(I / 2))
  person_list <- vector("list", P)
  item_list <- vector("list", P)
  for (p in seq_len(P)) {
    chosen <- sort(sample.int(n = I, size = k_per_p, replace = FALSE))
    person_list[[p]] <- rep(p, times = k_per_p)
    item_list[[p]] <- chosen
  }
  person <- unlist(person_list, use.names = FALSE)
  item <- unlist(item_list, use.names = FALSE)

  # 極端小樣本保險：確保每題至少出現 2 次
  counts <- tabulate(item, nbins = I)
  if (any(counts < 2L)) {
    for (ii in which(counts < 2L)) {
      need <- 2L - counts[ii]
      cand_p <- sample.int(n = P, size = need, replace = FALSE)
      person <- c(person, cand_p)
      item <- c(item, rep(ii, times = need))
    }
  }
  list(person = as.integer(person), item = as.integer(item))
}

Generate <- function(condition, fixed_objects) {
  P <- as.integer(condition$P)
  I <- as.integer(condition$I)
  sigma_i <- as.numeric(condition$sigma_i)
  design_type <- as.character(condition$design_type)

  mu_true <- fixed_objects$mu_true
  sigma_p <- fixed_objects$sigma_p_true

  u_p_true <- stats::rnorm(n = P, mean = 0, sd = sigma_p)
  u_i_true <- stats::rnorm(n = I, mean = 0, sd = sigma_i)

  if (identical(design_type, "complete")) {
    grid <- expand.grid(person = seq_len(P), item = seq_len(I))
    person <- as.integer(grid$person)
    item <- as.integer(grid$item)
  } else {
    pairs <- build_sparse50_pairs(P = P, I = I)
    person <- pairs$person
    item <- pairs$item
  }

  eta <- mu_true + u_p_true[person] + u_i_true[item]
  prob <- stats::plogis(q = eta)
  y <- stats::rbinom(n = length(prob), size = 1L, prob = prob)

  list(
    data = list(
      P = P,
      I = I,
      person = person,
      item = item,
      y = as.integer(y)
    ),
    truth = list(
      mu = mu_true,
      sigma_p = sigma_p,
      sigma_i = sigma_i,
      icc_p = (sigma_p^2) / (sigma_p^2 + sigma_i^2 + (pi^2) / 3),
      icc_i = (sigma_i^2) / (sigma_p^2 + sigma_i^2 + (pi^2) / 3),
      u_p = u_p_true,
      u_i = u_i_true
    )
  )
}

# 大樣本生成器驗證（Morris 4.2 / Paxton Step 8）
verify_generator <- function(seed = 20261210L) {
  old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
    get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  } else {
    NULL
  }
  on.exit({
    if (is.null(old_seed)) {
      if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
    } else {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    }
  }, add = TRUE)
  set.seed(seed)

  fx <- make_ccrem_fixed_objects(run_hmc = FALSE)
  cond_c <- data.frame(P = 2000L, I = 100L, sigma_i = 1.2, design_type = "complete", stringsAsFactors = FALSE)
  cond_s <- data.frame(P = 2000L, I = 100L, sigma_i = 0.6, design_type = "sparse50", stringsAsFactors = FALSE)

  d_c <- Generate(cond_c, fx)
  d_s <- Generate(cond_s, fx)

  # 理論邊際答對率：E[plogis(mu + N(0, sigma_p^2 + sigma_i^2))]
  z_gh <- lumos::lumos_ghq_1d(21L)
  p_theo_c <- sum(z_gh$weights * stats::plogis(0.25 + sqrt(1^2 + 1.2^2) * z_gh$nodes))
  p_theo_s <- sum(z_gh$weights * stats::plogis(0.25 + sqrt(1^2 + 0.6^2) * z_gh$nodes))

  data.frame(
    check = c(
      "complete: mean(u_p)", "complete: sd(u_p)",
      "complete: mean(u_i)", "complete: sd(u_i)",
      "complete: mean(y)", "complete: n_obs",
      "sparse50: mean(y)", "sparse50: obs_frac",
      "sparse50: min_item_n"
    ),
    observed = c(
      mean(d_c$truth$u_p), stats::sd(d_c$truth$u_p),
      mean(d_c$truth$u_i), stats::sd(d_c$truth$u_i),
      mean(d_c$data$y), length(d_c$data$y),
      mean(d_s$data$y), length(d_s$data$y) / (2000 * 100),
      min(tabulate(d_s$data$item, nbins = 100L))
    ),
    expected = c(
      0, 1.0,
      0, 1.2,
      p_theo_c, 200000,
      p_theo_s, 0.50,
      1000
    ),
    stringsAsFactors = FALSE
  )
}
