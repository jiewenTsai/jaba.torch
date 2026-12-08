sim_generate <- function(condition, fixed_objects = NULL) {
  n <- fixed_objects$n
  J <- fixed_objects$J
  m_w <- fixed_objects$m_w
  beta_true <- fixed_objects$beta_true
  b_true <- fixed_objects$b_true
  delta <- condition$delta

  x <- as.numeric(scale(stats::rnorm(n)))
  theta <- beta_true * x + stats::rnorm(n, 0, 1)

  p_idx <- rep(seq_len(n), each = 2L)
  prob_1 <- ifelse(x[p_idx] > 0, 0.85, 0.15)
  i_idx <- ifelse(stats::runif(length(p_idx)) < prob_1, 1L, 2L)
  y <- theta[p_idx] + b_true[i_idx] + stats::rnorm(length(p_idx), 0, 1)

  w <- theta + b_true[1L] + delta + stats::rnorm(n, 0, 0.4)

  list(
    y = y,
    w = w,
    x = x,
    person = p_idx,
    item = i_idx,
    n = n,
    J = J
  )
}
