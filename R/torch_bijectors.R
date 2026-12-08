# 純 torch 張量雙射變換（無 jaba.ir / map 相依，穩定後可直接下沉至 torchkit）
# 所有張量皆維持 float64，且只用 out-of-place 操作以確保 autograd 正確。

#' Additive log-ratio simplex bijector (unconstrained R^(K-1) -> simplex S^K)
#' @noRd
t_simplex_constrain <- function(th) {
  z <- torch::torch_cat(list(th, tt(0)), dim = 1L)
  log_s <- z - torch::torch_logsumexp(z, dim = 1L)
  list(
    x = torch::torch_exp(log_s),
    jac = torch::torch_sum(log_s)
  )
}

#' Logit unit-interval bijector (unconstrained R -> (0, 1))
#' @noRd
t_logit_constrain <- function(th) {
  list(
    x = torch::torch_sigmoid(th),
    jac = torch::torch_sum(-torch::nnf_softplus(-th) - torch::nnf_softplus(th))
  )
}

#' Log-Cholesky positive-definite matrix bijector (unconstrained R^(p*(p+1)/2) -> vec(M))
#' @noRd
t_pd_cholesky_constrain <- function(th, p, lt_idx, dg_idx) {
  n_th <- length(lt_idx)
  log_diag <- th$index_select(1L, tl(dg_idx))
  jac <- tt(p * log(2)) + torch::torch_sum(tt(p - seq_len(p) + 2) * log_diag)

  # Out-of-place: 將對角線位置替換為 exp(log_diag)
  is_dg <- logical(n_th)
  is_dg[dg_idx] <- TRUE
  non_dg <- which(!is_dg)
  if (length(non_dg) > 0L) {
    vals <- torch::torch_cat(list(
      th$index_select(1L, tl(non_dg)),
      torch::torch_exp(log_diag)
    ), dim = 1L)$index_select(1L, tl(order(c(non_dg, dg_idx))))
  } else {
    vals <- torch::torch_exp(log_diag)
  }

  # 依 column-major 順序把下三角向量散入 p*p 扁平張量，再轉成 (p, p) 矩陣
  flat <- torch::torch_zeros(p * p, dtype = dt64())$scatter(1L, tl(lt_idx), vals)
  # R 的 matrix() 是 column-major；torch$view() 是 row-major，故先 view(c(p, p))$t() 還原 column-major
  low <- flat$view(c(p, p))$t()
  m_mat <- torch::torch_matmul(low, low$t())
  list(
    x = m_mat$t()$contiguous()$view(c(p * p)),
    jac = jac
  )
}
