# exp-advb：擬合之後的量（2026-12-18）。不依賴後端：ψ 層的物件只要有 eval(par) 回傳 f、g、par、H
#
# advb_psi_se()：ψ 層的標準誤
#   外層參數 θ：Laplace 目標對 θ 的 Hessian，用解析梯度的中央差分（目標裡有 ½ log|H|，全用自動微分要四階導數。
#     TMB 的 sdreport 也是對梯度做差分）。2 × (θ 的個數) 次求值
#   ψ：Var(ψ̂) ≈ H⁻¹ + J V_θ Jᵀ，J = dψ̂/dθ，直接用同一批求值回傳的 ψ̂ 做差分，不用多算
# 回傳的 vcov 是 (θ, ψ) 的聯合共變數，順序是 advb_pack(par[c(th, psi)])
# side："forward"（預設，使用者 2026-12-19 決定）是前向差分，P + 1 次求值，誤差是步長的一次方。"central" 是中央差分，2P + 1 次求值。實驗記錄 TE284：兩者的標準誤相差約 1e-4，前向的時間是一半
advb_psi_se <- function(lay, par, th, psi, h = 1e-4, side = c("forward", "central")) {
  side <- match.arg(side)
  # 引擎內部外層參數的順序是 setdiff(names(par), psi)。th 的順序不同時差分出來的矩陣列與行對不上（對抗審查 M5）
  if (!identical(th, setdiff(names(par), psi))) stop("advb: th must be setdiff(names(par), psi), in that order", call. = FALSE)
  x <- advb_pack(par[th])
  r0 <- lay$eval(par)
  par <- r0$par
  at <- function(xx) {
    cur <- par
    cur[th] <- advb_unpack(xx, par[th])
    r <- lay$eval(cur)
    list(g = r$g, s = advb_pack(r$par[psi]))
  }
  base <- if (side == "forward") list(g = r0$g, s = advb_pack(par[psi]))
  P <- length(x)
  Hh <- matrix(0, P, P)
  J <- matrix(0, length(advb_pack(par[psi])), P)
  for (i in seq_len(P)) {
    hi <- h * (1 + abs(x[i]))
    up <- at(replace(x, i, x[i] + hi))
    if (side == "forward") {
      Hh[, i] <- (up$g - base$g) / hi
      J[, i] <- (up$s - base$s) / hi
      next
    }
    dn <- at(replace(x, i, x[i] - hi))
    Hh[, i] <- (up$g - dn$g) / (2 * hi)
    J[, i] <- (up$s - dn$s) / (2 * hi)
  }
  asym <- max(abs(Hh - t(Hh))) / max(abs(Hh))
  Hs <- 0.5 * (Hh + t(Hh))
  if (!all(is.finite(Hs)) || min(eigen(Hs, symmetric = TRUE, only.values = TRUE)$values) <= 0) stop("advb: the information matrix of the outer parameters is not positive definite", call. = FALSE)
  V <- solve(Hs)
  Hi <- solve(as.matrix(r0$H))
  Vs <- Hi + J %*% V %*% t(J)
  list(par = par, vcov = rbind(cbind(V, V %*% t(J)), cbind(J %*% V, Vs)), se_th = sqrt(diag(V)), se_psi = sqrt(diag(Vs)),
    se_psi_cond = sqrt(diag(Hi)), asym = asym, n_eval = (if (side == "forward") P else 2L * P) + 1L)
}

# 每個單位的後驗平均與標準差（經驗貝氏，參數代入估計值），逐塊算。一組節點（M = 1）
advb_units <- function(lj, par, data, d, nodes, chunk = 2000L) {
  chunk <- advb_chunk_size(chunk)
  advb_check_data(data)
  n <- data[[1L]]$shape[1L]
  pu <- isTRUE(nodes$per_unit)
  if (!pu) {
    z <- nodes$z$reshape(c(nodes$K, d))
    lw <- nodes$logw$reshape(-1L)
  }
  mean <- torch_zeros(c(n, d), dtype = advb_dt)
  sd <- torch_zeros(c(n, d), dtype = advb_dt)
  is_laplace <- identical(nodes$objective, "laplace") || (identical(as.integer(nodes$K), 1L) && identical(as.integer(nodes$M), 1L))
  for (a in seq(1L, n, by = chunk)) {
    len <- min(chunk, n - a + 1L)
    dat <- lapply(data, \(t) t$narrow(1L, a, len))
    e <- with_enable_grad(advb_solve(lj, par, torch_zeros(c(len, d), dtype = advb_dt), dat, k = 0L))
    with_no_grad({
      if (is_laplace) {
        # Laplace（單節點）：後驗平均為眾數，插件標準差為局部曲率反矩陣 (-H)^{-1} = A A^T 對角線開根號（單點離散變異數恆為 0）
        mean[a:(a + len - 1L), ] <- e$c$detach()
        sd[a:(a + len - 1L), ] <- e$A$detach()$pow(2)$sum(dim = 3L)$clamp(min = 0)$sqrt()
      } else {
        if (pu) {
          # 每個單位各自的節點：取這一塊的
          nd <- if (isTRUE(nodes$lazy)) advb_nodes_at(nodes, a:(a + len - 1L)) else list(z = nodes$z$narrow(1L, a, len), logw = nodes$logw$narrow(1L, a, len))
          x <- e$c$detach()$unsqueeze(2L) + torch_einsum("nsj,nkj->nsk", list(nd$z$reshape(c(len, nodes$K, d)), e$A$detach()))
          lw <- nd$logw$reshape(c(len, nodes$K))
        } else {
          x <- e$c$detach()$unsqueeze(2L) + torch_einsum("sj,nkj->nsk", list(z, e$A$detach()))
        }
        w <- nnf_softmax(lj(par, x, dat) + lw, dim = 2L)$unsqueeze(3L)
        m <- (w * x)$sum(dim = 2L)
        mean[a:(a + len - 1L), ] <- m
        sd[a:(a + len - 1L), ] <- ((w * x$pow(2))$sum(dim = 2L) - m$pow(2))$clamp(min = 0)$sqrt()
      }
    })
  }
  list(mean = mean, sd = sd)
}

# 加上參數的不確定性：Var_i = 代入的後驗變異數 + J_i V J_iᵀ，J_i = d(後驗平均_i)/d(參數)，用中央差分
# names：vcov 的參數順序（par 裡的名稱）。2 × (參數個數) 次走訪
# nodes_jac：算 J_i 用的節點，預設和 nodes 相同。抽樣的節點下每個單位自己的後驗要比參數估計多很多節點才穩（實驗記錄 TE289），
#   但 J_i 是同一批節點上的差分，節點少也平滑，所以可以只有 base 用多的節點
advb_units_total <- function(lj, par, data, d, nodes, vcov, names, chunk = 2000L, h = 1e-4, nodes_jac = nodes) {
  base <- advb_units(lj, par, data, d, nodes, chunk)
  x <- advb_pack(par[names])
  P <- length(x)
  one <- function(xx) {
    cur <- par
    cur[names] <- advb_unpack(xx, par[names])
    advb_units(lj, cur, data, d, nodes_jac, chunk)$mean
  }
  Jm <- torch_stack(lapply(seq_len(P), \(i) {
    hi <- h * (1 + abs(x[i]))
    (one(replace(x, i, x[i] + hi)) - one(replace(x, i, x[i] - hi))) / (2 * hi)
  }), dim = 3L)
  extra <- torch_einsum("ndp,pq,ndq->nd", list(Jm, advb_t(vcov), Jm))
  list(mean = base$mean, sd_plugin = base$sd, sd = (base$sd$pow(2) + extra)$sqrt(), J = Jm)
}
