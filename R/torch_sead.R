# 通用 AD 路徑（SEAD 主線的候選；options(jaba.torch.sead = TRUE)，預設關，TE198）
#
# 每個單位的邊際對數概似 = 解出的 embedding（Newton 眾數 u、Hessian 的 Cholesky L）+ 節點表 + logsumexp。
# 全部單位相加才是對數概似，而和的導數等於導數的和，所以沿單位切塊，逐塊用 autograd 算完就放掉，記憶體只跟一塊有關。
# 任何概似都能用，沒有手推的導數。預設全程帶圖：先不帶圖解到眾數，再走
# 兩步帶圖 Newton，embedding 隨參數移動（兩步後誤差是四階，ψ 層要的三階導數都對，TE197），所以不用換中心的迴圈，
# 也不用事後修正（TE203）。options(jaba.torch.theta_onestep = FALSE) 改回凍結中心，較快，擬合後再修正一步

sead_on <- function() isTRUE(getOption("jaba.torch.sead", FALSE))
sead_grad <- function(y, x, graph = TRUE) {
  g <- torch::autograd_grad(y, x, create_graph = graph, retain_graph = graph, allow_unused = TRUE)
  Map(undef0, g, if (is.list(x)) x else list(x))
}

sead_parts <- function(q) {
  api <- q$parts_api()
  if (is.null(api)) return(NULL)
  d <- api$d_u
  # 記在物件上，不改全域的 onestep_on()：這條路徑不涵蓋的模式要照舊走預設路徑
  moving <- isTRUE(getOption("jaba.torch.theta_onestep", TRUE))
  # 每塊「列 × 節點」的上限
  cells <- getOption("jaba.torch.sead_cells", 2e5)
  rows_u <- max(api$unit_rows)
  size <- max(1L, floor(cells / (api$Q * rows_u)))
  units <- unname(split(seq_len(api$n_unit), (seq_len(api$n_unit) - 1L) %/% size))
  parts <- lapply(units, \(u) list(units = tl(u), n = length(u), all = api$build(u, api$Q), one = api$build(u, 1L)))
  if (any(vapply(parts, \(b) is.null(b$all) || is.null(b$one), logical(1)))) return(NULL)

  # 兩步帶圖 Newton：從眾數出發，H 也帶圖
  embed <- function(pt, env, u) {
    gh <- function(u) {
      g <- sead_grad(api$eval(pt$one, u$unsqueeze(1L), env)$sum(), u)[[1L]]
      list(g = g, H = torch::torch_stack(lapply(seq_len(d), \(j) sead_grad(g[, j]$sum(), u)[[1L]]), dim = 3L))
    }
    u <- u$detach()$requires_grad_(TRUE)
    for (i in 1:2) {
      s <- gh(u)
      u <- u - torch::linalg_solve(s$H, s$g$unsqueeze(3L))$squeeze(3L)
    }
    list(u = u, L = torch::linalg_cholesky(-gh(u)$H))
  }
  # 一塊單位的 −Σ log 邊際概似
  marg <- function(pt, p_t, u_list = NULL) {
    env <- api$env(p_t, u_list)$env
    ce <- api$centre()
    e <- list(u = ce$u$index_select(1L, pt$units), L = ce$L$index_select(1L, pt$units))
    if (moving) e <- torch::with_enable_grad(embed(pt, env, e$u))
    delta <- torch::linalg_solve_triangular(e$L$transpose(2L, 3L), api$nodes(pt$units), upper = TRUE)
    lj <- api$eval(pt$all, e$u$unsqueeze(1L) + delta$permute(c(3L, 1L, 2L)), env)
    logdet <- torch::torch_diagonal(e$L, dim1 = 2L, dim2 = 3L)$log()$sum(dim = 2L)
    -(torch::torch_logsumexp(lj + api$logw(pt$units), dim = 2L) - logdet)$sum()
  }
  # 不屬於單位的項（先驗、Jacobian）當成另一塊
  prior <- function(p_t, u_list = NULL) {
    o <- api$env(p_t, u_list)
    -(if (is.null(o$jac)) o$outer else o$outer + o$jac)
  }
  terms <- c(list(prior), lapply(parts, \(pt) \(p_t, u_list = NULL) marg(pt, p_t, u_list)))
  # 中心跟著參數移動時，每次求值都重解眾數
  recentre <- function(p_t, u_list = NULL) {
    if (moving || is.null(api$centre())) q$refresh_centers(p_t$detach(), lapply(u_list, \(t) t$detach()))
  }
  # 逐塊算 f(term) 並加總；f 回傳張量的 list
  add_up <- function(f) {
    tot <- NULL
    for (i in seq_along(terms)) {
      r <- lapply(f(terms[[i]]), \(t) t$detach())
      tot <- if (is.null(tot)) r else Map(`+`, tot, r)
      r <- NULL
      if (i %% 8L == 0L) gc(full = FALSE)
    }
    tot
  }
  hess <- function(g, u, graph) lumos::lumos_batched_grad(g, u, torch::torch_eye(u$numel(), dtype = dt64()),
    retain_graph = TRUE, create_graph = graph)

  inner <- list(
    costly_H = TRUE,
    needs_centres = \() is.null(api$centre()),
    prep = \(...) TRUE,
    eval = function(p_t, u_t, split_u, need, ul_info = NULL) {
      p <- p_t$detach()
      recentre(p, split_u(u_t$detach()))
      if (need == 0L) return(list(f = torch::with_no_grad(add_up(\(tm) list(tm(p, split_u(u_t$detach())))))[[1L]]))
      torch::with_enable_grad({
        r <- add_up(function(tm) {
          u <- u_t$detach()$requires_grad_(TRUE)
          f <- tm(p, split_u(u))
          g <- sead_grad(f, u, graph = need >= 2L)[[1L]]
          if (need < 2L) return(list(f, g))
          list(f, g, if (g$requires_grad) hess(g, u, FALSE) else torch::torch_zeros(c(u$numel(), u$numel()), dtype = dt64()))
        })
        list(f = r[[1L]], g = r[[2L]], H = if (need >= 2L) ts(0.5) * (r[[3L]] + r[[3L]]$t()))
      })
    },
    tmc = \(p_t, u_t) NULL
  )
  # Laplace 目標 f + ½ log|H| 對 φ 的梯度。W = H⁻¹ 固定時 ½ log|H| 的微分是 ½ tr(W dH)，對每塊可加；
  # ψ̂ 隨 φ 移動的部分由隱函數定理一次解完
  outer_grad <- function(p_t, u_t, H, split_u) torch::with_enable_grad({
    recentre(p_t, split_u(u_t))
    L <- torch::linalg_cholesky(H)
    W <- torch::torch_cholesky_inverse(L)
    d1 <- add_up(function(tm) {
      p <- p_t$detach()$requires_grad_(TRUE)
      u <- u_t$detach()$requires_grad_(TRUE)
      f <- tm(p, split_u(u))
      g <- sead_grad(f, u)[[1L]]
      s <- if (g$requires_grad) f + ts(0.5) * (W * hess(g, u, TRUE))$sum() else f
      sead_grad(s, list(p, u), graph = FALSE)
    })
    v <- torch::torch_cholesky_solve(d1[[2L]]$unsqueeze(2L), L)$squeeze(2L)
    d2 <- add_up(function(tm) {
      p <- p_t$detach()$requires_grad_(TRUE)
      u <- u_t$detach()$requires_grad_(TRUE)
      g <- sead_grad(tm(p, split_u(u)), u)[[1L]]
      if (g$requires_grad) sead_grad((v * g)$sum(), p, graph = FALSE) else list(torch::torch_zeros_like(p))
    })
    as.numeric((d1[[1L]] - d2[[1L]])$cpu())
  })
  list(inner = inner, outer_grad = outer_grad, recentre = recentre, add_up = add_up, n_parts = length(parts), moving = moving)
}

# 只有 θ 層：同一組塊，直接加總
sead_attach <- function(o) {
  s <- sead_parts(o)
  if (is.null(s)) return(o)
  nm <- names(o$par)
  o$fn <- function(p = o$par) {
    o$env$last.par <- stats::setNames(as.numeric(p), nm)
    p_t <- tt(unname(as.numeric(p)))
    s$recentre(p_t)
    as.numeric(torch::with_no_grad(s$add_up(\(tm) list(tm(p_t))))[[1L]]$item())
  }
  o$gr <- function(p = o$par) {
    torch_state$used <- TRUE
    o$env$last.par <- stats::setNames(as.numeric(p), nm)
    p_t <- tt(unname(as.numeric(p)))
    s$recentre(p_t)
    as.numeric(torch::with_enable_grad(s$add_up(function(tm) {
      x <- p_t$detach()$requires_grad_(TRUE)
      sead_grad(tm(x), x, graph = FALSE)
    }))[[1L]]$cpu())
  }
  o$env$theta_chunked <- TRUE
  o$env$sead_parts <- s$n_parts
  o$env$sead_moving <- s$moving
  o
}
