# 通用 AD 路徑（SEAD 主線的候選；options(jaba.torch.sead = TRUE)，預設關，TE198）
#
# 每個單位的邊際對數概似 = 解出的 embedding（Newton 眾數 u、Hessian 的 Cholesky L）+ 節點表 + logsumexp。
# 全部單位相加才是對數概似，而和的導數等於導數的和，所以沿單位切塊，逐塊用 autograd 算完就放掉，記憶體只跟一塊有關。
# 任何概似都能用，沒有手推的導數。預設全程帶圖：先不帶圖解到眾數，再走幾步帶圖 Newton，embedding 隨參數移動
# （k 步後前 2^k − 1 階導數正確，TE197），所以不用換中心的迴圈，也不用事後修正（TE203）。
#
# 計算交給 lumos::lumos_unit_marginal()（TE205）：這裡只給每個單位的 log 概似，錄一次，之後在 C++ 執行，各塊分到多條執行緒。
# 錄不起來（例如算式在 R 裡讀了張量的值）、第一次的值和 R 版不同、或某個點在 C++ 失敗時，退回這個檔案裡的 R 版，目標函數相同。
# obj$env$sead_state 記錄實際用的是哪一個和原因。
#
# options：jaba.torch.sead_rows（預設 TRUE：ψ 層的 Hessian 逐列組出、節點固定，每塊先和逐維的結果比過才用，TD222）、
# jaba.torch.sead_threads（執行緒數，預設同 torch）、jaba.torch.sead_cells（每塊「列 × 節點」上限）、
# jaba.torch.sead_cpp = FALSE（只用 R 版）、jaba.torch.theta_onestep = FALSE（凍結中心的 R 版，擬合後再修正一步）

sead_on <- function() isTRUE(getOption("jaba.torch.sead", FALSE))
sead_grad <- function(y, x, graph = TRUE) {
  g <- torch::autograd_grad(y, x, create_graph = graph, retain_graph = graph, allow_unused = TRUE)
  Map(undef0, g, if (is.list(x)) x else list(x))
}

# lumos_unit_marginal() 的外殼。make(p, psi) 建立並錄製，ref(p, psi) 是 R 版的值。run() 回傳張量的 list，用不了時回傳 NULL
sead_cpp <- function(make, ref) {
  st <- new.env(parent = emptyenv())
  st$engine <- "none yet"
  st$why <- NULL
  st$misses <- 0L
  f <- NULL
  off <- !isTRUE(getOption("jaba.torch.sead_cpp", TRUE))
  if (off) {
    st$engine <- "r"
    st$why <- "options(jaba.torch.sead_cpp = FALSE)"
  }
  give_up <- function(msg) {
    st$engine <- "r"
    st$why <- msg
    f <<- NULL
    if (isTRUE(getOption("jaba.torch.jit_debug"))) message("jaba.torch sead: R path: ", msg)
    NULL
  }
  finite <- \(r) all(vapply(r, \(t) as.logical(torch::torch_isfinite(t)$all()$item()), logical(1)))
  st$run <- function(mode, p, psi = NULL, M = NULL) {
    if (!is.null(st$why)) return(NULL)
    p <- p$detach()
    if (!is.null(psi)) psi <- psi$detach()
    if (is.null(f)) {
      b <- ref(p, psi)
      # 這一點在 R 版也算不出來：不能判斷，下次再試
      if (!is.finite(b)) return(NULL)
      g <- tryCatch({
        g <- torch::with_enable_grad(make(p, psi))
        a <- as.numeric(g("f", p, psi)[[1L]]$item())
        if (!isTRUE(abs(a - b) <= 1e-8 * max(1, abs(b)))) stop(sprintf("value %.10g differs from the R path %.10g", a, b))
        g
      }, error = \(e) conditionMessage(e))
      if (is.character(g)) return(give_up(g))
      f <<- g
      st$engine <- "cpp"
    }
    r <- tryCatch(f(mode, p, psi, M), error = \(e) conditionMessage(e))
    if (is.list(r) && finite(r)) {
      st$misses <- 0L
      return(r)
    }
    # 個別的點失敗（例如找不到眾數）：這一點用 R 版。連續 5 次就不再試
    st$misses <- st$misses + 1L
    if (st$misses >= 5L) return(give_up(if (is.list(r)) "not finite" else r))
    NULL
  }
  st
}
sead_threads <- function() as.integer(getOption("jaba.torch.sead_threads", torch::torch_get_num_threads()))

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
  # 整批節點的步驟建不起來（多個 integrate() 變數、部分已知的 θ 等）：全部單位一塊，逐節點用一般版本
  batched <- !any(vapply(parts, \(b) is.null(b$all) || is.null(b$one), logical(1)))
  if (!batched) parts <- list(list(units = tl(seq_len(api$n_unit)), n = api$n_unit))
  # u：[節點, 單位, 維]，回傳 [單位, 節點]
  at_nodes <- function(steps, u, env, cls = 1L) {
    if (batched) return(api$eval(steps, u, env))
    torch::torch_stack(lapply(seq_len(u$shape[1L]), \(k) api$eval_one(u[k, , , drop = FALSE]$squeeze(1L), env, cls)), dim = 2L)
  }

  # 兩步帶圖 Newton：從眾數出發，H 也帶圖
  # k 步後 embedding 對參數的前 2^k − 1 階導數正確：只要值用 0 步，一階梯度 1 步，Hessian 與外層梯度 2 步
  embed <- function(pt, env, u, k, cls) {
    gh <- function(u) {
      g <- sead_grad(at_nodes(pt$one, u$unsqueeze(1L), env, cls)$sum(), u)[[1L]]
      list(g = g, H = torch::torch_stack(lapply(seq_len(d), \(j) sead_grad(g[, j]$sum(), u)[[1L]]), dim = 3L))
    }
    u <- u$detach()$requires_grad_(TRUE)
    for (i in seq_len(k)) {
      s <- gh(u)
      u <- u - torch::linalg_solve(s$H, s$g$unsqueeze(3L))$squeeze(3L)
    }
    ch <- torch::linalg_cholesky_ex(-gh(u)$H)
    n_bad <- as.integer((ch$info != 0L)$sum()$item())
    if (n_bad > 0L) {
      stop(sprintf(paste0("unit marginal: for %d of %d units the point found is not a maximum of the log joint density ",
        "(flat or with several modes)"), n_bad, u$shape[1L]), call. = FALSE)
    }
    list(u = u, L = ch$L)
  }
  # 一塊單位的 −Σ log 邊際概似
  marg <- function(pt, p_t, u_list = NULL, k = 2L) {
    env <- api$env(p_t, u_list)$env
    ll <- lapply(seq_len(api$n_class), \(cls) marg_class(pt, env, k, cls))
    -(if (length(ll) == 1L) ll[[1L]] else torch::torch_logsumexp(torch::torch_stack(ll, dim = 2L), dim = 2L))$sum()
  }
  # 每個單位在一個類別下的對數積分（沒有混合時只有一類）
  marg_class <- function(pt, env, k, cls) {
    ce <- api$centre(cls)
    e <- list(u = ce$u$index_select(1L, pt$units), L = ce$L$index_select(1L, pt$units))
    if (moving) {
      e <- torch::with_enable_grad(embed(pt, env, e$u, k, cls))
      if (k == 0L) e <- lapply(e, \(t) t$detach())
    }
    delta <- torch::linalg_solve_triangular(e$L$transpose(2L, 3L), api$nodes(pt$units), upper = TRUE)
    lj <- at_nodes(pt$all, e$u$unsqueeze(1L) + delta$permute(c(3L, 1L, 2L)), env, cls)
    logdet <- torch::torch_diagonal(e$L, dim1 = 2L, dim2 = 3L)$log()$sum(dim = 2L)
    torch::torch_logsumexp(lj + api$logw(pt$units), dim = 2L) - logdet
  }
  # 不屬於單位的項（先驗、Jacobian）當成另一塊
  prior <- function(p_t, u_list = NULL, k = 2L) {
    o <- api$env(p_t, u_list)
    -(if (is.null(o$jac)) o$outer else o$outer + o$jac)
  }
  terms <- c(list(prior), lapply(parts, \(pt) \(p_t, u_list = NULL, k = 2L) marg(pt, p_t, u_list, k)))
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

  add_f <- function(p, u_list) as.numeric(torch::with_no_grad(add_up(\(tm) list(tm(p, u_list, 0L))))[[1L]]$item())
  # split_u：把 ψ 向量拆成各變數；只有 θ 層時沒有 ψ
  split_fn <- \(u) NULL
  cpp <- if (moving) {
    sead_cpp(
      make = function(p, psi) {
        chunk <- function(pt) {
          lj <- \(steps) lapply(seq_len(api$n_class), \(cls) \(p, psi, u) at_nodes(steps, u, api$env(p, split_fn(psi))$env, cls))
          list(one = lj(pt$one), all = if (batched) lj(pt$all), nodes = api$nodes(pt$units), logw = api$logw(pt$units))
        }
        lumos::lumos_unit_marginal(lapply(parts, chunk), p, psi, extra = \(p, psi) prior(p, split_fn(psi)), threads = sead_threads(),
          rows = isTRUE(getOption("jaba.torch.sead_rows", TRUE)))
      },
      ref = function(p, psi) {
        recentre(p, split_fn(psi))
        add_f(p, split_fn(psi))
      })
  }
  run <- function(mode, p_t, u_t = NULL, split_u = NULL, M = NULL) {
    if (is.null(cpp)) return(NULL)
    if (!is.null(split_u)) split_fn <<- split_u
    cpp$run(mode, p_t, u_t, M)
  }

  inner <- list(
    costly_H = TRUE,
    needs_centres = \() is.null(api$centre()),
    prep = \(...) TRUE,
    eval = function(p_t, u_t, split_u, need, ul_info = NULL) {
      p <- p_t$detach()
      y <- run(c("f", "fg", "fgh")[need + 1L], p_t, u_t, split_u)
      if (!is.null(y)) {
        return(list(f = y[[1L]], g = if (need >= 1L) y[[2L]], H = if (need >= 2L) ts(0.5) * (y[[3L]] + y[[3L]]$t())))
      }
      recentre(p, split_u(u_t$detach()))
      if (need == 0L) return(list(f = torch::with_no_grad(add_up(\(tm) list(tm(p, split_u(u_t$detach()), 0L))))[[1L]]))
      torch::with_enable_grad({
        r <- add_up(function(tm) {
          u <- u_t$detach()$requires_grad_(TRUE)
          f <- tm(p, split_u(u), if (need < 2L) 1L else 2L)
          g <- sead_grad(f, u, graph = need >= 2L)[[1L]]
          if (need < 2L) return(list(f, g))
          list(f, g, if (g$requires_grad) hess(g, u, FALSE) else torch::torch_zeros(c(u$numel(), u$numel()), dtype = dt64()))
        })
        list(f = r[[1L]], g = r[[2L]], H = if (need >= 2L) ts(0.5) * (r[[3L]] + r[[3L]]$t()))
      })
    },
    tmc = \(p_t, u_t) NULL,
    # 報告用：眾數上的 H 與 ∇ᵤ ½ log|H|，各塊分開算。W = H⁻¹ 固定時 ½ log|H| 的微分是 ½ tr(W dH)，
    # 就是 "outer" 對 ψ 的那一半減掉 f 的梯度。C++ 用不了時回傳 NULL，由呼叫端用原本的算法
    report_terms = function(p_t, u_t, split_u) {
      y <- run("fgh", p_t, u_t, split_u)
      if (is.null(y)) return(NULL)
      H <- ts(0.5) * (y[[3L]] + y[[3L]]$t())
      W <- torch::torch_cholesky_inverse(torch::linalg_cholesky(H))
      d1 <- run("outer", p_t, u_t, split_u, W)
      if (is.null(d1)) return(NULL)
      list(H = H, hld_g = (d1[[2L]] - y[[2L]])$detach())
    }
  )
  # Laplace 目標 f + ½ log|H| 對 φ 的梯度。W = H⁻¹ 固定時 ½ log|H| 的微分是 ½ tr(W dH)，對每塊可加；
  # ψ̂ 隨 φ 移動的部分由隱函數定理一次解完
  outer_grad <- function(p_t, u_t, H, split_u) torch::with_enable_grad({
    L <- torch::linalg_cholesky(H)
    W <- torch::torch_cholesky_inverse(L)
    d1 <- run("outer", p_t, u_t, split_u, W)
    if (!is.null(d1)) {
      v <- torch::torch_cholesky_solve(d1[[2L]]$unsqueeze(2L), L)$squeeze(2L)
      d2 <- run("cross", p_t, u_t, split_u, v)
      if (!is.null(d2)) return(as.numeric((d1[[1L]] - d2[[1L]])$cpu()))
    }
    recentre(p_t, split_u(u_t))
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
  list(inner = inner, outer_grad = outer_grad, recentre = recentre, add_up = add_up, n_parts = length(parts), moving = moving, run = run, d_u = d,
    state = cpp)
}

# 只有 θ 層：同一組塊，直接加總
sead_attach <- function(o) {
  s <- sead_parts(o)
  if (is.null(s)) return(o)
  nm <- names(o$par)
  o$fn <- function(p = o$par) {
    o$env$last.par <- stats::setNames(as.numeric(p), nm)
    p_t <- tt(unname(as.numeric(p)))
    y <- s$run("f", p_t)
    if (!is.null(y)) return(as.numeric(y[[1L]]$item()))
    s$recentre(p_t)
    as.numeric(torch::with_no_grad(s$add_up(\(tm) list(tm(p_t, NULL, 0L))))[[1L]]$item())
  }
  o$gr <- function(p = o$par) {
    torch_state$used <- TRUE
    o$env$last.par <- stats::setNames(as.numeric(p), nm)
    p_t <- tt(unname(as.numeric(p)))
    y <- s$run("gp", p_t)
    if (!is.null(y)) return(as.numeric(y[[1L]]$cpu()))
    s$recentre(p_t)
    as.numeric(torch::with_enable_grad(s$add_up(function(tm) {
      x <- p_t$detach()$requires_grad_(TRUE)
      sead_grad(tm(x, NULL, 1L), x, graph = FALSE)
    }))[[1L]]$cpu())
  }
  o$env$theta_chunked <- TRUE
  o$env$sead_parts <- s$n_parts
  o$env$sead_d_u <- s$d_u
  o$env$sead_moving <- s$moving
  o$env$sead_state <- s$state
  o
}

# 塊對角的 Laplace：只有 1 個節點（零點）的同一件事。fn、gr 換掉，其他欄位（眾數、sd、逐單位對數概似）不變；
# 退回時用原本的 fn、gr
sead_attach_laplace <- function(o) {
  if (is.null(o$unit_api)) return(o)
  nm <- names(o$par)
  fn0 <- o$fn
  gr0 <- o$gr
  cpp <- sead_cpp(
    make = function(p, psi) {
      api <- o$unit_api()
      lumos::lumos_unit_marginal(
        list(list(one = \(p, psi, u) api$eval_one(p, u)$unsqueeze(2L), logw = api$logw$unsqueeze(2L),
          nodes = torch::torch_zeros(c(api$n_unit, api$d_u, 1L), dtype = dt64()))),
        p, extra = \(p, psi) api$outer(p))
    },
    ref = \(p, psi) as.numeric(fn0(as.numeric(p$cpu()))))
  via <- function(mode, p) {
    p <- as.numeric(p)
    y <- cpp$run(mode, tt(unname(p)))
    if (!is.null(y)) o$env$last.par <- stats::setNames(p, nm)
    y
  }
  o$fn <- function(p = o$par) {
    y <- via("f", p)
    if (is.null(y)) fn0(p) else as.numeric(y[[1L]]$item())
  }
  o$gr <- function(p = o$par) {
    y <- via("gp", p)
    if (is.null(y)) return(gr0(p))
    torch_state$used <- TRUE
    as.numeric(y[[1L]]$cpu())
  }
  o$env$sead_state <- cpp
  o
}
