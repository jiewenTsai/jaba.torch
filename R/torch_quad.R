onestep_on <- function() isTRUE(getOption("jaba.torch.theta_onestep", FALSE))

# θ 層重要性抽樣的點數（TD191、design.md §5.1）。回傳 K 或 NULL（用 GH）。
# "is" = 以 Laplace 近似為提議的重要性抽樣，目標是 K 點的 IWAE bound；點由隨機化 Sobol 序列（RQMC）產生（TD207 改名，原 "rqmc"）
# options(jaba.torch.theta_rule = "auto" | "gh" | "is")，預設 auto（TE179、TE183，使用者 2026-12-17 同意）。auto：d = 5、6 且沒給點數用 RQMC，
# d > 6 沒有驗證過，照舊停下來報錯（整條向量讀法會把所有元素併成一個單位），要用就明講 "is"。
# K = 2^ceil(log2(10 √N))，限在 [256, 4096]（命題 7：K ≫ √N）。d ≥ 5 時給的點數 ≥ 32 當總點數 K，< 32 仍當每維 GH 點數
theta_is_K <- function(d, n_unit, points, adaptive, explicit_grid) {
  if (explicit_grid || !isTRUE(adaptive)) return(NULL)
  rule <- getOption("jaba.torch.theta_rule", "auto")
  if (!rule %in% c("auto", "gh", "is")) {
    stop(sprintf('options(jaba.torch.theta_rule = "%s"): use "auto", "gh" or "is"', rule), call. = FALSE)
  }
  if (identical(rule, "gh")) return(NULL)
  auto_K <- as.integer(min(4096, max(256, 2^ceiling(log2(10 * sqrt(n_unit))))))
  given_K <- !is.null(points) && points >= 32
  if (identical(rule, "is") && !is.null(points) && !given_K) {
    stop(sprintf('options(jaba.torch.theta_rule = "is") needs at least 32 points per unit in total, not %g', points), call. = FALSE)
  }
  if (identical(rule, "is")) return(if (given_K) as.integer(2L * ceiling(points / 2)) else auto_K)
  if (d < 5L || d > 6L) return(NULL)
  if (is.null(points)) return(auto_K)
  if (given_K) as.integer(2L * ceiling(points / 2)) else NULL
}

# 每單位的 RQMC 節點：K/2 點 Owen 打亂 Sobol（d + 1 維，最後一維給 t6 的半徑），每單位一組 XOR digital shift，
# 再取 ±z（對稱）。回傳 Z：陣列 (n_unit, K, d)；logw：矩陣 (n_unit, K) = −log K − log t6(z)
theta_is_nodes <- function(K, d, n_unit, seed = 20261217L, nu = 6) {
  H <- K %/% 2L
  U0 <- lumos::lumos_sobol(H, d + 1L, seed = seed)
  bits <- 2^31
  Ui <- matrix(as.integer(floor(U0 * bits)), H)
  old_seed <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
  on.exit(if (is.null(old_seed)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", old_seed, envir = globalenv()))
  set.seed(seed + 1L)
  sh <- matrix(sample.int(.Machine$integer.max, n_unit * (d + 1L), replace = TRUE), n_unit)
  U <- array(0, c(n_unit, H, d + 1L))
  for (j in seq_len(d + 1L)) {
    U[, , j] <- matrix((bitwXor(rep(Ui[, j], each = n_unit), rep(sh[, j], times = H)) + 0.5) / bits, n_unit)
  }
  zt <- stats::qnorm(U[, , seq_len(d), drop = FALSE])
  rad <- sqrt(nu / stats::qchisq(U[, , d + 1L], nu))
  Zh <- zt * array(rad, c(n_unit, H, d))
  Z <- array(0, c(n_unit, K, d))
  Z[, seq_len(H), ] <- Zh
  Z[, H + seq_len(H), ] <- -Zh
  q2 <- rowSums(Zh^2, dims = 2L)
  q2 <- cbind(q2, q2)
  lt <- lgamma(0.5 * (nu + d)) - lgamma(0.5 * nu) - 0.5 * d * log(nu * pi) - 0.5 * (nu + d) * log1p(q2 / nu)
  list(Z = Z, logw = -log(K) - lt)
}

# 每列在「節點 × 單位」攤平後的位置，第一次用到才建
node_unit_idx <- function(ru, Q_chunk, n_unit) {
  force(ru)
  force(Q_chunk)
  force(n_unit)
  t <- NULL
  function() {
    if (is.null(t)) t <<- tl(rep(ru, times = Q_chunk) + rep((seq_len(Q_chunk) - 1L) * n_unit, each = length(ru)))
    t
  }
}

# C++ 核心能算的概似。每筆作答拆成一或多個線性預測子（theta_row_capture()），核心把同一組的預測子做 softmax
theta_row_dists <- c("dbern_logit", "dordlogit", "dordlogit_cols", "dpcm", "dpcm_cols", "dtppcm", "dtppcm_cols",
  "dcatlogit", "dcatlogit_cols")

# 把上面這些密度函數換成「只記下線性預測子」的版本。cap$rows 每個步驟一項：
#   eta：預測子；obs：每個預測子屬於第幾筆作答；y：0/1；grp：作答編號（同號的做一次 softmax，參照類別是 0）；
#   extra：不含 θ 的對數概似加項（純量）
# 二元：一筆一個。多類別：類別 2..C 各一個，z_c − z_1。
# 序位 logit：log{σ(a) − σ(b)} = log σ(a) + log σ(−b) + log(1 − e^{b − a})，a = eta − c_{y−1}、b = eta − c_y；
#   a − b = c_y − c_{y−1} 不含 θ，所以一筆作答是至多兩筆虛擬的二元作答（y = 1 與 y = 0）加上 extra
# cache 依步驟存只跟資料有關的索引
theta_row_capture <- function(dists, cap, cache) {
  add <- function(...) {
    cap$rows[[length(cap$rows) + 1L]] <- list(...)
    torch::torch_zeros(cap$n, dtype = dt64())
  }
  bad <- function() add(eta = NULL)
  full <- function(v) {
    v <- (if (is_t(v)) v else tt(v))$reshape(c(-1L))
    if (v$numel() == 1L && cap$n > 1L) v$expand(cap$n) else v
  }
  x_int <- function(x) as.integer(as.numeric(if (is_t(x)) x$detach()$cpu() else x))
  multi <- function(x, z) {
    n <- cap$n
    z <- lapply(z, full)
    if (length(z) < 2L || any(vapply(z, \(v) v$numel(), numeric(1)) != n)) return(bad())
    G <- length(z) - 1L
    if (is.null(cache[[cap$id]])) {
      xi <- rep_len(x_int(x), n)
      cache[[cap$id]] <- list(obs = rep(seq_len(n), G), grp = rep(seq_len(n), G), y = as.numeric(rep(xi, G) == rep(seq_len(G) + 1L, each = n)))
    }
    cc <- cache[[cap$id]]
    add(eta = torch::torch_cat(lapply(z[-1L], \(v) v - z[[1L]])), obs = cc$obs, grp = cc$grp, y = cc$y)
  }
  ordered <- function(x, eta, cuts) {
    n <- cap$n
    et <- full(eta)
    H <- length(cuts)
    cu <- lapply(cuts, full)
    if (et$numel() != n || any(vapply(cu, \(v) v$numel(), numeric(1)) != n)) return(bad())
    if (is.null(cache[[cap$id]])) {
      xi <- rep_len(x_int(x), n)
      i1 <- which(xi > 1L)
      i2 <- which(xi <= H)
      mid <- which(xi > 1L & xi <= H)
      at <- \(i, k) if (length(i) > 0L) tl((k - 1L) * n + i)   # cu 依序接起來後的位置
      cache[[cap$id]] <- list(i1 = if (length(i1) > 0L) tl(i1), i2 = if (length(i2) > 0L) tl(i2),
        c1 = at(i1, xi[i1] - 1L), c2 = at(i2, xi[i2]), m1 = at(mid, xi[mid] - 1L), m2 = at(mid, xi[mid]),
        obs = c(i1, i2), y = rep(c(1, 0), c(length(i1), length(i2))), grp = seq_len(length(i1) + length(i2)))
    }
    cc <- cache[[cap$id]]
    cv <- torch::torch_cat(cu)
    parts <- list(
      if (!is.null(cc$i1)) et$index_select(1L, cc$i1) - cv$index_select(1L, cc$c1),
      if (!is.null(cc$i2)) et$index_select(1L, cc$i2) - cv$index_select(1L, cc$c2)
    )
    extra <- NULL
    if (!is.null(cc$m1)) {
      dif <- cv$index_select(1L, cc$m1) - cv$index_select(1L, cc$m2)
      ok <- dif < ts(0)
      extra <- torch::torch_sum(torch::torch_where(ok, lumos::td_log1mexp(torch::torch_where(ok, dif, ts(-1))), ts(-Inf)))
    }
    add(eta = torch::torch_cat(Filter(Negate(is.null), parts)), obs = cc$obs, grp = cc$grp, y = cc$y, extra = extra)
  }
  pcm <- function(x, eta, discs, cuts) {
    et <- full(eta)
    z <- list(et * ts(0))
    for (k in seq_along(cuts)) z[[k + 1L]] <- z[[k]] + full(discs[[k]]) * (et - full(cuts[[k]]))
    multi(x, z)
  }
  dists$dbern_logit <- function(x, size = 1, eta) {
    if (!identical(as.numeric(if (is_t(size)) size$detach()$cpu() else size), 1)) return(bad())
    et <- full(eta)
    if (et$numel() != cap$n) return(bad())
    if (is.null(cache[[cap$id]])) cache[[cap$id]] <- list(y = rep_len(as.numeric(if (is_t(x)) x$detach()$cpu() else x), cap$n))
    add(eta = et, obs = seq_len(cap$n), grp = seq_len(cap$n), y = cache[[cap$id]]$y)
  }
  dists$dordlogit <- function(x, eta, cut) ordered(x, eta, t_cols(cut))
  dists$dordlogit_cols <- function(x, eta, ...) ordered(x, eta, list(...))
  dists$dpcm <- function(x, eta, cut, disc) {
    cuts <- t_cols(cut)
    pcm(x, eta, rep(list(disc), length(cuts)), cuts)
  }
  dists$dpcm_cols <- function(x, eta, disc, ...) pcm(x, eta, rep(list(disc), ...length()), list(...))
  dists$dtppcm <- function(x, eta, cut, disc) pcm(x, eta, t_cols(disc), t_cols(cut))
  dists$dtppcm_cols <- function(x, eta, ...) {
    a <- list(...)
    h <- length(a) / 2
    pcm(x, eta, a[h + seq_len(h)], a[seq_len(h)])
  }
  dists$dcatlogit <- function(x, z) multi(x, t_cols(z))
  dists$dcatlogit_cols <- function(x, ...) multi(x, list(...))
  dists
}

# 把 1..Q 平均切成每塊約 size 個（大小最多差 1）。size > 1 時不留只有 1 個的塊：有這種塊時整批計算會被關掉
even_chunks <- function(Q, size) {
  n <- ceiling(Q / size)
  if (size > 1L) n <- min(n, max(1, Q %/% 2))
  unname(split(seq_len(Q), ((seq_len(Q) - 1) * n) %/% Q))
}

# M2: 純 torch 批次求積引擎（|> integrate() / |> quadrature() / |> grid()，含混合 enumerate() + integrate()）
# 直接建構在 M0 torch_program 之上，完全不經過 RTMB。

#' Build a pure-torch quadrature objective {par, fn, gr, he, report, scores, env}
#' @noRd
torch_quad_obj <- function(prog, points = NULL, adaptive = TRUE, he_mode = "auto",
                           he_max_d = 30L, allow_random = FALSE) {
  ir <- prog$meta$ir
  sr_vars <- ir$layer$vars$sr
  mz <- ir$layer$mz
  if (length(sr_vars) == 0L) {
    stop("torch_quad_obj: the model has no `sr` (|> integrate() / |> quadrature()) variable", call. = FALSE)
  }
  if (!allow_random && length(ir$layer$vars$random) > 0L) {
    stop("torch_quad_obj: combined |> laplace() + |> integrate() is not routed here yet", call. = FALSE)
  }

  uc <- prog$meta$unit_cache %||% new.env(parent = emptyenv())
  if (is.null(uc$ul)) uc$ul <- unit_labels(ir, sr_vars, if (!is.null(mz)) mz$z else character(), ir$layer$idx[sr_vars])
  ul <- uc$ul
  n_unit <- ul$n_unit
  sr_elem_counts <- tabulate(ul$elem_unit, nbins = n_unit)
  if (length(unique(sr_elem_counts)) != 1L) {
    stop("torch_quad_obj: all units must have the same latent dimension", call. = FALSE)
  }
  d_u <- as.integer(sr_elem_counts[1L])
  rq_K <- theta_is_K(d_u, n_unit, points %||% prog$meta$sr_adaptive, adaptive, !is.null(prog$meta$sr_grid))
  if (d_u > 6L && is.null(rq_K)) {
    stop(sprintf(paste0("torch_quad_obj: an integrate() unit has %d latent elements, but quadrature supports at most 6. ",
      "A whole-vector read such as sum(u) or mean(u) joins all elements into one unit; for higher dimensions use ",
      "jaba_gva() or |> laplace()"), d_u), call. = FALSE)
  }
  sr_v <- sr_vars[1L]
  sr_dims <- ir$vars[[sr_v]]$dims %||% length(ir$values[[sr_v]])
  # 快速路徑把唯一的 sr 變數當成 (n_unit, d_u) 的矩陣（單位是第一個索引）。z[k, g] 這種單位在第二個索引的
  # 寫法不符合，要走一般路徑（照 unit_labels 的元素順序重排），不然會悄悄算錯（第八輪）
  sr_unit_first <- d_u == 1L || (length(sr_dims) == 2L && sr_dims[1L] == n_unit &&
    identical(as.integer(ul$elem_unit), rep(seq_len(n_unit), d_u)))

  # 整理所有 sr 變數的扁平化配置與散射資訊（支援多 sr 變數與高維矩陣）
  sr_specs <- list()
  off_sr <- 0L
  for (v in sr_vars) {
    idx_v <- as.integer(ir$layer$idx[[v]])
    n_v <- length(idx_v)
    val0 <- as.numeric(ir$values[[v]])
    n_tot <- length(val0)
    dims_v <- ir$vars[[v]]$dims %||% n_tot
    sl_pos <- off_sr + seq_len(n_v)
    rem <- setdiff(seq_len(n_tot), idx_v)
    sr_specs[[v]] <- list(
      n_v = n_v,
      n_tot = n_tot,
      dims = dims_v,
      idx_v = idx_v,
      sl_pos_t = tl(sl_pos),
      full = (n_v == n_tot && identical(idx_v, seq_len(n_tot))),
      rem = rem,
      rem_t = if (length(rem) > 0L) tt(val0[rem]) else NULL,
      ord_t = if (length(rem) > 0L) tl(order(c(idx_v, rem))) else NULL
    )
    off_sr <- off_sr + n_v
  }
  K_sr <- off_sr
  perm_sr <- order(ul$elem_unit)
  inv_perm_sr_t <- if (!identical(perm_sr, seq_len(K_sr))) tl(order(perm_sr)) else NULL

  split_sr_u <- function(u_flat) {
    if (!is.null(inv_perm_sr_t)) u_flat <- u_flat$index_select(1L, inv_perm_sr_t)
    out <- vector("list", length(sr_vars))
    names(out) <- sr_vars
    for (v in sr_vars) {
      sp <- sr_specs[[v]]
      u_v <- if (length(sr_vars) == 1L && sp$full) u_flat else u_flat$index_select(1L, sp$sl_pos_t)
      if (!sp$full) {
        if (length(sp$rem) > 0L) {
          u_v <- torch::torch_cat(list(u_v, sp$rem_t), dim = 1L)$index_select(1L, sp$ord_t)
        } else {
          u_v <- u_v$index_select(1L, tl(order(sp$idx_v)))
        }
      }
      out[[v]] <- u_v
    }
    out
  }

  sr_grid_spec <- prog$meta$sr_grid
  has_explicit_grid <- !is.null(sr_grid_spec)
  if (has_explicit_grid) {
    adaptive <- FALSE
    grid_1d_of <- function(ax) {
      raw_g <- if (is.list(sr_grid_spec)) {
        if (length(sr_vars) >= ax && sr_vars[ax] %in% names(sr_grid_spec)) {
          sr_grid_spec[[sr_vars[ax]]]
        } else {
          sr_grid_spec[[min(ax, length(sr_grid_spec))]]
        }
      } else {
        sr_grid_spec
      }
      nd <- sort(unique(as.numeric(raw_g)))
      if (length(nd) == 0L || any(!is.finite(nd))) {
        stop("torch_quad_obj: `grid(nodes = ...)` must contain finite numeric nodes", call. = FALSE)
      }
      wt <- if (length(nd) == 1L) {
        1.0
      } else {
        df <- diff(nd)
        c(df[1L], 0.5 * (df[-length(df)] + df[-1L]), df[length(df)])
      }
      list(nodes = nd, weights = wt)
    }
    g_axes <- lapply(seq_len(d_u), grid_1d_of)
    if (d_u == 1L) {
      Z <- matrix(g_axes[[1L]]$nodes, ncol = 1L)
      w_prod <- g_axes[[1L]]$weights
    } else {
      g_idx <- do.call(expand.grid, lapply(g_axes, \(ga) seq_along(ga$nodes)))
      Z <- do.call(cbind, lapply(seq_len(d_u), \(j) g_axes[[j]]$nodes[g_idx[[j]]]))
      w_prod <- Reduce(`*`, lapply(seq_len(d_u), \(j) g_axes[[j]]$weights[g_idx[[j]]]))
    }
    Q <- nrow(Z)
    log_w_raw <- log(w_prod)
    quad_rule <- "grid"
  } else {
    # 沒給點數時一律用乘積 Gauss-Hermite，每維 default_quad_points(d_u) 點（3 維 7 點，和 frontend 與文件一致）。
    # 以前 3 到 6 維預設走 Stroud 7 次規則（3 維只有 27 點），最佳化器會利用它的求積誤差：
    # 探測 D 格 d = 3 的 a 跑到 3.3e4，nll 比真值低 561，收斂碼 0（2026-12-13）
    points_arg <- points
    if (is.null(points)) {
      points <- prog$meta$sr_adaptive %||% default_quad_points(d_u)
    }
    if (!is.null(rq_K)) points <- 2L
    gh <- gh_rule(points)
    if (d_u == 1L) {
      Z <- matrix(gh$nodes, ncol = 1L)
      w_prod <- gh$weights
    } else {
      g_idx <- do.call(expand.grid, rep(list(seq_along(gh$nodes)), d_u))
      Z <- do.call(cbind, lapply(seq_len(d_u), \(j) gh$nodes[g_idx[[j]]]))
      w_prod <- Reduce(`*`, lapply(seq_len(d_u), \(j) gh$weights[g_idx[[j]]]))
    }
    Q <- nrow(Z)
    log_w_raw <- log(w_prod) - rowSums(stats::dnorm(Z, log = TRUE))
    quad_rule <- "product"
    # 只給測試用：重現 2026-12-13 以前 3 到 6 維的預設（Stroud 7 次規則，3 維 27 點），檢查鑑別度的盒限制擋得住壞解
    if (isTRUE(getOption("jaba.torch.test_stroud7")) && d_u %in% 3:6 && is.null(points_arg) && is.null(prog$meta$sr_adaptive)) {
      st7 <- stroud7_rule(d_u)
      Z <- st7$x
      Q <- nrow(Z)
      log_w_raw <- log(st7$w) - rowSums(stats::dnorm(Z, log = TRUE))
      quad_rule <- "stroud7"
    }
  }
  log_w_t <- tt(log_w_raw)
  Z_t <- tt(as.numeric(t(Z)))$view(c(Q, d_u))
  # A2（TD191、TE170）：每單位 RQMC，t6 提議（尺度 1），Owen 打亂 Sobol 基底 + 每單位 XOR digital shift，對稱。
  # 權重 = 1/K ÷ t6 密度；中心與尺度照 AGHQ（û、L_H），所以 lw 再加 log_scale。節點建模時固定，目標確定
  Zu_t <- NULL
  logw_u_t <- NULL
  if (!is.null(rq_K)) {
    rq <- theta_is_nodes(rq_K, d_u, n_unit, seed = getOption("jaba.torch.is_seed", 20261217L))
    Q <- rq_K
    Zu_t <- tt(as.numeric(rq$Z))$view(c(d_u, Q, n_unit))$permute(c(3L, 2L, 1L))$contiguous()
    logw_u_t <- tt(as.numeric(rq$logw))$view(c(Q, n_unit))$t()$contiguous()
    Z_t <- Zu_t[1L, , ]$reshape(c(Q, d_u))
    log_w_t <- logw_u_t[1L, ]
    quad_rule <- "is"
    points <- rq_K
  }

  row_in_obj <- ir$layer$row_in_obj
  need_det <- ir$layer$need_det
  static_env <- prog$meta$static_env
  static_parent <- prog$meta$static_parent %||% list2env(static_env, parent = prog$meta$math_env %||% torch_prog_math_env())
  dists <- prog$meta$dists %||% make_t_dist(list(n_x = 0L, xcache = list()))

  # 從 sr_vars 列沿計算圖向下傳播 row_unit（每列對應哪一個 latent unit）
  if (is.null(uc$ru_init)) uc$ru_init <- ir_lat_row_units(ir, sr_vars, ul)
  ru_init <- uc$ru_init
  sr_rows <- ru_init$lat_rows
  row_unit <- ru_init$row_unit
  child <- ir_adjacency(ir, "down")
  frontier <- sr_rows
  while (length(frontier) > 0L) {
    to <- unlist(child[frontier], use.names = FALSE)
    from <- rep(frontier, lengths(child[frontier]))
    new <- is.na(row_unit[to])
    if (any(new)) {
      row_unit[to[new]] <- row_unit[from[new]]
      frontier <- unique(to[new])
    } else {
      frontier <- integer(0)
    }
  }

  in_sr <- !is.na(row_unit)
  if (!is.null(mz)) in_sr <- in_sr | !is.na(mz$label)
  need_det_sr <- need_det | in_sr

  sr_decls <- unique(ir$row_decl[in_sr])
  block_k <- ir$order[ir$order %in% sr_decls]
  if (!is.null(mz)) block_k <- setdiff(block_k, mz$z_decl)

  outer_steps <- outer_prog_steps(ir, block_k, in_sr, skip = if (!is.null(mz)) mz$z_decl else integer(0))

  block_steps <- Filter(Negate(is.null), lapply(block_k, \(k) {
    dk <- ir$decls[[k]]
    in_sr_k <- unit_obj_rows(ir, dk, in_sr, sr_rows)
    sp <- torch_prog_compile_decl(dk, ir, k, in_sr_k, need_det_sr)
    if (is.null(sp)) return(NULL)
    if (sp$type %in% c("stoch", "censor")) {
      rows_k <- ir_decl_rows(ir, k)
      active_k <- which(in_sr_k[rows_k])
      ru <- row_unit[rows_k[active_k]]
      u_map <- if (!is.null(mz)) ifelse(!is.na(ru), ru, mz$label[rows_k[active_k]]) else ru
      sp$u_idx_t <- tl(u_map)
    }
    sp
  }))

  # 若為混合模式（enumerate + integrate），預建離散狀態
  if (!is.null(mz)) {
    z_step <- torch_prog_compile_decl(ir$decls[[mz$z_decl]], ir, mz$z_decl, in_sr, need_det_sr)
    z_rows_active <- ir_decl_rows(ir, mz$z_decl)[which(in_sr[ir_decl_rows(ir, mz$z_decl)])]
    z_u_idx_t <- tl(mz$label[z_rows_active])
    n_class <- mz$n_class
    state_z <- if (isTRUE(mz$multi)) {
      n_attr <- ncol(mz$state_tab)
      lapply(seq_len(n_class), \(c) {
        mat_c <- matrix(rep(mz$state_tab[c, ], each = n_unit), nrow = n_unit, ncol = n_attr)
        jtp_arr(tt(as.numeric(mat_c)), c(n_unit, n_attr))
      })
    } else {
      lapply(seq_len(n_class), \(c) jtp_arr(tl(rep(as.integer(c), n_unit)), n_unit))
    }
  }

  # 編譯期偵測：單一分組 sr 變數（支援 1D 與多維 d_u >= 2，並自動做 Q-chunking 控制記憶體）
  # units：只取這些單位（遞增），等於拿一批人的小資料建同一組步驟（通用 AD 路徑沿單位切塊用，torch_sead.R）。
  # 資料向量取對應的列，單位索引重新編號成 1..length(units)
  build_quad_q_batch <- function(Q_chunk, ks = block_k, steps_k = block_steps, units = NULL) {
    n_c <- if (is.null(units)) n_unit else length(units)
    if (length(sr_vars) != 1L || !isTRUE(sr_specs[[sr_v]]$full) || !sr_unit_first || !is.null(mz) ||
        (Q_chunk <= 1L && is.null(units)) || length(steps_k) == 0L) return(NULL)
    if (any(vapply(steps_k, \(sp) identical(sp$type, "censor"), logical(1)))) return(NULL)
    grids <- lapply(ks, \(k) ir$decls[[k]]$grid)
    # 獨立先驗 theta ~ normal(0, 1, dim = c(N, D)) 是兩個索引的格子 theta[i, j]。左邊正好是求積變數、引數不含單位索引時
    # 也能整批算（單位索引照格點平移）。以前一律退回逐節點直譯：3 維 10 點以下也要跑 R 迴圈 343 次
    is_sr_mat <- vapply(ks, \(k) {
      d <- ir$decls[[k]]
      cn <- colnames(d$grid)
      # d_u > 1：每個 (i, j) 自成 1 維單位時（簡單結構），u 的第一軸不是單位，不能這樣平移
      d_u > 1L && identical(d$type, "stoch") && identical(d$target, sr_v) && length(cn) == 2L && !isTRUE(d$truncated) &&
        is.call(d$lhs) && length(d$lhs) == 4L && identical(as.character(d$lhs)[-1L], c(sr_v, cn)) &&
        !any(c(cn[1L], sr_v) %in% unlist(lapply(ir_dist_args(d), all.vars))) && all(d$grid[, 1L] %in% seq_len(n_unit))
    }, logical(1))
    if (any(vapply(grids, ncol, integer(1)) != 1L & !is_sr_mat)) return(NULL)
    if (all(is_sr_mat) && identical(ks, block_k)) return(NULL)
    n_rows_k <- vapply(ks[!is_sr_mat], \(k) ir$decls[[k]]$n_rows, integer(1))

    for (k in ks) {
      if (sum(in_sr[ir_decl_rows(ir, k)]) != ir$decls[[k]]$n_rows) return(NULL)
    }
    other_n <- setdiff(unique(n_rows_k), n_unit)
    if (length(other_n) > 1L) return(NULL)
    n_obs <- if (length(other_n) == 1L) other_n[1L] else n_unit

    # 各宣告留下的列；同長度的宣告要有相同的「列 → 單位」，資料向量才能用同一組列去取
    sel_k <- NULL
    sel_len <- list()
    if (!is.null(units)) {
      ru_k <- lapply(ks, \(k) row_unit[ir_decl_rows(ir, k)])
      sel_k <- lapply(ru_k, \(r) which(r %in% units))
      for (i in which(!is_sr_mat)) {
        key <- as.character(length(ru_k[[i]]))
        if (length(ru_k[[i]]) == n_unit && !identical(as.integer(ru_k[[i]]), seq_len(n_unit))) return(NULL)
        if (!is.null(sel_len[[key]]) && !identical(sel_len[[key]], sel_k[[i]])) return(NULL)
        sel_len[[key]] <- sel_k[[i]]
      }
      sel_len[[as.character(n_unit)]] <- as.integer(units)
    }

    collect_syms <- function(e) {
      if (is.symbol(e)) return(as.character(e))
      if (!is.call(e)) return(character(0))
      unlist(lapply(as.list(e)[-1L], collect_syms), use.names = FALSE)
    }
    find_lat_row_idx_syms <- function(e, target) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L && identical(e[[2L]], as.name(target))) {
        out <- c(out, collect_syms(e[[3L]]))
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_lat_row_idx_syms(a, target))
      out
    }
    find_any_idx_syms <- function(e) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L) {
        for (a in as.list(e)[-(1:2)]) out <- c(out, collect_syms(a))
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_any_idx_syms(a))
      out
    }

    determ_targets <- vapply(ks, \(k) {
      d <- ir$decls[[k]]
      if (identical(d$type, "determ")) d$target else NA_character_
    }, character(1))
    determ_targets <- determ_targets[!is.na(determ_targets)]
    grid_cols <- unique(unlist(lapply(grids, colnames)))

    all_syms <- unique(unlist(lapply(ks, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, collect_syms), use.names = FALSE)
    }), use.names = FALSE))
    ext_syms <- setdiff(all_syms, c(grid_cols, sr_v, determ_targets))

    # 由求積變數算出來的決定性變數（非中心化 u[g] <- sig * z[g]）：它在每個格點的值排成 Q_chunk 個長度 n_rows 的區塊，
    # 別的式子用外部索引（y ~ normal(b + u[g[i]], s) 的 g）去讀它時，索引也要依格點平移。以前沒有平移，
    # 每個格點都讀到第一個格點的 u，-logLik 錯（常態隨機截距 G = 20：1161.55，正確 956.16；2026-12-13 第六輪）
    sr_derived <- sr_v
    repeat {
      add <- unique(unlist(lapply(ks, \(k) {
        d <- ir$decls[[k]]
        if (identical(d$type, "determ") && any(all.vars(d$rhs) %in% sr_derived)) d$target else NULL
      })))
      add <- setdiff(add, sr_derived)
      if (length(add) == 0L) break
      sr_derived <- c(sr_derived, add)
    }
    sr_derived_det <- setdiff(sr_derived, sr_v)
    lat_targets <- sr_v
    for (tg in sr_derived_det) {
      k_tg <- ks[vapply(ks, \(k) identical(ir$decls[[k]]$target, tg), logical(1))]
      ext_idx <- setdiff(unique(unlist(lapply(ks, \(k) {
        d <- ir$decls[[k]]
        exprs <- if (d$type == "determ") list(d$rhs) else ir_dist_args(d)
        unlist(lapply(exprs, \(ex) find_lat_row_idx_syms(ex, tg)), use.names = FALSE)
      }), use.names = FALSE)), grid_cols)
      if (length(ext_idx) == 0L) next
      # 只有一個式子定義、每個單位一列（區塊長度 n_unit）時才能照單位平移；其他情形走一般路徑
      if (length(k_tg) != 1L || ir$decls[[k_tg]]$n_rows != n_unit) return(NULL)
      lat_targets <- c(lat_targets, tg)
    }
    sr_idx_syms <- setdiff(unique(unlist(lapply(ks, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else ir_dist_args(d)
      unlist(lapply(exprs, \(ex) unlist(lapply(lat_targets, \(tg) find_lat_row_idx_syms(ex, tg)), use.names = FALSE)), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    any_idx_syms <- setdiff(unique(unlist(lapply(ks, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, find_any_idx_syms), use.names = FALSE)
    }), use.names = FALSE)), grid_cols)

    find_nonsr_idx_syms <- function(e) {
      if (!is.call(e)) return(character(0))
      out <- character(0)
      if (identical(e[[1L]], as.name("[")) && length(e) >= 3L && !(as.character(e[[2L]]) %in% lat_targets)) {
        for (a in as.list(e)[-(1:2)]) out <- c(out, collect_syms(a))
      }
      for (a in as.list(e)[-1L]) out <- c(out, find_nonsr_idx_syms(a))
      out
    }
    nonsr_idx_syms <- unique(unlist(lapply(ks, \(k) {
      d <- ir$decls[[k]]
      exprs <- if (d$type == "determ") list(d$rhs) else c(list(d$lhs), ir_dist_args(d))
      unlist(lapply(exprs, find_nonsr_idx_syms), use.names = FALSE)
    }), use.names = FALSE))

    # 複製到每個節點的索引與資料很大（列 × 節點），所以第一次被讀到才建（promise）。列的部分交給 C++ 核心時
    # 用不到它們：5 維、N 1000、512 點每個物件省約 1 GB（TE190）
    q_parent <- new.env(parent = static_parent)
    lazy_rep <- function(nm, val, shift = FALSE, index = FALSE) {
      if (!is.null(units)) {
        val <- val[sel_len[[as.character(length(val))]]]
        if (shift) val <- match(val, units)
      }
      force(val)
      len_v <- length(val)
      delayedAssign(nm, {
        v <- rep(if (index) as.integer(val) else as.numeric(val), times = Q_chunk)
        if (shift) v <- v + rep((seq_len(Q_chunk) - 1L) * n_c, each = len_v)
        if (index) jtp_arr(tt(as.numeric(v)), Q_chunk * len_v, t_long = tl(v)) else jtp_arr(tt(v), Q_chunk * len_v)
      }, assign.env = q_parent)
    }
    for (nm in ext_syms) {
      is_param <- nm %in% names(ir$vars) && !isTRUE(ir$vars[[nm]]$data)
      if (is_param) {
        dm <- ir$vars[[nm]]$dims %||% length(ir$values[[nm]])
        if (length(ir$values[[nm]]) != 1L && (dm[1L] %in% c(n_unit, n_obs))) return(NULL)
        next
      }
      val <- if (nm %in% names(ir$inputs)) ir$inputs[[nm]] else if (nm %in% names(ir$vars)) ir$values[[nm]] else NULL
      if (is.null(val)) next
      if (!is.null(dim(val))) {
        if (dim(val)[1L] %in% c(n_unit, n_obs) && n_unit != 1L) return(NULL)
        next
      }
      len_v <- length(val)
      if (!len_v %in% c(n_unit, n_obs)) next
      # 求積變數的單位索引要依格點平移，不論長度是 n_obs 或 n_unit。以前只平移長度 n_obs 的索引，
      # 每人一列的結果（z ~ normal(b0 + b1 * theta[pid], s)）全部讀到第一個格點，-logLik 錯而且沒有警告（2026-12-13 探測 F 格）。
      # 同一個索引也拿去索引別的變數時無法同時平移，改走一般路徑
      if (nm %in% sr_idx_syms) {
        if (nm %in% nonsr_idx_syms) return(NULL)
        # 平移的前提：索引值就是單位在 u_all 裡的位置（元素 i 屬於單位 i）。只平移 sr 變數第一個索引位置的符號
        stopifnot(all(val >= 1 & val <= n_unit), all(ul$elem_unit[as.integer(val)] == as.integer(val)))
        lazy_rep(nm, val, shift = TRUE, index = TRUE)
      } else if (nm %in% any_idx_syms) {
        lazy_rep(nm, val, index = TRUE)
      } else {
        lazy_rep(nm, val)
      }
    }

    const_env <- list2env(ir$inputs, parent = baseenv())
    q_steps <- list()
    for (i in seq_along(ks)) {
      k <- ks[i]
      d <- ir$decls[[k]]
      n_rows_i <- if (is.null(units)) d$n_rows else length(sel_k[[i]])
      n_q_rows <- Q_chunk * n_rows_i
      grid_i <- d$grid
      if (!is.null(units)) grid_i <- grid_i[sel_k[[i]], , drop = FALSE]
      g1 <- if (is.null(units)) as.integer(grid_i[, 1L]) else match(grid_i[, 1L], units)
      sub_q <- if (is_sr_mat[i]) {
        stats::setNames(list(
          rep(g1, times = Q_chunk) + rep((seq_len(Q_chunk) - 1L) * n_c, each = n_rows_i),
          rep(as.integer(grid_i[, 2L]), times = Q_chunk)
        ), colnames(d$grid))
      } else {
        stats::setNames(list(seq_len(n_q_rows)), colnames(d$grid)[1L])
      }
      vec_q <- function(e, is_lhs = FALSE) {
        if (is.name(e)) {
          nm <- as.character(e)
          if (nm %in% names(sub_q)) return(sub_q[[nm]])
          if (!is_lhs && n_q_rows > 1L && nm %in% names(ir$vars)) {
            vd <- ir$vars[[nm]]$dims
            if (length(vd) == 1L && vd[1L] > 1L && nm != sr_v) return(call("jtp_rowvec", e, n_q_rows))
          }
          return(e)
        }
        if (!is.call(e)) return(e)
        if (identical(e[[1L]], as.name("["))) {
          var <- e[[2L]]
          raw_idx <- as.list(e)[-(1:2)]
          loop_axes <- vapply(raw_idx, \(ix) {
            !(is.symbol(ix) && !nzchar(as.character(ix))) && any(all.vars(ix) %in% names(sub_q))
          }, logical(1))
          has_loop <- any(loop_axes)
          idx <- lapply(raw_idx, \(ix) if (is.symbol(ix) && !nzchar(as.character(ix))) NULL else vec_q(ix, is_lhs = TRUE))
          if (!has_loop) {
            idx_c <- lapply(raw_idx, \(ix) if (is.symbol(ix) && !nzchar(as.character(ix))) quote(expr = ) else vec_q(ix, is_lhs = TRUE))
            br_call <- as.call(c(list(as.name("["), var), idx_c))
            if (!is_lhs && n_q_rows > 1L && length(raw_idx) == 1L) return(call("jtp_rowvec", br_call, n_q_rows))
            return(br_call)
          }
          if (length(idx) == 1L) return(as.call(list(as.name("["), var, idx[[1L]])))
          return(call("jtp_slice", var, as.call(c(list(as.name("list")), idx)), loop_axes, n_q_rows))
        }
        as.call(c(list(e[[1L]]), lapply(as.list(e)[-1L], vec_q, is_lhs = is_lhs)))
      }
      prep_q <- function(e, is_lhs = FALSE) vec_q(expand_ranges(e, const_env), is_lhs = is_lhs)
      if (d$type == "determ") {
        if (d$target %in% all.vars(d$rhs)) return(NULL)
        q_steps[[length(q_steps) + 1L]] <- list(
          type = "determ", target = d$target, recursive = FALSE, full = TRUE,
          rhs = prep_q(d$rhs), n_tot = n_q_rows
        )
      } else {
        rows_k <- ir_decl_rows(ir, k)
        active_k <- which(in_sr[rows_k])
        ru <- row_unit[rows_k[active_k]]
        if (!is.null(units)) ru <- match(ru[sel_k[[i]]], units)
        args_v <- lapply(ir_dist_args(d), prep_q)
        dist_name <- d$dist
        if (identical(dist_name, "dbern") && is.call(args_v$prob)) {
          fn_nm <- as.character(args_v$prob[[1L]])
          if (fn_nm %in% c("ilogit", "expit")) {
            dist_name <- "dbern_logit"
            args_v <- list(eta = args_v$prob[[2L]])
          } else if (fn_nm %in% c("phi", "iprobit")) {
            dist_name <- "dbern_probit"
            args_v <- list(eta = args_v$prob[[2L]])
          } else if (identical(fn_nm, "icloglog")) {
            dist_name <- "dbern_cloglog"
            args_v <- list(eta = args_v$prob[[2L]])
          }
        } else if (identical(dist_name, "dbin") && is.call(args_v$prob)) {
          fn_nm <- as.character(args_v$prob[[1L]])
          if (fn_nm %in% c("ilogit", "expit")) {
            dist_name <- "dbin_logit"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          } else if (fn_nm %in% c("phi", "iprobit")) {
            dist_name <- "dbin_probit"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          } else if (identical(fn_nm, "icloglog")) {
            dist_name <- "dbin_cloglog"
            args_v <- list(size = args_v$size, eta = args_v$prob[[2L]])
          }
        } else if (identical(dist_name, "dpois") && is.call(args_v$lambda) &&
                   identical(args_v$lambda[[1L]], as.name("exp"))) {
          dist_name <- "dpois_log"
          args_v <- list(log_lambda = args_v$lambda[[2L]])
        }
        trunc_spec <- NULL
        if (isTRUE(d$truncated)) {
          rhs_list <- as.list(d$rhs)
          lo_raw <- rhs_list[["lower_"]]
          hi_raw <- rhs_list[["upper_"]]
          is_empty_sym <- function(z) is.null(z) || (is.symbol(z) && !nzchar(as.character(z)))
          trunc_spec <- list(
            lo = if (is_empty_sym(lo_raw)) -Inf else prep_q(lo_raw),
            hi = if (is_empty_sym(hi_raw)) Inf else prep_q(hi_raw)
          )
        }
        q_steps[[length(q_steps) + 1L]] <- list(
          type = "stoch", target = d$target, dist = dist_name,
          lhs = prep_q(d$lhs, is_lhs = TRUE), args = args_v,
          trunc = trunc_spec, trunc_add = 0, n_active = n_q_rows,
          u_idx_q = node_unit_idx(ru, Q_chunk, n_c)
        )
      }
    }

    list(
      Q_chunk = Q_chunk,
      lat_dims_q = if (d_u == 1L) Q_chunk * n_c else c(Q_chunk * n_c, d_u),
      q_static_parent = q_parent,
      steps = q_steps
    )
  }

  n_rows_max <- if (length(block_k) > 0L) max(vapply(block_k, \(k) ir$decls[[k]]$n_rows, integer(1))) else 1L
  q_chunk_sz <- max(1L, min(Q, as.integer(floor(getOption("jaba.torch.chunk_rows", 4e6) / max(1L, n_rows_max)))))
  q_chunks <- even_chunks(Q, q_chunk_sz)
  q_batch_map <- list()
  can_q_batch <- TRUE
  for (qc_len in unique(lengths(q_chunks))) {
    qb_c <- if (qc_len > 1L) build_quad_q_batch(qc_len) else NULL
    if (is.null(qb_c)) {
      can_q_batch <- FALSE
      break
    }
    q_batch_map[[as.character(qc_len)]] <- qb_c
  }
  if (!can_q_batch) q_batch_map <- NULL

  unit_env <- function(u_t, class_env) {
    child_env <- new.env(parent = class_env)
    if (length(sr_vars) == 1L && d_u == 1L && sr_specs[[1L]]$full) {
      child_env[[sr_v]] <- jtp_arr(u_t$reshape(c(-1L)), sr_dims)
    } else if (length(sr_vars) == 1L && d_u > 1L && sr_specs[[1L]]$full && sr_unit_first) {
      # u_t 是 (n_unit, d_u)；jtp_arr 以 column-major 存放 (n_unit, d_u)，故先轉置再攤平
      child_env[[sr_v]] <- jtp_arr(u_t$t()$contiguous()$reshape(c(-1L)), sr_dims)
    } else {
      u_flat_unit <- if (d_u == 1L) u_t$reshape(c(-1L)) else u_t$reshape(c(-1L))
      u_split <- split_sr_u(u_flat_unit)
      for (v in sr_vars) child_env[[v]] <- jtp_arr(u_split[[v]], sr_specs[[v]]$dims)
    }
    child_env
  }

  eval_unit_at_u <- function(u_t, class_env, dists, steps = block_steps) {
    child_env <- unit_env(u_t, class_env)
    lp_u <- torch::torch_zeros(n_unit, dtype = dt64())
    for (sp in steps) {
      lp_rows <- torch_prog_eval_step(sp, child_env, dists, ir)
      if (!is.null(lp_rows)) {
        lp_u <- lp_u$index_add(1L, sp$u_idx_t, lp_rows)
      }
    }
    lp_u
  }

  # 批次阻尼牛頓找每單位眾數與局部尺度（支援 1D 與多維 2 <= d_u <= 6，含凍結模式供中層 Laplace 求導）
  mode_cache <- new.env(parent = emptyenv())
  u_init_shape <- if (d_u == 1L) c(n_unit) else c(n_unit, d_u)
  mode_cache$u <- torch::torch_zeros(u_init_shape, dtype = dt64())
  mode_cache$frozen <- NULL
  mode_cache$frozen_cls <- if (!is.null(mz)) vector("list", n_class) else NULL
  eye_du_t <- if (d_u > 1L) torch::torch_eye(d_u, dtype = dt64())$unsqueeze(1L) else NULL

  det_env_clone <- function(class_env) {
    ce <- new.env(parent = parent.env(class_env))
    for (nm in ls(class_env, all.names = TRUE)) {
      obj_v <- class_env[[nm]]
      if (inherits(obj_v, "jtp_arr")) {
        ce[[nm]] <- jtp_arr(obj_v$t$detach(), obj_v$dims, t_long = obj_v$t_long)
      } else if (is_t(obj_v)) {
        ce[[nm]] <- obj_v$detach()
      } else {
        ce[[nm]] <- obj_v
      }
    }
    ce
  }

  # 起點是駐點但不是極大（模式對 u 對稱時的 u = 0，例如只有 θ² 項）：Newton 步長是 0，會停在那裡，之後的 Cholesky
  # 也過不了。沿曲率為正的方向離開，符號固定。只看還在 0 的單位（冷起點），所以平常只在第一次求值多算一次曲率
  leave_saddle <- function(u0, c_env_det, dists) {
    flat <- if (d_u == 1L) u0$reshape(c(n_unit, 1L)) else u0
    at_zero <- (flat$abs()$amax(dim = 2L) == 0)
    if (!isTRUE(as.logical(at_zero$any()$item()))) return(u0)
    r <- tryCatch({
      u_req <- u0$detach()$requires_grad_(TRUE)
      lp0 <- eval_unit_at_u(u_req, c_env_det, dists)
      g <- torch::autograd_grad(torch::torch_sum(lp0), u_req, create_graph = TRUE)[[1L]]
      if (d_u == 1L) {
        h <- torch::autograd_grad(torch::torch_sum(g), u_req)[[1L]]$detach()
        bad <- (g$detach()$abs() < 1e-8) & (h > 0)
        v <- torch::torch_ones_like(h)
      } else {
        cols <- lapply(seq_len(d_u), \(j) torch::autograd_grad(torch::torch_sum(g[, j]), u_req, retain_graph = (j < d_u))[[1L]]$detach())
        H <- torch::torch_stack(cols, dim = 3L)
        e <- torch::linalg_eigh((H + H$transpose(2L, 3L)) * ts(0.5))
        bad <- (g$detach()$abs()$amax(dim = 2L) < 1e-8) & (e[[1L]][, d_u] > 0)
        v <- e[[2L]][, , d_u]
        v <- v * torch::torch_sign(v$gather(2L, v$abs()$argmax(dim = 2L, keepdim = TRUE)))
      }
      bad <- bad & at_zero$reshape(bad$shape)
      if (!isTRUE(as.logical(bad$any()$item()))) return(u0)
      u_out <- u0$detach()
      lp_old <- lp0$detach()
      moved <- torch::torch_zeros_like(bad)
      for (h_k in 0.5^(1:12)) {
        u_try <- u0$detach() + v * ts(h_k)
        lp_try <- torch::with_no_grad(eval_unit_at_u(u_try, c_env_det, dists))
        ok <- bad & !moved & torch::torch_isfinite(lp_try) & (lp_try > lp_old)
        u_out <- torch::torch_where(if (d_u == 1L) ok else ok$unsqueeze(2L), u_try, u_out)
        moved <- moved | ok
      }
      u_out
    }, error = function(e) u0)
    r
  }

  find_mode_nd <- function(class_env, dists, cls_idx = NULL) {
    if (onestep_on() && is.null(cls_idx)) mode_cache$frozen <- NULL
    if (onestep_on() && !is.null(cls_idx)) mode_cache$frozen_cls[cls_idx] <- list(NULL)
    if (is.null(cls_idx) && !is.null(mode_cache$frozen)) {
      return(mode_cache$frozen)
    }
    if (!is.null(cls_idx) && !is.null(mode_cache$frozen_cls[[cls_idx]])) {
      return(mode_cache$frozen_cls[[cls_idx]])
    }
    c_env_det <- det_env_clone(class_env)
    res_md <- torch::with_enable_grad({
      u_zero <- torch::torch_zeros(u_init_shape, dtype = dt64())
      u_cur <- if (is.null(mz)) {
        uc <- mode_cache$u$detach()
        lp_uc <- tryCatch(torch::with_no_grad(eval_unit_at_u(uc, c_env_det, dists)), error = function(e) NULL)
        lp_z <- torch::with_no_grad(eval_unit_at_u(u_zero, c_env_det, dists))
        if (!is.null(lp_uc) && isTRUE(as.logical(torch::torch_isfinite(lp_uc)$all()$item()))) {
          use_z <- lp_z > lp_uc
          if (d_u > 1L) use_z <- use_z$unsqueeze(2L)
          torch::torch_where(use_z, u_zero, uc)
        } else {
          u_zero
        }
      } else {
        u_zero
      }
      u_cur <- leave_saddle(u_cur, c_env_det, dists)

      if (d_u == 1L) {
        for (it in seq_len(16L)) {
          u_req <- u_cur$detach()$requires_grad_(TRUE)
          lp_vec <- eval_unit_at_u(u_req, c_env_det, dists)
          lp_sum <- torch::torch_sum(lp_vec)
          g <- torch::autograd_grad(lp_sum, u_req, create_graph = TRUE)[[1L]]
          h <- torch::autograd_grad(torch::torch_sum(g), u_req)[[1L]]
          h_neg <- torch::torch_clamp(h$detach(), max = -1e-6)
          # 每步最多走 cap。cap 從 3 開始，第 5 次起每次加倍：眾數離 0 很遠時（常態隨機截距 SD 25，眾數約 −60）
          # 固定 3 的話 16 次最多走 48，找不到眾數（第六輪）。線搜尋保證每步不讓 log 密度變小
          # 只有曲率真的為負的單位才加倍；曲率被截斷（h >= -1e-6）的單位維持 3（第八輪，review_r6 第 2 項）
          cap <- torch::torch_where(h$detach() < ts(-1e-6), ts(3 * 2^max(0, it - 4L)), ts(3))
          step <- torch::torch_maximum(torch::torch_minimum(g$detach() / (-h_neg), cap), -cap)
          lp_old <- lp_vec$detach()
          u_next <- u_req$detach()
          alpha <- 1.0
          for (ls in seq_len(6L)) {
            u_try <- u_req$detach() + step * ts(alpha)
            lp_try <- torch::with_no_grad(eval_unit_at_u(u_try, c_env_det, dists))
            imp <- torch::torch_isfinite(lp_try) & (lp_try >= lp_old - ts(1e-8))
            u_next <- torch::torch_where(imp, u_try, u_next)
            lp_old <- torch::torch_where(imp, lp_try, lp_old)
            if (isTRUE(as.logical(imp$all()$item()))) break
            alpha <- alpha * 0.5
          }
          diff_u <- as.numeric(torch::torch_max(torch::torch_abs(u_next - u_cur))$item())
          u_cur <- u_next
          if (is.finite(diff_u) && diff_u < 1e-10) break
        }
        u_req <- u_cur$detach()$requires_grad_(TRUE)
        g_fin <- torch::autograd_grad(torch::torch_sum(eval_unit_at_u(u_req, c_env_det, dists)), u_req, create_graph = TRUE)[[1L]]
        h_fin <- torch::autograd_grad(torch::torch_sum(g_fin), u_req)[[1L]]$detach()
        sd_cur <- (-torch::torch_clamp(h_fin, max = -1e-8))^(-0.5)
        if (is.null(mz)) mode_cache$u <- u_cur$detach()
        list(u_hat = u_cur$detach(), sd_hat = sd_cur$detach(), L_H = NULL, log_scale = torch::torch_log(sd_cur$detach()))
      } else {
        L_cur <- eye_du_t$expand(c(n_unit, d_u, d_u))$contiguous()
        for (it in seq_len(12L)) {
          u_req <- u_cur$detach()$requires_grad_(TRUE)
          lp_vec <- eval_unit_at_u(u_req, c_env_det, dists)
          lp_sum <- torch::torch_sum(lp_vec)
          g <- torch::autograd_grad(lp_sum, u_req, create_graph = TRUE)[[1L]]
          cols <- lapply(seq_len(d_u), \(j) {
            torch::autograd_grad(torch::torch_sum(g[, j]), u_req, retain_graph = (j < d_u))[[1L]]$detach()
          })
          H_neg <- -torch::torch_stack(cols, dim = 3L)
          H_neg <- (H_neg + H_neg$transpose(2L, 3L)) * ts(0.5)
          L_try <- NULL
          neg_curv <- NULL
          for (lam in c(0, 1e-5, 1e-3, 1e-1, 1, 10)) {
            H_d <- if (lam == 0) H_neg else H_neg + eye_du_t * ts(lam)
            ch <- torch::linalg_cholesky_ex(H_d)
            if (lam == 0) neg_curv <- (ch$info == 0L)$unsqueeze(2L)
            if (max(as.integer(ch$info$to(device = "cpu"))) == 0L) {
              L_try <- ch$L
              break
            }
          }
          if (is.null(L_try)) L_try <- eye_du_t$expand(c(n_unit, d_u, d_u))$contiguous()
          L_cur <- L_try
          g_det <- g$detach()
          step <- torch::torch_cholesky_solve(g_det$unsqueeze(3L), L_cur)$squeeze(3L)
          step_norm <- torch::torch_sqrt(torch::torch_sum(step * step, dim = 2L, keepdim = TRUE))
          # 只有 Hessian 不加阻尼就正定（曲率為負）的單位才加倍步長上限，其餘維持 3（第八輪）
          cap_md <- torch::torch_where(neg_curv, ts(3 * 2^max(0, it - 4L)), ts(3))
          scale_st <- torch::torch_clamp(cap_md / torch::torch_clamp(step_norm, min = 1e-12), max = 1.0)
          step <- step * scale_st
          lp_old <- lp_vec$detach()
          u_next <- u_req$detach()
          alpha <- 1.0
          for (ls in seq_len(6L)) {
            u_try <- u_req$detach() + step * ts(alpha)
            lp_try <- torch::with_no_grad(eval_unit_at_u(u_try, c_env_det, dists))
            imp <- (torch::torch_isfinite(lp_try) & (lp_try >= lp_old - ts(1e-8)))$unsqueeze(2L)
            u_next <- torch::torch_where(imp, u_try, u_next)
            lp_old <- torch::torch_where(imp$squeeze(2L), lp_try, lp_old)
            if (isTRUE(as.logical(imp$all()$item()))) break
            alpha <- alpha * 0.5
          }
          diff_u <- as.numeric(torch::torch_max(torch::torch_abs(u_next - u_cur))$item())
          u_cur <- u_next
          if (is.finite(diff_u) && diff_u < 1e-7) break
        }
        # 再於收斂點取一次精確局部曲率 L_cur
        u_req <- u_cur$detach()$requires_grad_(TRUE)
        g_fin <- torch::autograd_grad(torch::torch_sum(eval_unit_at_u(u_req, c_env_det, dists)), u_req, create_graph = TRUE)[[1L]]
        cols_f <- lapply(seq_len(d_u), \(j) {
          torch::autograd_grad(torch::torch_sum(g_fin[, j]), u_req, retain_graph = (j < d_u))[[1L]]$detach()
        })
        H_fin <- -(torch::torch_stack(cols_f, dim = 3L))
        H_fin <- (H_fin + H_fin$transpose(2L, 3L)) * ts(0.5)
        for (lam in c(1e-8, 1e-5, 1e-3, 1e-1, 1)) {
          ch <- torch::linalg_cholesky_ex(H_fin + eye_du_t * ts(lam))
          if (max(as.integer(ch$info$to(device = "cpu"))) == 0L) {
            L_cur <- ch$L
            break
          }
        }
        if (is.null(mz)) mode_cache$u <- u_cur$detach()
        log_sc <- -torch::torch_sum(torch::torch_log(torch::torch_diagonal(L_cur, dim1 = 2L, dim2 = 3L)), dim = 2L)
        list(u_hat = u_cur$detach(), sd_hat = NULL, L_H = L_cur$detach(), log_scale = log_sc$detach())
      }
    })
    if (is.null(cls_idx)) {
      mode_cache$frozen <- res_md
      mode_cache$frozen_ver <- (mode_cache$frozen_ver %||% 0L) + 1L
    } else {
      mode_cache$frozen_cls[[cls_idx]] <- res_md
    }
    res_md
  }

  # TD198 原型：θ 層一步帶圖 Newton（options(jaba.torch.theta_onestep = TRUE)）。û 為已解出的眾數（常數），
  # u1 = û + H(û, φ)^{-1} g(û, φ)：值等於 û（g ≈ 0），對 φ 的導數等於 IFT 的 dû/dφ。尺度用 u1 處帶圖的 Hessian，
  # 所以 dL/dφ 含 ∂H/∂φ 與 ∂H/∂u · dû/dφ（三階項由 AD 自動給）。只在梯度開啟時有效；無梯度時值與凍結版相同
  onestep_center <- function(md, class_env, dists) {
    torch::with_enable_grad({
      # (a) 眾數處 g = 0，IFT 只需不帶圖的 H（解眾數時已有：1 維 sd_hat，多維 L_H）與帶圖的 g
      u0 <- md$u_hat$detach()$requires_grad_(TRUE)
      g0 <- torch::autograd_grad(torch::torch_sum(eval_unit_at_u(u0, class_env, dists)), u0, create_graph = TRUE)[[1L]]
      hess_at <- function(u_in, wrt) {
        lp <- eval_unit_at_u(u_in, class_env, dists)
        g <- torch::autograd_grad(torch::torch_sum(lp), wrt, create_graph = TRUE)[[1L]]
        if (d_u == 1L) return(torch::autograd_grad(torch::torch_sum(g), wrt, create_graph = TRUE)[[1L]])
        cols <- lapply(seq_len(d_u), \(j) torch::autograd_grad(torch::torch_sum(g[, j]), wrt, create_graph = TRUE, retain_graph = TRUE)[[1L]])
        H <- torch::torch_stack(cols, dim = 3L)
        (H + H$transpose(2L, 3L)) * ts(0.5)
      }
      if (d_u == 1L) {
        u1 <- u0$detach() + g0 * md$sd_hat^2
        u1v <- u1$detach()$requires_grad_(TRUE)
        h1 <- hess_at(u1v + (u1 - u1$detach()), u1v)
        sd1 <- (-torch::torch_clamp(h1, max = -1e-8))^(-0.5)
        list(u_hat = u1, sd_hat = sd1, L_H = NULL, log_scale = torch::torch_log(sd1))
      } else {
        u1 <- u0$detach() + torch::torch_cholesky_solve(g0$unsqueeze(3L), md$L_H)$squeeze(3L)
        u1v <- u1$detach()$requires_grad_(TRUE)
        L1 <- torch::linalg_cholesky(-hess_at(u1v + (u1 - u1$detach()), u1v))
        log_sc <- -torch::torch_sum(torch::torch_log(torch::torch_diagonal(L1, dim1 = 2L, dim2 = 3L)), dim = 2L)
        list(u_hat = u1, sd_hat = NULL, L_H = L1, log_scale = log_sc)
      }
    })
  }

  # u_all shape: (Q, n_unit, d_u) -> 回傳 (n_unit, Q)（選擇性記錄 rec 供 Louis Hessian）
  eval_q_chunks <- function(u_all, class_env, rec = NULL, eval_dists = dists) {
    part_list <- lapply(seq_along(q_chunks), \(ci) {
      eval_q_chunk(ci, u_all[q_chunks[[ci]], , , drop = FALSE], class_env, rec = rec, eval_dists = eval_dists)
    })
    if (length(part_list) == 1L) part_list[[1L]] else torch::torch_cat(part_list, dim = 2L)
  }

  # 第 ci 塊節點的聯合對數密度。u_c：(Qc, n_unit, d_u)；回傳 (n_unit, Qc)
  eval_q_chunk <- function(ci, u_c, class_env, rec = NULL, eval_dists = dists, steps = NULL, batch = q_batch_map) {
    q_idx <- q_chunks[[ci]]
    Qc <- length(q_idx)
    qb <- batch[[as.character(Qc)]]
    q_off <- (q_idx[1L] - 1L) * n_unit
    u_sub <- u_c$reshape(c(Qc * n_unit, d_u))
    u_flat <- if (d_u == 1L) u_sub$reshape(c(-1L)) else u_sub$t()$contiguous()$reshape(c(-1L))
    q_env <- new.env(parent = qb$q_static_parent)
    for (nm in ls(class_env, all.names = TRUE)) q_env[[nm]] <- class_env[[nm]]
    q_env[[sr_v]] <- jtp_arr(u_flat, qb$lat_dims_q)
    lp_all <- torch::torch_zeros(Qc * n_unit, dtype = dt64())
    for (sp in steps %||% qb$steps) {
      if (!is.null(rec)) {
        rec$cur_step <- rec$cur_step + 1L
        rec$cur_sp <- sp
        rec$step_qu[[rec$cur_step]] <- sp$u_idx_q() + tl(q_off)
        rec$cur_env <- q_env
      }
      lp_rows <- torch_prog_eval_step(sp, q_env, eval_dists, ir)
      if (!is.null(lp_rows)) {
        if (!is.null(rec)) rec$step_lp[[rec$cur_step]] <- lp_rows
        lp_all <- lp_all$index_add(1L, sp$u_idx_q(), lp_rows)
      }
    }
    lp_all$view(c(Qc, n_unit))$t()
  }

  # 中心 md 下的節點位置，(Q, n_unit, d_u)
  adapt_nodes <- function(md) {
    if (d_u == 1L) {
      z1 <- if (!is.null(Zu_t)) Zu_t[, , 1L]$t() else Z_t[, 1L]$unsqueeze(2L)
      return((md$u_hat$unsqueeze(1L) + md$sd_hat$unsqueeze(1L) * z1)$unsqueeze(3L))
    }
    # L_H^T * delta = Z^T => delta: (n_unit, d_u, Q) -> permute to (Q, n_unit, d_u)
    zt_rhs <- if (!is.null(Zu_t)) Zu_t$transpose(2L, 3L) else Z_t$t()$unsqueeze(1L)$expand(c(n_unit, d_u, Q))
    delta <- torch::linalg_solve_triangular(md$L_H$transpose(2L, 3L), zt_rhs, upper = TRUE)
    md$u_hat$unsqueeze(1L) + delta$permute(c(3L, 1L, 2L))$contiguous()
  }

  integrate_class <- function(class_env, dists, cls_idx = NULL, rec = NULL, eval_dists = dists) {
    use_adapt <- isTRUE(adaptive)
    if (use_adapt) {
      md <- find_mode_nd(class_env, dists, cls_idx = cls_idx)
      if (onestep_on()) md <- onestep_center(md, class_env, dists)
      u_hat <- md$u_hat
      sd_hat <- md$sd_hat
      u_all <- adapt_nodes(md)
      lj_mat <- if (!is.null(q_batch_map)) {
        eval_q_chunks(u_all, class_env, rec = rec, eval_dists = eval_dists)
      } else {
        lj_cols <- lapply(seq_len(Q), \(q) {
          u_q <- if (d_u == 1L) u_all[q, , 1L] else u_all[q, , ]
          eval_unit_at_u(u_q, class_env, dists)
        })
        torch::torch_stack(lj_cols, dim = 2L)
      }
      log_w_mat <- (if (!is.null(logw_u_t)) logw_u_t else log_w_t$unsqueeze(1L)) + md$log_scale$unsqueeze(2L)
      L_H <- md$L_H
    } else {
      u_all <- Z_t$unsqueeze(2L)$expand(c(Q, n_unit, d_u))$contiguous()
      lj_mat <- if (!is.null(q_batch_map)) {
        eval_q_chunks(u_all, class_env, rec = rec, eval_dists = eval_dists)
      } else {
        lj_cols <- lapply(seq_len(Q), \(q) {
          u_q <- if (d_u == 1L) u_all[q, , 1L] else u_all[q, , ]
          eval_unit_at_u(u_q, class_env, dists)
        })
        torch::torch_stack(lj_cols, dim = 2L)
      }
      log_w_mat <- log_w_t$unsqueeze(1L)
      u_hat <- NULL
      sd_hat <- NULL
      L_H <- NULL
    }
    log_post_q <- lj_mat + log_w_mat
    ll_unit <- torch::torch_logsumexp(log_post_q, dim = 2L)
    list(ll_unit = ll_unit, log_post_q = log_post_q, u_hat = u_hat, sd_hat = sd_hat, L_H = L_H, u_all = u_all)
  }

  outer_env <- function(up, u_list = NULL) {
    base_env <- new.env(parent = static_parent)
    for (v in names(up$ph)) {
      dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
      base_env[[v]] <- jtp_arr(up$ph[[v]], dims)
    }
    for (v in names(u_list)) {
      dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
      base_env[[v]] <- jtp_arr(u_list[[v]], dims)
    }
    base_env
  }

  # 不屬於求積單位的項（先驗等）。outer_steps 的決定性節點也在這裡寫進 base_env，所以要先跑
  outer_loglik <- function(base_env) {
    outer_ll <- tt(0)
    for (sp in outer_steps) {
      lp <- torch_prog_eval_step(sp, base_env, dists, ir)
      if (!is.null(lp)) {
        outer_ll <- outer_ll + torch::torch_sum(lp)
        if (sp$trunc_add != 0) outer_ll <- outer_ll + sp$trunc_add
      }
    }
    outer_ll
  }

  eval_core <- function(p_t, u_list = NULL) {
    up <- prog$unpack(p_t)
    base_env <- outer_env(up, u_list)
    outer_ll <- outer_loglik(base_env)

    if (is.null(mz)) {
      res_q <- integrate_class(base_env, dists)
      ll <- outer_ll + torch::torch_sum(res_q$ll_unit)
      if (!is.null(up$jac_t)) ll <- ll + up$jac_t
      return(list(nll = -ll, ll_unit = res_q$ll_unit, res_q = res_q, log_joint_mat = NULL))
    }

    cols <- vector("list", n_class)
    q_list <- vector("list", n_class)
    for (c in seq_len(n_class)) {
      c_env <- new.env(parent = base_env)
      c_env[[mz$z]] <- state_z[[c]]
      lp_z_rows <- torch_prog_eval_step(z_step, c_env, dists, ir)
      lp_z_c <- if (isTRUE(mz$multi)) {
        torch::torch_zeros(n_unit, dtype = dt64())$index_add(1L, z_u_idx_t, lp_z_rows)
      } else {
        lp_z_rows
      }
      res_q <- integrate_class(c_env, dists, cls_idx = c)
      cols[[c]] <- lp_z_c + res_q$ll_unit
      q_list[[c]] <- res_q
    }
    lj_c <- torch::torch_stack(cols, dim = 2L)
    ll_unit <- torch::torch_logsumexp(lj_c, dim = 2L)
    ll <- outer_ll + torch::torch_sum(ll_unit)
    if (!is.null(up$jac_t)) ll <- ll + up$jac_t
    list(nll = -ll, ll_unit = ll_unit, res_q = q_list, log_joint_mat = lj_c)
  }

  eval_nll <- function(p_t) eval_core(p_t)$nll

  # 有 C++ 核心時由它給節點的後驗權重（下面設定），不必在「列 × 節點」上重算
  kernel_post <- NULL
  report_fn <- function(p) {
    p_num <- unname(as.numeric(p))
    out_lat <- torch::with_no_grad({
      rq <- if (is.null(kernel_post)) NULL else kernel_post(p_num)
      if (is.null(rq)) {
        ev <- eval_core(tt(p_num))
        rq <- ev$res_q
      }
      if (is.null(mz)) {
        w_post <- rq$w %||% torch::nnf_softmax(rq$log_post_q, dim = 2L)
        # rq$u_all: (Q, n_unit, d_u) -> permute to (n_unit, Q, d_u)
        u_nqd <- rq$u_all$permute(c(2L, 1L, 3L))
        w_nq1 <- w_post$unsqueeze(3L)
        eap_t <- torch::torch_sum(w_nq1 * u_nqd, dim = 2L)
        var_t <- torch::torch_sum(w_nq1 * (u_nqd - eap_t$unsqueeze(2L))^2, dim = 2L)
        if (d_u == 1L) {
          list(
            eap = as.numeric(eap_t$squeeze(2L)$to(device = "cpu")),
            post_sd = as.numeric(torch::torch_sqrt(var_t$squeeze(2L))$to(device = "cpu"))
          )
        } else {
          list(
            eap = as.matrix(eap_t$to(device = "cpu")),
            post_sd = as.matrix(torch::torch_sqrt(var_t)$to(device = "cpu"))
          )
        }
      } else {
        ll_u <- torch::torch_logsumexp(ev$log_joint_mat, dim = 2L)
        pc <- as.matrix(torch::torch_exp(ev$log_joint_mat - ll_u$unsqueeze(2L))$to(device = "cpu"))
        list(post_class = pc)
      }
    })
    c(prog$par_list(p), out_lat)
  }

  obj <- torch_make_obj(prog, eval_fn = eval_nll, report_fn = report_fn,
    he_mode = he_mode, he_max_d = he_max_d)
  # 節點多時逐塊累加（TE178）：ll_u = log Σ_q exp(lj_uq + lw_uq) 的梯度是 Σ_q w_uq ∇lj_uq，w 是節點的後驗權重。
  # 先不帶圖算全部的 lj 得到 w，再逐塊帶圖算 Σ w lj 的梯度，算完一塊就放掉，所以圖的大小只跟一塊有關。
  # 一步版（中心隨參數動）時，節點位置當葉子累加梯度，最後一次接回中心的圖。結果和整張圖相同（只差捨入）
  if (length(q_chunks) > 1L && !is.null(q_batch_map) && is.null(mz) && isTRUE(adaptive) &&
      isTRUE(getOption("jaba.torch.chunk_grad", TRUE))) {
    obj$env$theta_chunked <- TRUE
    pass1 <- list(key = NULL)
    chunk_pass1 <- function(p_num) {
      key <- list(p_num, mode_cache$frozen_ver, onestep_on())
      if (!is.null(pass1$key) && !onestep_on() && identical(pass1$key, key)) return(pass1)
      out <- torch::with_no_grad({
        up <- prog$unpack(tt(p_num))
        env0 <- outer_env(up)
        outer_ll <- outer_loglik(env0)
        md <- find_mode_nd(env0, dists)
        u_all <- adapt_nodes(md)
        lw <- (if (!is.null(logw_u_t)) logw_u_t else log_w_t$unsqueeze(1L)) + md$log_scale$unsqueeze(2L)
        lj <- torch::torch_cat(lapply(seq_along(q_chunks), \(ci) {
          v <- eval_q_chunk(ci, u_all[q_chunks[[ci]], , , drop = FALSE], env0)
          gc(full = FALSE)
          v
        }), dim = 2L)
        lp <- lj + lw
        ll <- outer_ll + torch::torch_sum(torch::torch_logsumexp(lp, dim = 2L))
        if (!is.null(up$jac_t)) ll <- ll + up$jac_t
        list(md = md, u_all = u_all, w = torch::nnf_softmax(lp, dim = 2L), nll = -as.numeric(ll$item()))
      })
      # find_mode_nd 第一次會寫入凍結中心、版本加一，所以 key 要在之後取
      out$key <- list(p_num, mode_cache$frozen_ver, onestep_on())
      pass1 <<- out
      out
    }
    obj$fn <- function(p = prog$par) {
      p_num <- unname(as.numeric(p))
      obj$env$last.par <- stats::setNames(p_num, names(prog$par))
      chunk_pass1(p_num)$nll
    }
    obj$gr <- function(p = prog$par) {
      torch_state$used <- TRUE
      p_num <- unname(as.numeric(p))
      obj$env$last.par <- stats::setNames(p_num, names(prog$par))
      p1 <- chunk_pass1(p_num)
      one <- onestep_on()
      p_t <- tt(p_num)$requires_grad_(TRUE)
      G <- torch::torch_zeros_like(p_t)
      Gu <- if (one) vector("list", length(q_chunks))
      for (ci in seq_along(q_chunks)) {
        env_c <- outer_env(prog$unpack(p_t))
        outer_loglik(env_c)
        u_c <- p1$u_all[q_chunks[[ci]], , , drop = FALSE]$detach()
        if (one) u_c$requires_grad_(TRUE)
        val <- torch::torch_sum(p1$w[, q_chunks[[ci]], drop = FALSE] * eval_q_chunk(ci, u_c, env_c))
        g_c <- torch::autograd_grad(val, if (one) list(p_t, u_c) else list(p_t), allow_unused = TRUE)
        if (is_t(g_c[[1L]])) G <- G + g_c[[1L]]$detach()
        if (one) Gu[[ci]] <- g_c[[2L]]$detach()
        val <- g_c <- env_c <- u_c <- NULL
        gc(full = FALSE)
      }
      up <- prog$unpack(p_t)
      env0 <- outer_env(up)
      rest <- outer_loglik(env0)
      if (!is.null(up$jac_t)) rest <- rest + up$jac_t
      if (one) {
        md1 <- onestep_center(p1$md, env0, dists)
        rest <- rest + torch::torch_sum(md1$log_scale) + torch::torch_sum(adapt_nodes(md1) * torch::torch_cat(Gu, dim = 1L))
      }
      if (isTRUE(rest$requires_grad)) {
        g_r <- torch::autograd_grad(rest, p_t, allow_unused = TRUE)[[1L]]
        if (is_t(g_r)) G <- G + g_r$detach()
      }
      -as.numeric(G$to(device = "cpu"))
    }
  }
  # 只有 θ 層（沒有 laplace()、沒有混合類別）而且概似是二元 logit、序位 logit（GRM）或
  # 多類別 logit（PCM、GPCM、TPPCM、NRM）、線性預測子對 θ 仿射時，列的部分交給 lumos 的 C++ 核心（TE189）。
  # eta_r(θ) = o_r + Σ_k A_rk θ_k：在 θ = 0 與 d 個單位向量各算一次 eta 就拆得出 o、A，不必在「列 × 節點」上跑 torch。
  # 核心回傳 ∂f/∂o、∂f/∂A（每列的後驗矩）與節點的後驗權重；參數的梯度是
  #   Σ go·o(φ) + Σ gA·A(φ) + Σ_uq w_uq log p(θ_uq | φ) + 其餘外層項
  # 對 φ 反傳一次，圖的大小是 (d + 1) × 列。單位內其他的項（θ 的先驗、別種概似）仍用 torch 在節點上算。
  # 每次求值都在另一組 θ 檢查仿射，不成立就永久退回原本的算法。options(jaba.torch.linpred = FALSE) 關掉
  is_lin_step <- function(sp) {
    identical(sp$type, "stoch") && sp$dist %in% theta_row_dists && !identical(sp$target, sr_v) &&
      isTRUE(ir$vars[[sp$target]]$data) && is.null(sp$trunc) && (sp$trunc_add %||% 0) == 0
  }
  # 留下 sel 的 stoch 步驟，加上它們（遞移地）讀到的決定性步驟
  steps_for <- function(steps, sel) {
    vars_of <- \(sp) unique(unlist(lapply(c(list(sp$rhs, sp$lhs), sp$args, sp$rhs_list, unname(as.list(sp$trunc))), \(e) if (is.language(e)) all.vars(e))))
    need <- unlist(lapply(steps[sel], vars_of))
    keep <- sel
    repeat {
      add <- !keep & vapply(steps, \(sp) identical(sp$type, "determ") && sp$target %in% need, logical(1))
      if (!any(add)) break
      need <- c(need, unlist(lapply(steps[add], vars_of)))
      keep <- keep | add
    }
    steps[keep]
  }
  lin_b <- vapply(block_steps, is_lin_step, logical(1))
  if (any(lin_b) && !allow_random && is.null(mz) && isTRUE(adaptive) &&
      isTRUE(getOption("jaba.torch.linpred", TRUE))) {
    lin_steps <- steps_for(block_steps, lin_b)
    # 其餘的項（θ 的先驗、別種概似）在第 ci 塊節點上的值，(n_unit, Qc)。能整批算就整批（整個模式不能時，只用這些項再試），
    # 不能就逐節點；沒有這種項時回傳 NULL
    is_rest <- \(sp) sp$type %in% c("stoch", "censor") && !is_lin_step(sp)
    rest_b <- steps_for(block_steps, vapply(block_steps, is_rest, logical(1)))
    rest_map <- if (length(rest_b) == 0L) NULL else if (!is.null(q_batch_map)) q_batch_map else {
      ks <- block_k[vapply(block_k, \(k) ir$decls[[k]]$target %in% vapply(rest_b, \(sp) sp$target, character(1)), logical(1))]
      mp <- lapply(stats::setNames(nm = as.character(unique(lengths(q_chunks)))), \(qc) {
        if (length(ks) != length(rest_b)) NULL else tryCatch(build_quad_q_batch(as.integer(qc), ks, rest_b), error = function(e) NULL)
      })
      if (any(vapply(mp, is.null, logical(1)))) NULL else mp
    }
    rest_steps <- lapply(rest_map, \(qb) steps_for(qb$steps, vapply(qb$steps, is_rest, logical(1))))
    rest_at <- function(ci, u_c, env) {
      if (length(rest_b) == 0L) return(NULL)
      if (!is.null(rest_map)) return(eval_q_chunk(ci, u_c, env, steps = rest_steps[[as.character(length(q_chunks[[ci]]))]], batch = rest_map))
      torch::torch_stack(lapply(seq_len(u_c$shape[1L]), \(q) {
        eval_unit_at_u(if (d_u == 1L) u_c[q, , 1L] else u_c[q, , ], env, dists, steps = rest_b)
      }), dim = 2L)
    }
    tl_st <- new.env(parent = emptyenv())
    tl_st$ok <- TRUE
    tl_st$obj <- NULL
    tl_st$key <- NULL
    old_fn <- obj$fn
    old_gr <- obj$gr
    u_at <- function(k) {
      u <- torch::torch_zeros(c(n_unit, d_u), dtype = dt64())
      if (k > 0L) u[, k] <- 1
      if (d_u == 1L) u$reshape(c(-1L)) else u
    }
    u_cfg <- lapply(0:d_u, u_at)
    # 檢查用的 θ：固定的不規則值，不動使用者的亂數
    u_chk_m <- matrix(1.7 * sin(1.3 * seq_len(n_unit * d_u)), n_unit, d_u)
    u_chk <- if (d_u == 1L) tt(as.numeric(u_chk_m)) else tt(as.numeric(t(u_chk_m)))$view(c(n_unit, d_u))
    # 給定 θ 時所有線性預測子的值 eta 與不含 θ 的加項 extra（帶圖與否看呼叫的環境）。寫法不符就回傳 NULL
    obs_x <- new.env(parent = emptyenv())
    eta_at <- function(u_t, env0) {
      cap <- new.env(parent = emptyenv())
      cap$rows <- list()
      env_u <- unit_env(u_t, env0)
      d_cap <- theta_row_capture(dists, cap, obs_x)
      for (i in seq_along(lin_steps)) {
        sp <- lin_steps[[i]]
        if (identical(sp$type, "stoch")) {
          cap$n <- sp$u_idx_t$numel()
          cap$id <- as.character(i)
        }
        n0 <- length(cap$rows)
        torch_prog_eval_step(sp, env_u, d_cap, ir)
        if (identical(sp$type, "stoch") && (length(cap$rows) != n0 + 1L || is.null(cap$rows[[n0 + 1L]]$eta))) return(NULL)
      }
      et <- lapply(cap$rows, \(r) r$eta)
      ex <- Filter(Negate(is.null), lapply(cap$rows, \(r) r$extra))
      list(eta = if (length(et) == 1L) et[[1L]] else torch::torch_cat(et),
        extra = if (length(ex) == 0L) NULL else Reduce(`+`, ex), rows = cap$rows)
    }
    # 每個線性預測子所屬的單位、觀測值（0/1）與作答編號（多類別題的幾個預測子同組）。只依資料，建一次
    row_struct <- function(rows) {
      st <- Filter(\(sp) identical(sp$type, "stoch"), lin_steps)
      off <- 0L
      out <- lapply(seq_along(rows), \(i) {
        r <- rows[[i]]
        u <- as.integer(as.array(st[[i]]$u_idx_t$cpu()))
        o <- list(unit = u[r$obs], y = r$y, grp = r$grp + off)
        off <<- off + max(r$grp)
        o
      })
      f <- \(k) unlist(lapply(out, `[[`, k))
      grp <- f("grp")
      list(unit = f("unit"), y = f("y"), grp = if (anyDuplicated(grp)) grp)
    }
    num <- \(t) as.numeric(t$detach()$to(device = "cpu"))
    # 無圖的一次求值：值、權重、每列的矩。不適用時回傳 NULL
    tl_pass <- function(p_num, need) {
      key <- list(p_num, mode_cache$frozen_ver, onestep_on())
      if (!is.null(tl_st$key) && !onestep_on() && tl_st$need >= need && identical(tl_st$key, key)) return(tl_st$val)
      val <- torch::with_no_grad({
        up <- prog$unpack(tt(p_num))
        env0 <- outer_env(up)
        outer_ll <- outer_loglik(env0)
        ec <- lapply(u_cfg, eta_at, env0 = env0)
        ek <- eta_at(u_chk, env0)
        if (is.null(ek) || any(vapply(ec, is.null, logical(1)))) return(NULL)
        o <- num(ec[[1L]]$eta)
        A <- vapply(ec[-1L], \(e) num(e$eta) - o, numeric(length(o)))
        dim(A) <- c(length(o), d_u)
        et_k <- num(ek$eta)
        if (is.null(tl_st$obj)) {
          rs <- row_struct(ec[[1L]]$rows)
          tl_st$unit <- rs$unit
          tl_st$obj <- lumos::lumos_linpred(rs$y, rs$unit, "bernoulli_logit", n_psi = 0L, K = d_u, Q = Q, group = rs$grp)
        }
        ex <- if (is.null(ec[[1L]]$extra)) 0 else ec[[1L]]$extra$item()
        ex_k <- if (is.null(ek$extra)) 0 else ek$extra$item()
        if (is.finite(ex) && abs(ex - ex_k) > 1e-9 * (1 + abs(ex))) return(NULL)
        if (all(is.finite(o)) && all(is.finite(A)) &&
            max(abs(et_k - o - rowSums(A * u_chk_m[tl_st$unit, , drop = FALSE]))) > 1e-9 * (1 + max(abs(et_k)))) return(NULL)
        # 中心凍結時節點不變；其他的項（θ 的先驗）不含參數時（第一次算梯度時認定）它在節點上的值也不變
        md <- find_mode_nd(env0, dists)
        nc <- tl_st$nodes
        if (is.null(nc) || onestep_on() || !identical(nc$ver, mode_cache$frozen_ver)) {
          u_new <- adapt_nodes(md)
          nc <- list(ver = mode_cache$frozen_ver, u_all = u_new, lw = NULL,
            # R 的陣列以第一軸最快：(Q, d, U) 對應 torch 的 (U, d, Q) 攤平
            num = num(u_new$permute(c(2L, 3L, 1L))$reshape(c(-1L))))
        }
        u_all <- nc$u_all
        if (is.null(nc$lw) || !isTRUE(tl_st$rest_const)) {
          lw <- (if (!is.null(logw_u_t)) logw_u_t else log_w_t$unsqueeze(1L)) + md$log_scale$unsqueeze(2L)
          if (length(rest_b) > 0L) {
            rest_lp <- lapply(seq_along(q_chunks), \(ci) rest_at(ci, u_all[q_chunks[[ci]], , , drop = FALSE], env0))
            lw <- lw + (if (length(rest_lp) == 1L) rest_lp[[1L]] else torch::torch_cat(rest_lp, dim = 2L))
          }
          nc$lw <- num(lw$expand(c(n_unit, Q))$reshape(c(-1L)))
        }
        tl_st$nodes <- nc
        r <- lumos::lumos_linpred_theta(tl_st$obj, nc$num, nc$lw, o, A, need = need)
        ll <- outer_ll$item() + sum(r$ll) + ex + (if (is.null(up$jac_t)) 0 else as.numeric(up$jac_t$item()))
        list(nll = -as.numeric(ll), r = r, md = md, u_all = u_all)
      })
      if (is.null(val)) return(NULL)
      # find_mode_nd 第一次會寫入凍結中心、版本加一，所以 key 要在之後取
      tl_st$key <- list(p_num, mode_cache$frozen_ver, onestep_on())
      tl_st$need <- need
      tl_st$val <- val
      val
    }
    tl_off <- function() {
      tl_st$ok <- FALSE
      tl_st$val <- NULL
      obj$env$theta_linpred <- FALSE
    }
    obj$env$theta_linpred <- TRUE
    kernel_post <- function(p_num) {
      v <- if (tl_st$ok) tl_pass(p_num, 1L) else NULL
      if (is.null(v)) return(NULL)
      list(w = tt(as.numeric(v$r$w))$view(c(n_unit, Q)), u_all = v$u_all)
    }
    obj$fn <- function(p = prog$par) {
      p_num <- unname(as.numeric(p))
      # 一次就算到矩，接著在同一點的 gr 直接用
      v <- if (tl_st$ok) tl_pass(p_num, if (onestep_on()) 0L else 1L) else NULL
      if (is.null(v)) {
        if (tl_st$ok) tl_off()
        return(old_fn(p))
      }
      obj$env$last.par <- stats::setNames(p_num, names(prog$par))
      v$nll
    }
    obj$gr <- function(p = prog$par) {
      p_num <- unname(as.numeric(p))
      one <- onestep_on()
      v <- if (tl_st$ok) tl_pass(p_num, if (one) 2L else 1L) else NULL
      if (is.null(v)) {
        if (tl_st$ok) tl_off()
        return(old_gr(p))
      }
      torch_state$used <- TRUE
      obj$env$last.par <- stats::setNames(p_num, names(prog$par))
      r <- v$r
      p_t <- tt(p_num)$requires_grad_(TRUE)
      up <- prog$unpack(p_t)
      env0 <- outer_env(up)
      val <- outer_loglik(env0)
      if (!is.null(up$jac_t)) val <- val + up$jac_t
      # Σ go·o + Σ_k gA_k·(eta_k − o)
      e0 <- eta_at(u_cfg[[1L]], env0)
      val <- val + torch::torch_sum(tt(r$go - rowSums(r$gA)) * e0$eta)
      if (!is.null(e0$extra)) val <- val + e0$extra
      for (k in seq_len(d_u)) val <- val + torch::torch_sum(tt(r$gA[, k]) * eta_at(u_cfg[[k + 1L]], env0)$eta)
      w_t <- tt(as.numeric(r$w))$view(c(n_unit, Q))
      Gu <- if (one) tt(r$gn)$view(c(n_unit, d_u, Q))$permute(c(3L, 1L, 2L))
      G <- torch::torch_zeros_like(p_t)
      rest_par <- FALSE
      for (ci in if (one || !isTRUE(tl_st$rest_const)) seq_along(q_chunks)) {
        qi <- q_chunks[[ci]]
        if (length(rest_b) == 0L) break
        u_c <- v$u_all[qi, , , drop = FALSE]$detach()
        if (one) u_c$requires_grad_(TRUE)
        # 先驗的參數可能由外層的決定性節點算出來，所以每塊用自己的圖
        env_c <- outer_env(prog$unpack(p_t))
        outer_loglik(env_c)
        v_c <- torch::torch_sum(w_t[, qi, drop = FALSE] * rest_at(ci, u_c, env_c))
        if (!isTRUE(v_c$requires_grad)) next
        rest_par <- TRUE
        g_c <- torch::autograd_grad(v_c, if (one) list(p_t, u_c) else list(p_t), allow_unused = TRUE)
        if (is_t(g_c[[1L]]) && !is_undefined_tensor(g_c[[1L]])) G <- G + g_c[[1L]]$detach()
        if (one && !is_undefined_tensor(g_c[[2L]])) Gu[qi, , ] <- Gu[qi, , , drop = FALSE] + g_c[[2L]]$detach()
      }
      if (!one) tl_st$rest_const <- !rest_par
      if (one) {
        md1 <- onestep_center(v$md, env0, dists)
        val <- val + torch::torch_sum(md1$log_scale) + torch::torch_sum(adapt_nodes(md1) * Gu)
      }
      if (isTRUE(val$requires_grad)) {
        g_r <- torch::autograd_grad(val, p_t, allow_unused = TRUE)[[1L]]
        if (is_t(g_r) && !is_undefined_tensor(g_r)) G <- G + g_r$detach()
      }
      -as.numeric(G$to(device = "cpu"))
    }
  }
  obj$env$unit_ll_t <- function(p_t) eval_core(p_t)$ll_unit
  # 通用 AD 路徑（torch_sead.R）用的零件。build、eval 是整批節點的版本（條件同 build_quad_q_batch()，不合就回傳 NULL）；
  # eval_one 是一個節點、全部單位的一般版本，沒有結構限制
  obj$parts_api <- function() {
    if (!isTRUE(adaptive) || has_explicit_grid) return(NULL)
    list(n_unit = n_unit, d_u = d_u, Q = Q, unit_rows = tabulate(row_unit[in_sr], nbins = n_unit),
      build = function(units, q) build_quad_q_batch(q, units = units),
      n_class = if (is.null(mz)) 1L else n_class,
      # cls：混合模式的類別，含類別機率的對數
      eval_one = function(u, env, cls = 1L) {
        u <- if (d_u == 1L) u$reshape(c(-1L)) else u
        if (is.null(mz)) return(eval_unit_at_u(u, env, dists))
        c_env <- new.env(parent = env)
        c_env[[mz$z]] <- state_z[[cls]]
        lp_z <- torch_prog_eval_step(z_step, c_env, dists, ir)
        if (isTRUE(mz$multi)) lp_z <- torch::torch_zeros(n_unit, dtype = dt64())$index_add(1L, z_u_idx_t, lp_z)
        eval_unit_at_u(u, c_env, dists) + lp_z
      },
      env = \(p_t, u_list = NULL) { up <- prog$unpack(p_t); e <- outer_env(up, u_list); list(env = e, outer = outer_loglik(e), jac = up$jac_t) },
      eval = function(qb, u_c, env) {
        n_c <- u_c$shape[2L]
        qc <- u_c$shape[1L]
        u_s <- u_c$reshape(c(qc * n_c, d_u))
        e <- new.env(parent = qb$q_static_parent)
        for (nm in ls(env, all.names = TRUE)) e[[nm]] <- env[[nm]]
        e[[sr_v]] <- jtp_arr(if (d_u == 1L) u_s$reshape(c(-1L)) else u_s$t()$reshape(c(-1L)), qb$lat_dims_q)
        lp <- torch::torch_zeros(qc * n_c, dtype = dt64())
        for (sp in qb$steps) {
          r <- torch_prog_eval_step(sp, e, dists, ir)
          if (!is.null(r)) lp <- lp$index_add(1L, sp$u_idx_q(), r)
        }
        lp$view(c(qc, n_c))$t()
      },
      # 節點 (n_c, d_u, Q) 與對數權重 (n_c 或 1, Q)
      nodes = \(ut) if (is.null(Zu_t)) Z_t$t()$unsqueeze(1L)$expand(c(ut$numel(), d_u, Q)) else Zu_t$index_select(1L, ut)$transpose(2L, 3L),
      logw = \(ut) if (is.null(logw_u_t)) log_w_t$unsqueeze(1L) else logw_u_t$index_select(1L, ut),
      centre = function(cls = 1L) {
        fz <- if (is.null(mz)) mode_cache$frozen else mode_cache$frozen_cls[[cls]]
        if (is.null(fz)) return(NULL)
        list(u = fz$u_hat$reshape(c(n_unit, d_u)), L = fz$L_H %||% (1 / fz$sd_hat)$reshape(c(n_unit, 1L, 1L)))
      })
  }
  # 不屬於任何求積單位、卻進目標函數的觀測列數。> 0 時逐單位對數概似加起來少了這些列，jaba_log_lik() 要拒絕
  obj$env$n_outer_obs <- sum(ir$row_obs & ir$layer$row_in_obj & !in_sr)
  # 每個單位的觀測列數（jaba_log_lik() 拿掉沒有觀測的單位）
  obs_r <- ir$row_obs & ir$layer$row_in_obj & in_sr
  obj$env$unit_n_obs <- tabulate(row_unit[obs_r], nbins = ul$n_unit)
  # 實際用的求積規則（jaba_fit 的 q 對 2q 檢查用）
  obj$theta_onestep <- onestep_on
  obj$env$quad_info <- list(rule = quad_rule, points = if (quad_rule %in% c("product", "is")) points else NA_integer_,
    Q = Q, d_u = d_u, n_unit = n_unit, adaptive = isTRUE(adaptive))
  if (isTRUE(adaptive)) {
    obj$refresh_centers <- function(p_num = obj$par, u_list = NULL) {
      old_u <- if (!is.null(mode_cache$frozen)) mode_cache$frozen$u_hat else NULL
      old_cls <- mode_cache$frozen_cls
      mode_cache$frozen <- NULL
      if (!is.null(mz)) mode_cache$frozen_cls <- vector("list", n_class)
      p_det <- if (is_t(p_num)) p_num$detach() else tt(unname(as.numeric(p_num)))
      u_det <- if (!is.null(u_list)) {
        lapply(u_list, \(t) if (is_t(t)) t$detach() else tt(as.numeric(t)))
      } else {
        NULL
      }
      torch::with_no_grad({
        if (is.null(mz)) {
          # 只要重找眾數。以前在這裡算完整個積分再丟掉（列 × 節點，TE190）
          env0 <- outer_env(prog$unpack(p_det), u_det)
          outer_loglik(env0)
          find_mode_nd(env0, dists)
        } else {
          eval_core(p_det, u_list = u_det)
        }
      })
      if (!is.null(old_u) && !is.null(mode_cache$frozen)) {
        return(as.numeric(torch::torch_max(torch::torch_abs(mode_cache$frozen$u_hat - old_u))$item()))
      }
      if (!is.null(mz) && !is.null(old_cls) && !is.null(old_cls[[1L]])) {
        diffs <- vapply(seq_len(n_class), \(cc) {
          as.numeric(torch::torch_max(torch::torch_abs(mode_cache$frozen_cls[[cc]]$u_hat - old_cls[[cc]]$u_hat))$item())
        }, numeric(1))
        return(max(diffs))
      }
      Inf
    }
  }
  if (allow_random) {
    # 給定外層參數與 Laplace 變數的值，逐求積單位的對數概似（torch_laplace_quad 的 jaba_log_lik() 用）
    # fresh = TRUE：這次評估重新找每單位的眾數當求積中心，用完放回原本凍結的中心（不改動擬合的狀態）
    obj$eval_unit_fn <- function(p_t, u_list, fresh = FALSE) {
      if (!isTRUE(fresh)) return(eval_core(p_t, u_list = u_list)$ll_unit)
      old_frozen <- mode_cache$frozen
      old_u <- mode_cache$u
      old_cls <- mode_cache$frozen_cls
      on.exit({
        mode_cache$frozen <- old_frozen
        mode_cache$u <- old_u
        mode_cache$frozen_cls <- old_cls
      }, add = TRUE)
      mode_cache$frozen <- NULL
      if (!is.null(mz)) mode_cache$frozen_cls <- vector("list", n_class)
      eval_core(p_t, u_list = u_list)$ll_unit
    }
    # 路徑 1（integrate × laplace）：內層 Newton 每一步都要重跑 θ 的求積。中心凍結後（mode_cache$frozen）
    # 這個函數的計算圖固定，用 TorchScript 追蹤（torch::jit_trace）跑在 libtorch 上，省掉 R 逐運算子的直譯
    # 成本（TE85：單次求值約快 14 倍，值、一二階導數一致）。中心更新（frozen_ver 改變）或 u 的形狀改變就重新追蹤；
    # 追蹤失敗或追蹤當下的值和直譯不一致就退回直譯。
    # 預設關閉（TE89）：TorchScript 在 PyTorch 2.9 起已標為 deprecated，且 R torch 的追蹤和 gc 有衝突（見 jtp_trace）。
    # options(jaba.torch.jit = TRUE) 打開，當實驗性選項
    eval_joint_eager <- function(p_t, u_list = NULL) eval_core(p_t, u_list = u_list)$nll
    jit_cache <- new.env(parent = emptyenv())
    # P5 tape：凍結的中心（u_hat、sd_hat、L_H、log_scale）當 tape 的輸入，不當常數，所以中心更新時不必重錄（學 TMB：
    # 錄一次，參數都是輸入）。錄製時 lumos 以 TensorImpl 追蹤，函數內讀到的就是這幾個張量。只有輸入的形狀
    # 改變才重錄；每次中心更新（frozen_ver 改變）在新中心比一次值，不一致就重錄
    frozen_tensors <- function() {
      fz <- mode_cache$frozen
      Filter(Negate(is.null), list(fz$u_hat, fz$sd_hat, fz$L_H, fz$log_scale))
    }
    eval_joint_tape <- function(p_t, u_list) {
      nms <- names(u_list)
      fz <- frozen_tensors()
      shp <- \(t) paste(t$shape, collapse = "x")
      key <- paste(c(nms, vapply(u_list, shp, character(1)), vapply(fz, shp, character(1))), collapse = ";")
      n_u <- length(u_list)
      f_tr <- function(p, ...) {
        a <- list(...)
        ul <- a[seq_len(n_u)]
        names(ul) <- nms
        eval_joint_eager(p, if (n_u > 0L) ul else NULL)
      }
      args <- c(list(p_t), unname(u_list), fz)
      # 錄製時中心要傳 mode_cache$frozen 裡的原張量（已 detach），不能再 detach：detach 會產生新的 TensorImpl，
      # 函數內讀到的原張量就被當成常數錄死（TE107）
      rec_args <- function() c(lapply(c(list(p_t), unname(u_list)), \(t) t$detach()), fz)
      chk <- function(tr) {
        a0 <- lapply(args, \(t) t$detach())
        v_e <- as.numeric(torch::with_no_grad(do.call(f_tr, a0))$item())
        v_t <- as.numeric(torch::with_no_grad(do.call(tr, a0))$item())
        is.finite(v_t) && abs(v_e - v_t) <= 1e-10 * max(1, abs(v_e))
      }
      ver <- mode_cache$frozen_ver %||% 0L
      if (!identical(jit_cache$tape_key, key)) {
        jit_cache$tape_key <- key
        jit_cache$tape_ver <- ver
        jit_cache$tape_n_ok <- 0L
        jit_cache$tape <- jtp_trace(f_tr, rec_args(), check = chk)
      } else if (!identical(jit_cache$tape_ver, ver) && !is.null(jit_cache$tape)) {
        jit_cache$tape_ver <- ver
        # 中心是 tape 的輸入（TE107），換中心不必重錄。前 tape_recheck 次換中心仍用 eager 驗一次，都通過後就信任這卷 tape
        # （TE116：型 c 一次 MAP 換中心約 34 次，每次都差 0，驗證本身卻要整段 eager 求值）
        if ((jit_cache$tape_n_ok %||% 0L) < tape_recheck_n()) {
          if (isTRUE(tryCatch(chk(jit_cache$tape), error = function(e) FALSE))) {
            jit_cache$tape_n_ok <- (jit_cache$tape_n_ok %||% 0L) + 1L
          } else {
            if (isTRUE(getOption("jaba.torch.jit_debug"))) message("jaba.torch tape: new centres disagree, re-recording")
            jit_cache$tape_n_ok <- 0L
            jit_cache$tape <- jtp_trace(f_tr, rec_args(), check = chk)
          }
        }
      }
      if (is.null(jit_cache$tape)) return(eval_joint_eager(p_t, u_list))
      do.call(jit_cache$tape, args)
    }
    obj$eval_joint_fn <- function(p_t, u_list = NULL) {
      if (jit_mode() == "off" || onestep_on() || !is.null(mz) || is.null(mode_cache$frozen) ||
          !is_t(p_t) || !all(vapply(u_list, is_t, logical(1)))) {
        return(eval_joint_eager(p_t, u_list))
      }
      nms <- names(u_list)
      if (jit_mode() == "tape") return(eval_joint_tape(p_t, u_list))
      key <- paste(c(mode_cache$frozen_ver %||% 0L, nms,
        vapply(u_list, \(t) paste(t$shape, collapse = "x"), character(1))), collapse = ";")
      if (!identical(jit_cache$key, key)) {
        jit_cache$key <- key
        f_tr <- function(p, ...) {
          ul <- list(...)
          names(ul) <- nms
          eval_joint_eager(p, if (length(ul) > 0L) ul else NULL)
        }
        args <- c(list(p_t$detach()), unname(lapply(u_list, \(t) t$detach())))
        v_e <- as.numeric(torch::with_no_grad(do.call(f_tr, args))$item())
        tr <- jtp_trace(f_tr, args, check = function(tr) {
          v_t <- as.numeric(torch::with_no_grad(do.call(tr, args))$item())
          is.finite(v_t) && abs(v_e - v_t) <= 1e-10 * max(1, abs(v_e))
        })
        jit_cache$fn <- tr
      }
      if (is.null(jit_cache$fn)) return(eval_joint_eager(p_t, u_list))
      do.call(jit_cache$fn, c(list(p_t), unname(u_list)))
    }
    if (is.null(mz) && !is.null(q_batch_map)) {
      louis_cache <- new.env(parent = emptyenv())
      # 拆成兩段（TE88）：前向段（求值、錄製取值與閉式局部導數，不用 autograd，可追蹤）與組裝段（plan、B、C、H_prior，
      # 會用 autograd）。fw = 前向段結果時跳過前向；forward_only = TRUE 只回傳前向段
      # 外層對數密度（隨機效果的先驗與超參數先驗）與求值環境。追蹤時這段另外直譯重算（TE88）：H_prior 要對 outer_ll
      # 做兩次反傳，若 outer_ll 是追蹤模組的輸出，反傳會跑整個模組的反向圖（含求積分那一大段）
      # 只重算 H_prior 需要的外層步驟：牽涉隨機效果的隨機步驟，加上它們（遞移）用到的確定性步驟；其餘步驟對 u 的二階導數是 0
      louis_u_steps <- function(u_names) {
        st_vars <- function(sp) unique(c(sp$target, all.vars(sp$lhs), unlist(lapply(sp$args, all.vars)), all.vars(sp$rhs)))
        vs <- lapply(outer_steps, st_vars)
        typ <- vapply(outer_steps, \(sp) sp$type %||% "", character(1))
        sel <- (typ == "stoch" & vapply(vs, \(v) any(u_names %in% v), logical(1))) | !(typ %in% c("stoch", "determ"))
        need <- unique(unlist(vs[sel]))
        for (i in rev(seq_along(outer_steps))) {
          if (!sel[i] && typ[i] == "determ" && outer_steps[[i]]$target %in% need) {
            sel[i] <- TRUE
            need <- unique(c(need, vs[[i]]))
          }
        }
        outer_steps[sel]
      }
      louis_outer <- function(p_t, u_list, steps = outer_steps) {
        up <- prog$unpack(p_t)
        base_env <- new.env(parent = static_parent)
        for (v in names(up$ph)) {
          dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
          base_env[[v]] <- jtp_arr(up$ph[[v]], dims)
        }
        for (v in names(u_list)) {
          dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
          base_env[[v]] <- jtp_arr(u_list[[v]], dims)
        }
        outer_ll <- tt(0)
        for (sp in steps) {
          lp <- torch_prog_eval_step(sp, base_env, dists, ir)
          if (!is.null(lp)) {
            outer_ll <- outer_ll + torch::torch_sum(lp)
            if (sp$trunc_add != 0) outer_ll <- outer_ll + sp$trunc_add
          }
        }
        list(up = up, env = base_env, outer_ll = outer_ll)
      }
      # 先驗 Hessian H_prior（g_pr = ∂(−outer_ll)/∂u；利用 ul_info 區塊著色，最多 d_b 次反傳；對角先驗僅 1 次）
      louis_h_prior <- function(g_pr, u_t, K, ul_info, create_graph) {
        if (is_undefined_tensor(g_pr)) return(torch::torch_zeros(c(K, K), dtype = dt64()))
        if (!is.null(ul_info) && ul_info$max_blk == 1L) {
          h_d <- torch::autograd_grad(torch::torch_sum(g_pr), u_t,
            create_graph = create_graph, retain_graph = TRUE)[[1L]]
          return(torch::torch_diag(h_d))
        }
        if (!is.null(ul_info) && ul_info$max_blk <= 16L) {
          H_pr_flat <- torch::torch_zeros(K * K, dtype = dt64())
          for (cid in seq_len(ul_info$max_blk)) {
            c_info <- ul_info$colors[[cid]]
            h_c <- torch::autograd_grad(torch::torch_sum(g_pr$index_select(1L, c_info$idx_t)), u_t,
              create_graph = create_graph, retain_graph = TRUE)[[1L]]
            H_pr_flat <- H_pr_flat$index_add(1L, c_info$flat_idx_t, h_c$index_select(1L, c_info$row_idx_t))
          }
          return(H_pr_flat$view(c(K, K)))
        }
        pr_cols <- lapply(seq_len(K), \(j) {
          torch::autograd_grad(g_pr[j], u_t,
            create_graph = create_graph, retain_graph = TRUE)[[1L]]
        })
        torch::torch_stack(pr_cols, dim = 2L)
      }
      louis_core <- function(p_t, u_list, u_t, rnd_specs, K, ul_info = NULL, create_graph = FALSE, fw = NULL, forward_only = FALSE) {
        # 建立每個 random 變數的 flat -> global k (1..K) 查詢表（只建一次）
        if (is.null(louis_cache$kmap)) {
          km <- list()
          for (v in names(rnd_specs)) {
            sp_v <- rnd_specs[[v]]
            arr_k <- integer(sp_v$n_tot)
            arr_k[sp_v$idx_v] <- as.integer(sp_v$sl_pos_t$to(device = "cpu"))
            km[[v]] <- tl(arr_k)
          }
          louis_cache$kmap <- km
        }
        kmap <- louis_cache$kmap

        if (is.null(fw)) {
        ob <- louis_outer(p_t, u_list)
        up <- ob$up
        base_env <- ob$env
        outer_ll <- ob$outer_ll

        # 為單位求積步驟掛上錄製器與閉式局部導數攔截器（dtppcm / dbern_logit 零 autograd_grad）
        rec <- new.env(parent = emptyenv())
        rec$n <- 0L
        rec$entries <- list()
        rec$cur_step <- 0L
        rec$cur_sp <- NULL
        rec$step_qu <- list()
        rec$step_lp <- list()
        rec$step_analytic <- list()
        rec$bare <- FALSE
        for (v in names(u_list)) {
          dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
          base_env[[v]] <- jtp_arr(u_list[[v]], dims, rec = rec, vname = v)
        }

        louis_dists <- dists
        # 閉式局部導數：dtppcm(..., disc = exp(la[i, ]))
        louis_dists$dtppcm <- function(x, eta, cut, disc) {
          sp <- rec$cur_sp
          sid <- rec$cur_step
          n_before <- rec$n
          et <- if (is_t(eta)) eta else tt(eta)
          b_t <- if (is_t(cut)) cut else tt(cut)
          a_t <- if (is_t(disc)) disc else tt(disc)
          n_after <- rec$n
          is_exp_disc <- !is.null(sp) && is.call(sp$args$disc) && identical(sp$args$disc[[1L]], as.name("exp"))
          # 引數在呼叫前就已求值，n_after − n_before 是 0：直接數這一步的取值，並要求順序是 cut、disc 的隨機效果
          # 且 eta 不含隨機效果（TE90，與 dbern_logit 的 TE88 同一個錯）
          step_vn <- if (n_after > n_before) NULL else
            unlist(lapply(rec$entries, \(e) if (identical(e$step, sid)) e$vname))
          rnd_nm <- names(u_list)
          ok_ent <- if (is.null(step_vn)) (n_after - n_before) == 2L else
            length(step_vn) == 2L && !is.null(sp) &&
              identical(step_vn[1L], intersect(all.vars(sp$args$cut), rnd_nm)[1L]) &&
              identical(step_vn[2L], intersect(all.vars(sp$args$disc), rnd_nm)[1L]) &&
              !any(rnd_nm %in% all.vars(sp$args$eta))
          if (is_exp_disc && ok_ent && b_t$ndim == 2L && a_t$ndim == 2L &&
              identical(as.integer(b_t$shape), as.integer(a_t$shape))) {
            n_r <- b_t$shape[1L]
            H <- b_t$shape[2L]
            xi <- if (is_t(x)) x$to(dtype = torch::torch_long()) else tl(as.integer(x))
            ckey <- paste0("tp_", sid)
            if (is.null(louis_cache[[ckey]])) {
              max_mat <- outer(seq_len(H), seq_len(H), pmax)
              louis_cache[[ckey]] <- list(
                Y = (xi$unsqueeze(2L) > tl(seq_len(H))$unsqueeze(1L))$to(dtype = dt64()),
                max_idx = tl(as.integer(t(max_mat))),
                eye_H = torch::torch_eye(H, dtype = dt64())$unsqueeze(1L),
                z0 = torch::torch_zeros(c(n_r, 1L), dtype = dt64())
              )
            }
            cc <- louis_cache[[ckey]]
            u_mat <- a_t * (et$unsqueeze(2L) - b_t)
            z_pos <- torch::torch_cumsum(u_mat, dim = 2L)
            z_all <- torch::torch_cat(list(cc$z0, z_pos), dim = 2L)
            lse <- torch::torch_logsumexp(z_all, dim = 2L)
            lp <- torch::torch_sum(cc$Y * u_mat, dim = 2L) - lse
            P_tail <- torch::nnf_softmax(z_all, dim = 2L)[, 2L:(H + 1L)]
            T_mat <- torch::torch_flip(torch::torch_cumsum(torch::torch_flip(P_tail, dims = 2L), dim = 2L), dims = 2L)
            g_u <- cc$Y - T_mat
            T_max <- T_mat$index_select(2L, cc$max_idx)$view(c(n_r, H, H))
            H_u <- -(T_max - T_mat$unsqueeze(3L) * T_mat$unsqueeze(2L))
            g_b <- -a_t * g_u
            g_la <- u_mat * g_u
            S_bb <- (a_t$unsqueeze(3L) * a_t$unsqueeze(2L)) * H_u
            S_lala <- (u_mat$unsqueeze(3L) * u_mat$unsqueeze(2L)) * H_u + cc$eye_H * g_la$unsqueeze(3L)
            S_bla <- -(a_t$unsqueeze(3L) * u_mat$unsqueeze(2L)) * H_u + cc$eye_H * g_b$unsqueeze(3L)
            S_lab <- S_bla$transpose(2L, 3L)
            if (isTRUE(getOption("jaba.torch.jit_debug"))) message("louis: dtppcm closed form, step ", sid)
            rec$step_analytic[[as.character(sid)]] <- list(
              g_list = list(g_b, g_la),
              S_blocks = list(list(S_bb, S_bla), list(S_lab, S_lala))
            )
            return(lp)
          }
          dists$dtppcm(x, et, b_t, a_t)
        }
        # 閉式局部導數：dbern_logit，eta 對這一步錄到的每筆 ψ 取值都是線性（TE116 起推廣，原本只接 eta = 其餘 − u[idx]）。
        # eta = rest + Σ_j c_j·v_j，v_j 是第 j 筆取值（u[idx] 或展開的純量 u），c_j 是同一項裡其他因子的乘積（不含 ψ）。
        # ∂lp/∂v_j = (x − p)·c_j，∂²lp/∂v_j∂v_k = −p(1 − p)·c_j·c_k。c_j 用運算式在這一步的環境裡重算，不用 autograd
        louis_dists$dbern_logit <- function(x, size = 1, eta) {
          sp <- rec$cur_sp
          sid <- rec$cur_step
          et <- if (is_t(eta)) eta else tt(eta)
          step_vn <- unlist(lapply(rec$entries, \(e) if (identical(e$step, sid)) e$vname))
          lin <- if (!is.null(sp) && length(step_vn) > 0L) louis_linear_plan(sp$args$eta, names(u_list), sr_vars) else NULL
          if (!is.null(lin) && identical(lin$vnames, step_vn) && et$ndim == 1L) {
            xv <- if (is_t(x)) x$to(dtype = dt64()) else tt(as.numeric(x))
            p_hat <- torch::torch_sigmoid(et)
            lp <- xv * et - torch::nnf_softplus(et)
            n_r <- et$numel()
            cs <- lapply(lin$coef, \(cf) {
              v <- if (is.null(cf$expr)) ts(cf$sign) else as_jtp_t(eval(cf$expr, rec$cur_env)) * ts(cf$sign)
              v$reshape(c(-1L))
            })
            if (all(vapply(cs, \(v) v$numel() %in% c(1L, n_r), logical(1)))) {
              resid <- xv - p_hat
              w <- -p_hat * (ts(1) - p_hat)
              g_list <- lapply(cs, \(v) (resid * v)$unsqueeze(2L))
              S_blocks <- lapply(cs, \(va) lapply(cs, \(vb) (w * va * vb)$view(c(n_r, 1L, 1L))))
              if (isTRUE(getOption("jaba.torch.jit_debug"))) message("louis: dbern_logit closed form, step ", sid)
              rec$step_analytic[[as.character(sid)]] <- list(g_list = g_list, S_blocks = S_blocks)
              # lumos_linpred 融合核心（linpred_build）用：這一步的 eta、觀測與各取值的係數（含 θ 的值）
              if (!is_t(size) && length(size) == 1L && identical(as.numeric(size), 1)) {
                rec$step_lin[[as.character(sid)]] <- list(et = et, x = xv, cs = cs,
                  key = paste(deparse(sp$args$eta), collapse = ""))
              }
              return(lp)
            }
          }
          dists$dbern_logit(x, size = size, eta = et)
        }

        res_q <- integrate_class(base_env, dists, rec = rec, eval_dists = louis_dists)
        ll <- outer_ll + torch::torch_sum(res_q$ll_unit)
        if (!is.null(up$jac_t)) ll <- ll + up$jac_t
        f_val <- -ll
        fw <- list(outer_ll = outer_ll, log_post_q = res_q$log_post_q, f_val = f_val, rec = rec, u_all = res_q$u_all)
        if (forward_only) return(fw)
        }
        outer_ll <- fw$outer_ll
        res_q <- list(log_post_q = fw$log_post_q)
        f_val <- fw$f_val
        rec <- fw$rec

        if (isTRUE(rec$bare) || rec$n == 0L) return(NULL)
        entries <- rec$entries
        n_ent <- length(entries)

        # 第一次呼叫時驗證結構並快取靜態散射索引（d_idx_all，以及 b_idx_ana / b_idx_ad），後續零 CPU sync
        if (is.null(louis_cache$plan)) {
          step_ids <- vapply(entries, \(e) e$step, integer(1))
          used_steps <- unique(step_ids)
          k_pos_list <- vector("list", n_ent)
          n_rows_vec <- integer(n_ent)
          n_cols_vec <- integer(n_ent)
          for (ei in seq_len(n_ent)) {
            e <- entries[[ei]]
            shp <- e$val$shape
            qu_s <- rec$step_qu[[e$step]]
            if (is.null(qu_s) || is.null(rec$step_lp[[e$step]])) return(NULL)
            n_r <- qu_s$numel()
            if (!(length(shp) %in% c(1L, 2L)) || shp[1L] != n_r) return(NULL)
            m_c <- if (length(shp) == 1L) 1L else shp[2L]
            kp <- kmap[[e$vname]]$index_select(1L, e$flat$reshape(c(-1L)))
            if (isTRUE(as.logical((kp == 0L)$any()$item()))) return(NULL)
            k_pos_list[[ei]] <- kp$view(c(n_r, m_c))
            n_rows_vec[ei] <- n_r
            n_cols_vec[ei] <- m_c
          }
          step_slots <- list()
          step_ents <- list()
          max_slot <- 0L
          for (sid in used_steps) {
            e_in <- which(step_ids == sid)
            step_ents[[as.character(sid)]] <- e_in
            sl_list <- list()
            for (ei in e_in) {
              for (ci in seq_len(n_cols_vec[ei])) {
                sl_list[[length(sl_list) + 1L]] <- list(e = ei, c = ci)
              }
            }
            step_slots[[as.character(sid)]] <- sl_list
            if (length(sl_list) > max_slot) max_slot <- length(sl_list)
          }
          if (max_slot == 0L || max_slot >= K) return(NULL)

          # 預計算單次融合散射索引 d_idx_all
          d_idx_parts <- lapply(seq_len(n_ent), \(ei) {
            qu_e <- rec$step_qu[[step_ids[ei]]]$unsqueeze(2L)$expand(c(n_rows_vec[ei], n_cols_vec[ei]))
            ((qu_e - 1L) * K + k_pos_list[[ei]])$reshape(c(-1L))
          })
          d_idx_all <- torch::torch_cat(d_idx_parts, dim = 1L)

          # 預計算閉式路徑的單次融合索引 b_idx_ana
          b_idx_ana_parts <- list()
          for (sid in used_steps) {
            e_in <- step_ents[[as.character(sid)]]
            for (a in seq_along(e_in)) {
              k1 <- k_pos_list[[e_in[a]]]$unsqueeze(3L)
              for (b in seq_along(e_in)) {
                k2 <- k_pos_list[[e_in[b]]]$unsqueeze(2L)
                b_idx_ana_parts[[length(b_idx_ana_parts) + 1L]] <- ((k1 - 1L) * K + k2)$reshape(c(-1L))
              }
            }
          }
          b_idx_ana <- torch::torch_cat(b_idx_ana_parts, dim = 1L)

          # 預計算通用 AD 路徑的單次融合索引 b_idx_ad
          b_idx_ad_parts <- list()
          for (sl in seq_len(max_slot)) {
            for (sid in used_steps) {
              sl_list <- step_slots[[as.character(sid)]]
              if (sl <= length(sl_list)) {
                it <- sl_list[[sl]]
                k1 <- k_pos_list[[it$e]][, it$c]
                for (it2 in sl_list) {
                  k2 <- k_pos_list[[it2$e]][, it2$c]
                  b_idx_ad_parts[[length(b_idx_ad_parts) + 1L]] <- (k1 - 1L) * K + k2
                }
              }
            }
          }
          b_idx_ad <- torch::torch_cat(b_idx_ad_parts, dim = 1L)

          louis_cache$plan <- list(
            step_ids = step_ids, used_steps = used_steps,
            step_ents = step_ents, step_slots = step_slots, max_slot = max_slot,
            n_rows_vec = n_rows_vec, n_cols_vec = n_cols_vec,
            k_pos_list = k_pos_list, d_idx_all = d_idx_all,
            b_idx_ana = b_idx_ana, b_idx_ad = b_idx_ad
          )
        }
        pl <- louis_cache$plan
        pi_qn <- torch::nnf_softmax(res_q$log_post_q, dim = 2L)$t()$contiguous()
        pi_qn_flat <- pi_qn$reshape(c(-1L))

        all_analytic <- all(vapply(pl$used_steps, \(sid) !is.null(rec$step_analytic[[as.character(sid)]]), logical(1)))
        if (all_analytic) {
          # 零 autograd_grad 閉式快速路徑（dtppcm / dbern_logit）
          g_flat_parts <- list()
          b_val_parts <- list()
          for (sid in pl$used_steps) {
            ana <- rec$step_analytic[[as.character(sid)]]
            pi_row <- pi_qn_flat$index_select(1L, rec$step_qu[[sid]])
            pi_row3 <- pi_row$view(c(pi_row$numel(), 1L, 1L))
            for (g_e in ana$g_list) g_flat_parts[[length(g_flat_parts) + 1L]] <- g_e$reshape(c(-1L))
            for (a in seq_along(ana$S_blocks)) {
              for (b in seq_along(ana$S_blocks[[a]])) {
                b_val_parts[[length(b_val_parts) + 1L]] <- (ana$S_blocks[[a]][[b]] * pi_row3)$reshape(c(-1L))
              }
            }
          }
          g_cat <- if (length(g_flat_parts) == 1L) g_flat_parts[[1L]] else torch::torch_cat(g_flat_parts, dim = 1L)
          d_flat <- torch::torch_zeros(Q * n_unit * K, dtype = dt64())$index_add(1L, pl$d_idx_all, g_cat)
          b_cat <- if (length(b_val_parts) == 1L) b_val_parts[[1L]] else torch::torch_cat(b_val_parts, dim = 1L)
          B_mat <- torch::torch_zeros(K * K, dtype = dt64())$index_add(1L, pl$b_idx_ana, b_cat)$view(c(K, K))
        } else {
          # 通用 Louis AD 路徑（單次融合散射）
          val_list <- lapply(entries, \(e) e$val)
          lp_data_sum <- Reduce(`+`, lapply(pl$used_steps, \(sid) torch::torch_sum(rec$step_lp[[sid]])))
          g_vals <- torch::autograd_grad(lp_data_sum, val_list, create_graph = TRUE, retain_graph = TRUE)
          g_2d <- lapply(seq_len(n_ent), \(ei) g_vals[[ei]]$reshape(c(pl$n_rows_vec[ei], pl$n_cols_vec[ei])))
          g_cat <- torch::torch_cat(lapply(g_2d, \(t) t$reshape(c(-1L))), dim = 1L)
          d_flat <- torch::torch_zeros(Q * n_unit * K, dtype = dt64())$index_add(1L, pl$d_idx_all, g_cat)

          b_val_parts <- list()
          for (sl in seq_len(pl$max_slot)) {
            sl_terms <- list()
            sl_meta <- list()
            for (sid in pl$used_steps) {
              sl_list <- pl$step_slots[[as.character(sid)]]
              if (sl <= length(sl_list)) {
                it <- sl_list[[sl]]
                sl_terms[[length(sl_terms) + 1L]] <- torch::torch_sum(g_2d[[it$e]][, it$c])
                sl_meta[[length(sl_meta) + 1L]] <- list(sid = sid, e = it$e, c = it$c)
              }
            }
            tot_sl <- Reduce(`+`, sl_terms)
            h_sl <- torch::autograd_grad(tot_sl, val_list,
              create_graph = create_graph, retain_graph = TRUE, allow_unused = TRUE)
            for (mt in sl_meta) {
              sid <- mt$sid
              sl_list <- pl$step_slots[[as.character(sid)]]
              pi_row <- pi_qn_flat$index_select(1L, rec$step_qu[[sid]])
              for (it2 in sl_list) {
                h_e2 <- h_sl[[it2$e]]
                s_row <- if (is_undefined_tensor(h_e2)) {
                  torch::torch_zeros_like(pi_row)
                } else {
                  h_e2$reshape(c(pl$n_rows_vec[it2$e], pl$n_cols_vec[it2$e]))[, it2$c]
                }
                b_val_parts[[length(b_val_parts) + 1L]] <- pi_row * s_row
              }
            }
          }
          B_mat <- torch::torch_zeros(K * K, dtype = dt64())$index_add(1L, pl$b_idx_ad,
            torch::torch_cat(b_val_parts, dim = 1L))$view(c(K, K))
        }

        # Louis C 項：後驗加權的逐單位梯度共變異
        d_qnk <- d_flat$view(c(Q, n_unit, K))
        g_bar <- torch::torch_einsum("qn,qnk->nk", list(pi_qn, d_qnk))
        d_c <- d_qnk - g_bar$unsqueeze(1L)
        d_mat <- d_c$reshape(c(Q * n_unit, K))
        w_vec <- pi_qn$reshape(c(Q * n_unit, 1L))
        C_mat <- torch::torch_matmul((d_mat * w_vec)$t(), d_mat)

        g_pr <- torch::autograd_grad(-outer_ll, u_t, create_graph = TRUE, retain_graph = TRUE, allow_unused = TRUE)[[1L]]
        H_prior <- louis_h_prior(g_pr, u_t, K, ul_info, create_graph)

        H <- H_prior - B_mat - C_mat
        H <- tt(0.5) * (H + H$t())
        list(f = f_val, H = H)
      }
      # 前向段在中心凍結後追蹤（TE88）。第一次呼叫（建 plan、驗證結構）照常直譯；之後同一組中心與形狀只追蹤一次。
      # 追蹤函數把前向段的張量攤平輸出（f、outer_ll、log_post_q、錄製的取值、各步 lp、閉式局部導數），
      # 呼叫時依追蹤當下記下的結構還原 rec，再交給組裝段（autograd 在追蹤之外，對追蹤輸出的中間張量求導可行）。
      # 追蹤點與一個擾動點都比對直譯的 f 與 H，不一致就不用。options(jaba.torch.jit = FALSE) 關掉
      louis_flat <- function(fw) {
        rec <- fw$rec
        out <- list(fw$f_val, fw$outer_ll, fw$log_post_q)
        spec <- list(ent = integer(), lp = integer(), ana = list())
        for (ei in seq_along(rec$entries)) { out[[length(out) + 1L]] <- rec$entries[[ei]]$val; spec$ent <- c(spec$ent, ei) }
        for (sid in seq_along(rec$step_lp)) {
          if (!is.null(rec$step_lp[[sid]])) { out[[length(out) + 1L]] <- rec$step_lp[[sid]]; spec$lp <- c(spec$lp, sid) }
        }
        for (key in names(rec$step_analytic)) {
          ana <- rec$step_analytic[[key]]
          n_g <- length(ana$g_list)
          for (g_e in ana$g_list) out[[length(out) + 1L]] <- g_e
          shp <- lapply(ana$S_blocks, length)
          for (row in ana$S_blocks) for (blk in row) out[[length(out) + 1L]] <- blk
          spec$ana[[key]] <- list(n_g = n_g, shp = unlist(shp))
        }
        # linpred_build 用：每步的 eta、係數與節點 u_all 也當 tape 的輸出
        spec$lin <- list()
        for (key in names(rec$step_lin)) {
          sl <- rec$step_lin[[key]]
          out[[length(out) + 1L]] <- sl$et
          for (v in sl$cs) out[[length(out) + 1L]] <- v
          spec$lin[[key]] <- length(sl$cs)
        }
        spec$u_all <- !is.null(fw$u_all)
        if (spec$u_all) out[[length(out) + 1L]] <- fw$u_all
        list(out = out, spec = spec)
      }
      louis_unflat <- function(tens, spec, rec_tpl) {
        rec <- new.env(parent = emptyenv())
        for (nm in ls(rec_tpl, all.names = TRUE)) rec[[nm]] <- rec_tpl[[nm]]
        i <- 4L
        ents <- rec_tpl$entries
        for (ei in spec$ent) { ents[[ei]]$val <- tens[[i]]; i <- i + 1L }
        rec$entries <- ents
        slp <- rec_tpl$step_lp
        for (sid in spec$lp) { slp[[sid]] <- tens[[i]]; i <- i + 1L }
        rec$step_lp <- slp
        sa <- list()
        for (key in names(spec$ana)) {
          sp_a <- spec$ana[[key]]
          g_list <- lapply(seq_len(sp_a$n_g), \(k) tens[[i + k - 1L]])
          i <- i + sp_a$n_g
          S_blocks <- lapply(sp_a$shp, \(nb) { r <- lapply(seq_len(nb), \(k) tens[[i + k - 1L]]); i <<- i + nb; r })
          sa[[key]] <- list(g_list = g_list, S_blocks = S_blocks)
        }
        rec$step_analytic <- sa
        sl_all <- rec_tpl$step_lin
        for (key in names(spec$lin)) {
          sl <- sl_all[[key]]
          sl$et <- tens[[i]]
          i <- i + 1L
          sl$cs <- lapply(seq_len(spec$lin[[key]]), \(k) tens[[i + k - 1L]])
          i <- i + spec$lin[[key]]
          sl_all[[key]] <- sl
        }
        rec$step_lin <- sl_all
        u_all <- if (isTRUE(spec$u_all)) tens[[i]] else NULL
        list(f_val = tens[[1L]], outer_ll = tens[[2L]], log_post_q = tens[[3L]], rec = rec, u_all = u_all)
      }
      louis_jit <- new.env(parent = emptyenv())
      obj$eval_louis_fn <- function(p_t, u_list, u_t, rnd_specs, K, ul_info = NULL, create_graph = FALSE) {
        core <- function(fw = NULL) louis_core(p_t, u_list, u_t, rnd_specs, K, ul_info = ul_info, create_graph = create_graph, fw = fw)
        if (jit_mode() == "off" || onestep_on() || is.null(mode_cache$frozen) || is.null(louis_cache$plan) ||
            !is_t(p_t) || !is_t(u_t) || !all(vapply(u_list, is_t, logical(1)))) {
          return(core())
        }
        nms <- names(u_list)
        n_u <- length(u_list)
        # tape：中心當輸入（同 eval_joint_tape），key 不含 frozen_ver，中心更新時只在新中心驗一次
        tape <- jit_mode() == "tape"
        fz <- if (tape) frozen_tensors() else list()
        ver <- mode_cache$frozen_ver %||% 0L
        key <- paste(c(if (!tape) ver, nms, paste(u_t$shape, collapse = "x"),
          vapply(u_list, \(t) paste(t$shape, collapse = "x"), character(1)),
          vapply(fz, \(t) paste(t$shape, collapse = "x"), character(1))), collapse = ";")
        recheck <- tape && identical(louis_jit$key, key) && !is.null(louis_jit$fn) && !identical(louis_jit$ver, ver)
        louis_jit$ver <- ver
        # 同 eval_joint_tape：這卷 tape 已在 tape_recheck 次換中心時驗過，就不再驗（TE116）
        if (recheck && (louis_jit$n_ok %||% 0L) >= tape_recheck_n()) recheck <- FALSE
        if (!identical(louis_jit$key, key) || recheck) {
          louis_jit$key <- key
          old_fn <- louis_jit$fn
          louis_jit$fn <- NULL
          louis_jit$u_steps <- louis_u_steps(nms)
          f_tr <- function(p, ut, ...) {
            ul <- list(...)[seq_len(n_u)]
            names(ul) <- nms
            fw <- louis_core(p, ul, ut, rnd_specs, K, ul_info = ul_info, forward_only = TRUE)
            fl <- louis_flat(fw)
            louis_jit$spec <- fl$spec
            louis_jit$rec_tpl <- fw$rec
            fl$out
          }
          mk_args <- function(dp, du) {
            ut <- (u_t$detach() + du)$requires_grad_(TRUE)
            c(list(p_t$detach() + dp, ut), unname(lapply(u_list, \(t) (t$detach() + du)$requires_grad_(TRUE))), fz)
          }
          ul_of <- function(args) {
            ul <- args[2L + seq_len(n_u)]
            names(ul) <- nms
            ul
          }
          via_tr <- function(tr, args) {
            tens <- do.call(tr, args)
            fw <- louis_unflat(tens, louis_jit$spec, louis_jit$rec_tpl)
            ul <- ul_of(args)
            fw$outer_ll <- louis_outer(args[[1L]], ul, louis_jit$u_steps)$outer_ll
            louis_core(args[[1L]], ul, args[[2L]], rnd_specs, K, ul_info = ul_info, create_graph = create_graph, fw = fw)
          }
          via_eager <- function(args) {
            ul <- ul_of(args)
            louis_core(args[[1L]], ul, args[[2L]], rnd_specs, K, ul_info = ul_info, create_graph = create_graph)
          }
          same <- function(a, b) {
            if (isTRUE(getOption("jaba.torch.jit_debug")) && !is.null(a) && !is.null(b)) {
              message(sprintf("jaba.torch jit (Louis): |df| %.3e |dH| %.3e |H| %.3e", abs(as.numeric(a$f$item()) - as.numeric(b$f$item())),
                as.numeric((a$H - b$H)$abs()$max()$item()), as.numeric(a$H$abs()$max()$item())))
            }
            !is.null(a) && !is.null(b) &&
              abs(as.numeric(a$f$item()) - as.numeric(b$f$item())) <= 1e-10 * max(1, abs(as.numeric(a$f$item()))) &&
              as.numeric((a$H - b$H)$abs()$max()$item()) <= 1e-9 * max(1, as.numeric(a$H$abs()$max()$item()))
          }
          safe <- function(expr) tryCatch(torch::with_enable_grad(expr), error = function(e) {
            if (isTRUE(getOption("jaba.torch.jit_debug"))) message("jaba.torch jit (Louis): ", conditionMessage(e))
            NULL
          })
          args <- mk_args(0, 0)
          # 追蹤用不帶 requires_grad 的輸入（最早用帶梯度的輸入時追蹤圖和直譯不一致，可能就是 jtp_trace 說明的 gc 問題，
          # 沒有再回頭驗證）。追蹤出的圖照樣可以對帶梯度的輸入求導，下面用帶梯度的輸入在兩點驗證
          args_plain <- c(list(p_t$detach(), u_t$detach()), unname(lapply(u_list, \(t) t$detach())), fz)
          args2 <- mk_args(0.013, 0.021)
          ref1 <- safe(via_eager(args))
          if (recheck) {
            r_tr <- safe(via_tr(old_fn, args))
            if (same(ref1, r_tr)) {
              louis_jit$fn <- old_fn
              louis_jit$n_ok <- (louis_jit$n_ok %||% 0L) + 1L
              # 這一次也用 tape 算（以前 return(core()) 又做一次 eager）。r_tr 的輸入是 detach 後的副本，
              # 外層梯度要接回原本的 p_t、u_t，所以照常走下面的 tape 呼叫
            } else {
              if (isTRUE(getOption("jaba.torch.jit_debug"))) message("jaba.torch tape (Louis): new centres disagree, re-recording")
            }
          }
          if (is.null(louis_jit$fn)) {
            louis_jit$n_ok <- 0L
            ref2 <- safe(via_eager(args2))
            tr <- torch::with_enable_grad(jtp_trace(f_tr, args_plain, check = function(tr) {
              ok1 <- same(ref1, safe(via_tr(tr, args)))
              ok1 && same(ref2, safe(via_tr(tr, args2)))
            }))
            louis_jit$fn <- tr
          }
        }
        if (is.null(louis_jit$fn)) return(core())
        tens <- do.call(louis_jit$fn, c(list(p_t, u_t), unname(u_list), fz))
        fw <- louis_unflat(tens, louis_jit$spec, louis_jit$rec_tpl)
        fw$outer_ll <- louis_outer(p_t, u_list, louis_jit$u_steps)$outer_ll
        core(fw = fw)
      }

      # ---- lumos_linpred 融合核心（TD83、TE124、TE125）----
      # 中心凍結時，θ 的節點與 log 權重不隨 ψ 變。只要概似是 dbern_logit，而且 eta 對 ψ 線性、每項最多一個 θ 因子
      # （eta = offset + A θ + Σ c ψ[idx] (θ_k 或 1)），內層 Newton 每一步的 f、g、Louis H 就交給 lumos 的 C++ 核心，
      # 不必每步在 (Q × 列) 上跑 torch。每個 φ 點先用一次 Louis 前向（linpred_build）錄下 eta、係數、ψ 索引與節點，
      # 再在 Q 個節點上把係數與其餘部分拆成「常數或 c θ_k」與「offset + A θ」；拆不乾淨（殘差 > 1e-9）就不用。
      # 第一次另外在擾動點對 eval_core 驗一次 f。options(jaba.torch.linpred = FALSE) 關掉，退回 torch
      lp_state <- new.env(parent = emptyenv())
      rv <- function(t) as.array(t$detach()$cpu())
      # Louis 前向：有 Louis tape 時重播 tape（eval_louis_fn 在換中心時會先對直譯驗過），否則直譯
      linpred_forward <- function(p_t, u_list, u_t, rnd_specs, K) {
        if (jit_mode() == "tape") {
          ver <- mode_cache$frozen_ver %||% 0L
          if (is.null(louis_jit$fn) || !identical(louis_jit$ver, ver)) {
            # 只為了錄 tape（或換中心後對直譯重驗），結果不用；組裝段要 autograd，所以輸入要帶梯度
            ul_r <- lapply(u_list, \(t) t$detach()$requires_grad_(TRUE))
            tryCatch(torch::with_enable_grad(obj$eval_louis_fn(p_t$detach(), ul_r, u_t$detach()$requires_grad_(TRUE), rnd_specs, K)),
              error = function(e) NULL)
          }
          if (!is.null(louis_jit$fn) && identical(louis_jit$ver, ver) && !is.null(louis_jit$spec$lin)) {
            fz <- frozen_tensors()
            tens <- torch::with_no_grad(do.call(louis_jit$fn, c(list(p_t, u_t), unname(u_list), fz)))
            return(louis_unflat(tens, louis_jit$spec, louis_jit$rec_tpl))
          }
        }
        torch::with_no_grad(louis_core(p_t, u_list, u_t, rnd_specs, K, forward_only = TRUE))
      }
      linpred_build <- function(p_t, u_list, u_t, rnd_specs, K) {
        fw <- linpred_forward(p_t, u_list, u_t, rnd_specs, K)
        rec <- fw$rec
        if (is.null(fw$u_all) || rec$n == 0L || length(rec$step_lin) == 0L) return(NULL)
        sids <- unique(vapply(rec$entries, \(e) e$step, integer(1)))
        if (!all(as.character(sids) %in% names(rec$step_lin))) return(NULL)
        sls <- rec$step_lin[as.character(sids)]
        if (length(unique(vapply(sls, \(s) s$key, character(1)))) != 1L) return(NULL)
        n_t <- length(sls[[1L]]$cs)
        ents_of <- lapply(sids, \(sid) Filter(\(e) identical(e$step, sid), rec$entries))
        if (any(vapply(ents_of, length, integer(1)) != n_t)) return(NULL)
        cat_t <- function(xs) if (length(xs) == 1L) xs[[1L]] else torch::torch_cat(xs)
        full <- function(v, n) { v <- v$reshape(c(-1L)); if (v$numel() == 1L) v$expand(n) else v }
        n_s <- vapply(sls, \(s) s$et$numel(), numeric(1))
        et_t <- cat_t(lapply(sls, \(s) s$et$reshape(c(-1L))))
        kmap <- louis_cache$kmap
        kk_t <- lapply(seq_len(n_t), \(j) cat_t(lapply(seq_along(sids), \(i) {
          e <- ents_of[[i]][[j]]
          if (e$val$ndim != 1L || e$val$numel() != n_s[i]) stop("linpred: entry shape")
          kmap[[e$vname]]$index_select(1L, e$flat$reshape(c(-1L)))
        })))
        cs_t <- lapply(seq_len(n_t), \(j) cat_t(lapply(seq_along(sls), \(i) full(sls[[i]]$cs[[j]], n_s[i]))))
        # 結構（列順序、單位、ψ 索引、觀測）只依中心與資料，每組中心建一次
        ver <- mode_cache$frozen_ver %||% 0L
        sc <- lp_state$struct
        if (is.null(sc) || !identical(sc$ver, ver) || sc$M != sum(n_s)) {
          qu <- as.integer(rv(cat_t(lapply(sids, \(sid) rec$step_qu[[sid]]))))
          q_of <- (qu - 1L) %/% n_unit + 1L
          cnt <- tabulate(q_of, Q)
          if (any(cnt != cnt[1L]) || cnt[1L] == 0L) return(NULL)
          n_r <- cnt[1L]
          o <- order(q_of, seq_along(q_of))
          unit_m <- matrix(((qu - 1L) %% n_unit + 1L)[o], n_r, Q)
          x_m <- matrix(as.numeric(rv(cat_t(lapply(sls, \(s) full(s$x, s$et$numel())))))[o], n_r, Q)
          if (any(unit_m != unit_m[, 1L]) || any(x_m != x_m[, 1L])) return(NULL)
          term_psi <- matrix(0L, n_r, n_t)
          for (j in seq_len(n_t)) {
            kj <- matrix(as.integer(rv(kk_t[[j]]))[o], n_r, Q)
            if (any(kj != kj[, 1L]) || any(kj[, 1L] < 1L)) return(NULL)
            term_psi[, j] <- kj[, 1L]
          }
          unit_r <- unit_m[, 1L]
          U_all <- fw$u_all
          U_max <- max(unit_r)
          sc <- list(ver = ver, M = sum(n_s), n_r = n_r, perm_t = tl(o), unit_r = unit_r, unit_t = tl(unit_r),
            x_r = x_m[, 1L], x_t = tt(x_m[, 1L]), term_psi = term_psi, kj_t = lapply(seq_len(n_t), \(j) tl(term_psi[, j])),
            U_max = U_max, Th = lapply(seq_len(d_u), \(k) U_all[, , k]$index_select(2L, tl(unit_r))$t()$contiguous()),
            nodes = aperm(rv(U_all)[, seq_len(U_max), , drop = FALSE], c(1L, 3L, 2L)), term_theta = NULL, obj = NULL)
          lp_state$struct <- sc
        }
        n_r <- sc$n_r
        mat_t <- function(v) v$index_select(1L, sc$perm_t)$view(c(Q, n_r))$t()   # (n_r, Q)
        E <- mat_t(et_t)
        psi_t <- u_t$detach()$reshape(c(-1L))
        R <- E
        # 快路徑（TE137）：同一組中心下，拆解方式（各項是常數或 c θ_k）與 offset + A θ 的投影只依節點，
        # 第一次完整拆解並檢查殘差後存起來；之後的 φ 點直接套用，每 check_every 個 φ 點再完整檢查一次
        fz <- sc$fast
        n_chk <- as.integer(getOption("jaba.torch.linpred_check_every", 16L))
        lp_state$n_build <- (lp_state$n_build %||% 0L) + 1L
        use_fast <- !is.null(fz) && length(fz$term_theta) == n_t && n_chk > 0L && (lp_state$n_build %% n_chk) != 0L
        lp_state$last_fast <- use_fast
        if (use_fast) {
          term_theta <- fz$term_theta
          coef_t <- vector("list", n_t)
          for (j in seq_len(n_t)) {
            k <- term_theta[j]
            if (is.na(k)) {
              cj <- cs_t[[j]]$reshape(c(-1L))
              cj <- if (cj$numel() == 1L) cj$expand(n_r) else cj$index_select(1L, fz$perm1)
              coef_t[[j]] <- cj
              R <- R - cj$unsqueeze(2L) * psi_t$index_select(1L, sc$kj_t[[j]])$unsqueeze(2L)
            } else {
              C <- mat_t(cs_t[[j]])
              coef_t[[j]] <- (C * fz$W[[k]])$sum(dim = 2L)
              R <- R - C * psi_t$index_select(1L, sc$kj_t[[j]])$unsqueeze(2L)
            }
          }
          sol_r <- rv(torch::torch_matmul(fz$Pm, R$unsqueeze(3L))$squeeze(3L))
        } else {
          coef_t <- vector("list", n_t)
          term_theta <- rep(NA_integer_, n_t)
          tol_ok <- function(res, scl) as.numeric(res$abs()$max()$item()) <= 1e-10 * scl
          for (j in seq_len(n_t)) {
            C <- mat_t(cs_t[[j]])
            R <- R - C * psi_t$index_select(1L, sc$kj_t[[j]])$unsqueeze(2L)
            scl <- 1 + as.numeric(C$abs()$max()$item())
            if (tol_ok(C - C[, 1:1], scl)) {
              coef_t[[j]] <- C[, 1L]
              next
            }
            for (k in seq_len(d_u)) {
              Th <- sc$Th[[k]]
              ck <- (C * Th)$sum(dim = 2L) / (Th * Th)$sum(dim = 2L)
              if (tol_ok(C - ck$unsqueeze(2L) * Th, scl)) {
                coef_t[[j]] <- ck
                term_theta[j] <- k
                break
              }
            }
            if (is.null(coef_t[[j]])) return(NULL)
          }
          # 其餘部分：逐列在 Q 個節點上配 offset + A θ（正規方程，批次解）
          X <- torch::torch_stack(c(list(torch::torch_ones(c(n_r, Q), dtype = dt64())), sc$Th), dim = 3L)
          XtX <- torch::torch_matmul(X$transpose(2L, 3L), X)
          XtR <- torch::torch_matmul(X$transpose(2L, 3L), R$unsqueeze(3L))
          sol <- torch::linalg_solve(XtX, XtR)
          fit <- torch::torch_matmul(X, sol)$squeeze(3L)
          if (as.numeric((R - fit)$abs()$max()$item()) > 1e-9 * (1 + as.numeric(R$abs()$max()$item()))) return(NULL)
          sol_r <- rv(sol$squeeze(3L))
          if (!is.null(fz) && !identical(fz$term_theta, term_theta)) return(NULL)
          if (is.null(fz)) {
            sc$fast <- list(term_theta = term_theta, perm1 = sc$perm_t[seq_len(n_r)],
              W = lapply(sc$Th, \(Th) Th / (Th * Th)$sum(dim = 2L, keepdim = TRUE)),
              Pm = torch::linalg_solve(XtX, X$transpose(2L, 3L)))
            lp_state$struct <- sc
          }
        }
        # θ 的 log 權重：log_post_q 扣掉這一步在 ψ_ref 的概似（含 θ 先驗、求積權重、適應性尺度與其他不含 ψ 的步驟）
        ll <- sc$x_t$unsqueeze(2L) * E - torch::nnf_softplus(E, threshold = 1e6)
        LL <- torch::torch_zeros(c(n_unit, Q), dtype = dt64())$index_add(1L, sc$unit_t, ll)
        lw_t <- fw$log_post_q - LL
        U_max <- sc$U_max
        tail_c <- if (U_max < n_unit) as.numeric(torch::torch_logsumexp(lw_t[(U_max + 1L):n_unit, , drop = FALSE], dim = 2L)$sum()$item()) else 0
        lw <- t(rv(lw_t[seq_len(U_max), , drop = FALSE]))
        if (is.null(sc$obj) || !identical(sc$term_theta, term_theta)) {
          sc$obj <- lumos::lumos_linpred(sc$x_r, sc$unit_r, "bernoulli_logit", term_psi = sc$term_psi,
            term_theta = term_theta, n_psi = K, K = d_u, Q = Q)
          sc$term_theta <- term_theta
          lp_state$struct <- sc
        }
        st <- list(obj = sc$obj, nodes = sc$nodes, lw = lw, offset = sol_r[, 1L], A = sol_r[, -1L, drop = FALSE],
          coef = do.call(cbind, lapply(coef_t, rv)), tail = tail_c)
        # 自我檢查：核心在 ψ_ref 的 Σ_u log ∫ 要等於 log_post_q 逐單位 logsumexp 的和
        # （第一次就好：結構與拆解方式定了之後，log_post_q 與 lw 的關係是代數恆等）
        if (!isTRUE(lp_state$verified)) {
          psi <- as.numeric(rv(psi_t))
          f_k <- lumos::lumos_linpred_fgh(st$obj, psi, st$nodes, st$lw, st$offset, st$A, st$coef, need = 0L)$f + tail_c
          f_ref <- as.numeric(torch::torch_logsumexp(fw$log_post_q, dim = 2L)$sum()$item())
          if (!is.finite(f_k) || abs(f_k - f_ref) > 1e-9 * (1 + abs(f_ref))) return(NULL)
        }
        st
      }
      # 外層（ψ 的先驗）在 ψ 上的 f、g、H。torch 求值
      linpred_outer_t <- function(p_d, u_t, split_u, u_steps, ul_info) {
        torch::with_enable_grad({
          u_r <- u_t$detach()$requires_grad_(TRUE)
          ob <- louis_outer(p_d, split_u(u_r), u_steps)
          g_pr <- torch::autograd_grad(-ob$outer_ll, u_r, create_graph = TRUE, retain_graph = TRUE, allow_unused = TRUE)[[1L]]
          H_pr <- louis_h_prior(g_pr, u_r, u_r$numel(), ul_info, FALSE)
          g_pr <- if (is_undefined_tensor(g_pr)) torch::torch_zeros_like(u_r) else g_pr
          list(f = as.numeric(ob$outer_ll$item()), g = -as.numeric(rv(g_pr)), H = -rv(H_pr))
        })
      }
      linpred_eval <- function(p_t, u_t, split_u, need, ul_info = NULL) {
        st <- lp_state$cur
        psi <- as.numeric(rv(u_t))
        r <- lumos::lumos_linpred_fgh(st$obj, psi, st$nodes, st$lw, st$offset, st$A, st$coef, need = min(need, 2L))
        if (!is.null(st$quad)) {
          # 外層在 ψ 上恰好是二次式（prep 時驗過）：outer_ll = f0 + g0'd + d'H0 d / 2
          qd <- st$quad
          d <- psi - qd$psi0
          Hd <- as.numeric(qd$H0 %*% d)
          ll <- qd$f0 + sum(qd$g0 * d) + 0.5 * sum(d * Hd) + r$f + st$tail + st$c_phi
          out <- list(f = tt(-ll))
          if (need >= 1L) out$g <- tt(-(qd$g0 + Hd + r$g))$reshape(u_t$shape)
          if (need >= 2L) {
            H <- -(qd$H0 + r$H)
            out$H <- tt(0.5 * (H + t(H)))
          }
          return(out)
        }
        p_d <- p_t$detach()
        # 只重算牽涉 ψ 的外層步驟；只含 φ 的外層項與 Jacobian 在 prep 時算好（st$c_phi）
        # tt()：R 純量直接加 float64 張量會先變 float32
        if (need == 0L) {
          ob <- torch::with_no_grad(louis_outer(p_d, split_u(u_t$detach()), st$u_steps))
          return(list(f = (-(ob$outer_ll + tt(r$f + st$tail + st$c_phi)))$detach()))
        }
        torch::with_enable_grad({
          u_r <- u_t$detach()$requires_grad_(TRUE)
          ob <- louis_outer(p_d, split_u(u_r), st$u_steps)
          ll <- ob$outer_ll + tt(r$f + st$tail + st$c_phi)
          g_pr <- torch::autograd_grad(-ob$outer_ll, u_r, create_graph = need >= 2L, retain_graph = TRUE, allow_unused = TRUE)[[1L]]
          g_pr <- if (is_undefined_tensor(g_pr)) torch::torch_zeros_like(u_r) else g_pr
          out <- list(f = (-ll)$detach(), g = (g_pr$detach() - tt(r$g))$reshape(u_t$shape))
          if (need >= 2L) {
            H_pr <- louis_h_prior(g_pr, u_r, length(psi), ul_info, FALSE)$detach()
            H <- H_pr - tt(r$H)
            out$H <- tt(0.5) * (H + H$t())
          }
        })
        out
      }
      obj$linpred <- list(
        # 自適應求積的中心還沒凍結（核心因此不能用）時回傳 TRUE。內層 find_mode 會先在 ψ 起點凍結中心再求眾數，
        # 和 torch 路徑第一次求值時凍結的位置相同，但整個 Newton 都能走核心（TE145：不然第一次求眾數走 torch 的
        # Louis，記憶體約是列數 × 節點 × ψ 維度）
        needs_centres = function() {
          isTRUE(getOption("jaba.torch.linpred", TRUE)) && !isTRUE(lp_state$off) &&
            isTRUE(adaptive) && is.null(mode_cache$frozen)
        },
        # 每個 φ 點（與每組凍結中心）準備一次。回傳 TRUE 表示這個 φ 點可以用 linpred_eval
        prep = function(p_t, u_t, split_u, rnd_specs, K, ul_info = NULL) {
          if (!isTRUE(getOption("jaba.torch.linpred", TRUE)) || isTRUE(lp_state$off)) return(FALSE)
          if (isTRUE(adaptive) && is.null(mode_cache$frozen)) return(FALSE)
          key <- c(as.numeric(rv(p_t)), mode_cache$frozen_ver %||% 0L)
          if (identical(lp_state$key, key)) return(!is.null(lp_state$cur))
          u_d <- u_t$detach()
          dbg <- isTRUE(getOption("jaba.torch.jit_debug"))
          cur <- tryCatch(linpred_build(p_t$detach(), split_u(u_d), u_d, rnd_specs, K), error = function(e) {
            if (dbg) message("jaba.torch linpred: ", conditionMessage(e))
            NULL
          })
          if (!is.null(cur)) {
            ul_d <- split_u(u_d)
            cur$u_steps <- louis_u_steps(names(ul_d))
            ob_all <- torch::with_no_grad(louis_outer(p_t$detach(), ul_d))
            jac <- if (is.null(ob_all$up$jac_t)) 0 else as.numeric(ob_all$up$jac_t$sum()$item())
            # 外層在 ψ 上是否恰好二次（常態先驗）：第一次在兩點比 H 與 g、第三點比 f；之後每個 φ 只比第三點的 f。
            # 成立就改用二次式，內層每步不跑 torch
            o0 <- tryCatch(linpred_outer_t(p_t$detach(), u_d, split_u, cur$u_steps, ul_info), error = function(e) NULL)
            cur$quad <- if (!is.null(o0) && !isFALSE(lp_state$quad_ok)) tryCatch({
              psi0 <- as.numeric(rv(u_d))
              ok <- TRUE
              if (is.null(lp_state$quad_ok)) {
                d1 <- 0.1 * cos(seq_along(psi0))
                o1 <- linpred_outer_t(p_t$detach(), u_d + tt(d1)$reshape(u_d$shape), split_u, cur$u_steps, ul_info)
                ok <- max(abs(o1$H - o0$H)) <= 1e-12 * (1 + max(abs(o0$H))) &&
                  max(abs(o1$g - (o0$g + o0$H %*% d1))) <= 1e-10 * (1 + max(abs(o0$g)))
              }
              # 第三點的 f 檢查跟著 linpred_build 的抽查走：快路徑的 φ 點不做
              if (!(isTRUE(lp_state$quad_ok) && isTRUE(lp_state$last_fast))) {
                d2 <- -0.07 * sin(2 * seq_along(psi0))
                f2 <- as.numeric(torch::with_no_grad(louis_outer(p_t$detach(), split_u(u_d + tt(d2)$reshape(u_d$shape)), cur$u_steps))$outer_ll$item())
                ok <- ok && abs(f2 - (o0$f + sum(o0$g * d2) + 0.5 * sum(d2 * (o0$H %*% d2)))) <= 1e-10 * (1 + abs(o0$f))
              }
              lp_state$quad_ok <- ok
              if (ok) list(psi0 = psi0, f0 = o0$f, g0 = o0$g, H0 = o0$H)
            }, error = function(e) NULL)
            f_u <- if (!is.null(o0)) o0$f else as.numeric(torch::with_no_grad(louis_outer(p_t$detach(), ul_d, cur$u_steps))$outer_ll$item())
            cur$c_phi <- as.numeric(ob_all$outer_ll$item()) - f_u + jac
          }
          lp_state$key <- key
          lp_state$cur <- cur
          if (is.null(cur)) {
            if (dbg) message("jaba.torch linpred: not eligible, using torch")
            lp_state$off <- TRUE
            return(FALSE)
          }
          if (!isTRUE(lp_state$verified)) {
            # 第一次：在擾動點對 eval_core（torch 直譯）驗 f，獨立於 linpred_build 的自我檢查
            u2 <- u_d + tt(0.01 * sin(seq_len(u_d$numel())))$reshape(u_d$shape)
            f_ref <- as.numeric(torch::with_no_grad(eval_core(p_t$detach(), split_u(u2))$nll)$item())
            f_k <- as.numeric(linpred_eval(p_t, u2, split_u, 0L)$f$item())
            if (dbg) message(sprintf("jaba.torch linpred: verify |df| %.3e", abs(f_k - f_ref)))
            if (!is.finite(f_k) || abs(f_k - f_ref) > 1e-9 * (1 + abs(f_ref))) {
              lp_state$off <- TRUE
              lp_state$cur <- NULL
              return(FALSE)
            }
            lp_state$verified <- TRUE
          }
          TRUE
        },
        eval = linpred_eval,
        # report 的 TMC 修正：外層在 ψ 上是二次式時（先驗的三階為零），H 與 tr(H⁻¹ ∂_j H) 都由核心算。
        # 回傳 list(H, tr)，tr 只含概似部分；不合用時回傳 NULL，report 走 torch
        tmc = function(p_t, u_t) {
          st <- lp_state$cur
          if (is.null(st) || is.null(st$quad)) return(NULL)
          psi <- as.numeric(rv(u_t))
          r2 <- lumos::lumos_linpred_fgh(st$obj, psi, st$nodes, st$lw, st$offset, st$A, st$coef, need = 2L)
          H <- -(st$quad$H0 + r2$H)
          H <- 0.5 * (H + t(H))
          Ainv <- tryCatch(chol2inv(chol(H)), error = function(e) NULL)
          if (is.null(Ainv)) return(NULL)
          r3 <- lumos::lumos_linpred_fgh(st$obj, psi, st$nodes, st$lw, st$offset, st$A, st$coef, need = 3L, Ainv = Ainv)
          list(H = H, Ainv = Ainv, tr = r3$tr)
        },
        active = function() !isTRUE(lp_state$off)
      )
    }
  }
  obj
}

# Louis 的 dbern_logit 閉式：把 eta 的運算式拆成帶號的項，每項是因子的乘積。每項最多一個因子含 ψ 變數，
# 而且那個因子就是取值本身（u、u[idx] 或 jtp_slice(u, ...)，索引不含 ψ 與 θ）。回傳依求值順序（由左到右）的
# 變數名 vnames 與各取值的係數 coef（expr = 其他因子的乘積，NULL 表示 1；sign = ±1）。不合就回傳 NULL
louis_linear_plan <- function(e, rnd_nm, sr_v) {
  terms <- list()
  add_terms <- function(z, sg) {
    if (is.call(z) && identical(z[[1L]], as.name("(")) && length(z) == 2L) return(add_terms(z[[2L]], sg))
    if (is.call(z) && identical(z[[1L]], as.name("+")) && length(z) == 3L) {
      add_terms(z[[2L]], sg)
      return(add_terms(z[[3L]], sg))
    }
    if (is.call(z) && identical(z[[1L]], as.name("-")) && length(z) == 3L) {
      add_terms(z[[2L]], sg)
      return(add_terms(z[[3L]], -sg))
    }
    if (is.call(z) && identical(z[[1L]], as.name("-")) && length(z) == 2L) return(add_terms(z[[2L]], -sg))
    terms[[length(terms) + 1L]] <<- list(expr = z, sign = sg)
  }
  add_terms(e, 1)
  factors_of <- function(z) {
    if (is.call(z) && identical(z[[1L]], as.name("(")) && length(z) == 2L) return(factors_of(z[[2L]]))
    if (is.call(z) && identical(z[[1L]], as.name("*")) && length(z) == 3L) return(c(factors_of(z[[2L]]), factors_of(z[[3L]])))
    list(z)
  }
  is_access <- function(f) {
    if (is.symbol(f)) return(as.character(f) %in% rnd_nm)
    if (!is.call(f) || length(f) < 3L) return(FALSE)
    head <- f[[1L]]
    if (!(identical(head, as.name("[")) || identical(head, as.name("jtp_slice")))) return(FALSE)
    if (!is.symbol(f[[2L]]) || !(as.character(f[[2L]]) %in% rnd_nm)) return(FALSE)
    rest_vars <- unlist(lapply(as.list(f)[-(1:2)], all.vars))
    !any(c(rnd_nm, sr_v) %in% rest_vars)
  }
  vnames <- character()
  coef <- list()
  for (tm in terms) {
    fs <- factors_of(tm$expr)
    has_rnd <- vapply(fs, \(f) any(rnd_nm %in% all.vars(f)), logical(1))
    if (sum(has_rnd) == 0L) next
    if (sum(has_rnd) > 1L) return(NULL)
    fr <- fs[[which(has_rnd)]]
    if (!is_access(fr)) return(NULL)
    vnames <- c(vnames, as.character(if (is.symbol(fr)) fr else fr[[2L]]))
    others <- fs[!has_rnd]
    cexpr <- if (length(others) == 0L) NULL else Reduce(\(a, b) call("*", a, b), others)
    coef[[length(coef) + 1L]] <- list(expr = cexpr, sign = tm$sign)
  }
  if (length(vnames) == 0L) return(NULL)
  list(vnames = vnames, coef = coef)
}
