# jaba.torch 的 torch 求值器（從 lab/jaba_torch/jt_core.R 搬來，2026-12-07）：jaba 產生的逐單位程式在 R torch
# 上求值，可以按單位分批。密度、變數物件（jpsi、jnode、jphi）同 research/s2/jaba_torch.R；求值器只算一部分的列
# （一批單位的資料列，或全域那幾行），列索引變數（.iN_i、.iN_j）在批次的環境裡換成子集合。
# 只在 control = list(laplace_engine = "torch") 時用到（louis_dispatch() → torch_louis_obj()，R/torch_louis.R）。
# 套件載入時不碰 libtorch：dt64() 是函數，不是頂層常數（沒裝 lantern 時整個套件仍載得起來）。

#' @importFrom torch autograd_grad is_undefined_tensor nnf_softmax nnf_softplus torch_broadcast_tensors
#' @importFrom torch torch_einsum torch_expm1 torch_float64 torch_gather torch_log torch_logsumexp torch_long
#' @importFrom torch torch_matmul torch_sigmoid torch_stack torch_sum torch_tensor torch_zeros torch_zeros_like
#' @importFrom torch with_no_grad torch_get_num_threads torch_set_num_threads
NULL

dt64 <- function() torch_float64()

# fork 安全（TD12 commit 4，已驗證，lab/jaba_torch/fork_autograd.log）：父行程跑過 torch 的反傳（autograd_grad）之後，
# mclapply 的子行程再跑反傳就卡死，父行程 1 個執行緒也一樣。R torch 的反傳在自己的執行緒池裡跑（torch 0.8.1 的 #883），
# fork 只複製呼叫的那個執行緒，池子在子行程裡不存在。torch 引擎的 fn 一定要反傳，所以子行程裡設執行緒數救不了
# （工程組 TD05 第 5 條原本的結論只對「父行程沒反傳過」成立）。做法：這個行程建過 torch 物件（torch_state$used）
# 之後，要 fork 的地方一律改成 1 核，並警告。沒建過（RTMB 路徑）時 cores 原樣回傳，什麼都不碰
# 多元常態的對數密度。共變異不正定時回傳 -Inf（目標函數 +Inf，最佳化器退回這一步），不丟例外（2026-12-15）。
# 失敗時 L 可能含 NaN，直接算再遮掉會讓反傳帶出 NaN：改用單位矩陣算一次有限值，再整體換成 -Inf（梯度為 0）。
# 正定時和以前逐位相同（linalg_cholesky_ex 與 linalg_cholesky 是同一個分解）；info 的檢查和 linalg_cholesky
# 本來就做的錯誤檢查一樣要同步一次
# 共變異數不是正定時對數密度是 -Inf（941b05e）。只用張量運算，不把 info 讀回 R 分支，所以 lumos_tape
# 的錄製不會因為依賴輸入的值回到 R 而失敗（P5）。先在不帶梯度的副本上分解只取 info；壞的那幾批把共變異數
# 換成單位矩陣再分解（部分分解的 L 反傳會給 NaN 梯度），求值後換成 -Inf，梯度是 0
t_mnorm_safe <- function(xv, mv, cv) {
  bad <- torch::linalg_cholesky_ex(cv$detach())$info != 0L
  k <- cv$size(-1L)
  eye <- torch::torch_eye(k, dtype = cv$dtype, device = cv$device)$expand_as(cv)
  bad_m <- bad$reshape(c(bad$shape, 1L, 1L))
  ch <- torch::linalg_cholesky_ex(torch::torch_where(bad_m, eye, cv))
  out <- lumos::td_mnorm_rows(xv, mv, ch$L)
  bad_o <- if (bad$dim() == 0L) bad else bad$reshape(c(bad$shape, rep(1L, max(0L, out$dim() - bad$dim()))))
  torch::torch_where(bad_o, torch::torch_tensor(-Inf, dtype = out$dtype, device = out$device), out)
}

torch_state <- new.env(parent = emptyenv())
torch_state$used <- FALSE
torch_cores <- function(cores, caller) {
  if (cores > 1 && isTRUE(torch_state$used)) {
    warning(caller, ": cores = ", cores, " is not used after laplace_engine = \"torch\" in this R session ",
      "(forked processes hang in torch's autograd); running on 1 core", call. = FALSE)
    return(1L)
  }
  cores
}
# 任務 Z1b（研究組 taskZ5/z5_uaf4.R，緊急）：R torch 0.17 的 torch_tensor(<R 矩陣>, dtype = float64) 在矩陣有一維
# 是 1 時（轉置後剛好連續）不複製，張量借用 R 的記憶體；暫存矩陣被 GC 回收後張量變成垃圾值。一律 $clone()，
# 讓張量擁有自己的記憶體（呼叫點都經過這兩個函數，不逐個改）
tt <- function(x) torch_tensor(x, dtype = dt64())$clone()
tl <- function(x) torch_tensor(as.integer(x), dtype = torch_long())$clone()
# 追蹤 f(...)，回傳通過 check(fn) 的可呼叫函數，或 NULL（TE88）。R torch 的追蹤有兩個和 gc 有關的問題：
# (1) jit_trace 回傳的 script_function 若在第一次呼叫前發生 gc，之後結果就錯（存檔比對過：圖與常數都沒變），
#     所以追蹤完立刻存檔再 jit_load，載入的 script_module 自己擁有圖與常數，之後不受 R 的 gc 影響；
# (2) 追蹤途中若觸發 gc，錄下的圖偶爾就是錯的（推測是中間張量被回收、位址被重用）。所以追蹤前先 gc 一次，
#     並用 check 驗證，不通過就重新追蹤，最多 tries 次
# 追蹤後端。options(jaba.torch.jit =) "tape"（預設，TE138 起；之前是 FALSE）用 lumos_tape（P5：錄下一次直譯求值呼叫的 aten
# 運算，之後在 C++ 經 dispatcher 重播，自動微分照常）；FALSE 不追蹤；TRUE 或 "torchscript" 用 torch::jit_trace（TE85，已 deprecated）
jit_mode <- function() {
  o <- getOption("jaba.torch.jit", "tape")
  if (identical(o, "tape")) return("tape")
  if (isTRUE(o) || identical(o, "torchscript")) return("torchscript")
  "off"
}
# tape 換中心時用 eager 驗幾次（TE116）。中心是 tape 的輸入，換中心本來不必重錄，驗證是安全網：
# 同一卷 tape 連續通過這麼多次就不再驗。options(jaba.torch.tape_recheck = Inf) 每次都驗（舊行為）
tape_recheck_n <- function() getOption("jaba.torch.tape_recheck", 2L)
jtp_trace <- function(f, args, check = NULL, tries = 3L) {
  debug <- isTRUE(getOption("jaba.torch.jit_debug"))
  if (jit_mode() == "tape") {
    fn <- tryCatch(lumos::lumos_tape(f, args, check = FALSE), error = function(e) {
      if (debug) message("jaba.torch tape: recording failed: ", conditionMessage(e))
      NULL
    })
    if (is.null(fn)) return(NULL)
    ok <- is.null(check) || isTRUE(tryCatch(check(fn), error = function(e) FALSE))
    if (debug) message(sprintf("jaba.torch tape: %d of %d operators replayed (%d folded, %d dropped), check %s",
      attr(fn, "n_ops"), attr(fn, "n_recorded"), attr(fn, "n_folded"), attr(fn, "n_dead"), ok))
    return(if (ok) fn else NULL)
  }
  for (k in seq_len(tries)) {
    invisible(gc(verbose = FALSE))
    tr <- tryCatch(suppressWarnings(do.call(torch::jit_trace, c(list(f), args))), error = function(e) {
      if (debug) message("jaba.torch jit: trace failed: ", conditionMessage(e))
      NULL
    })
    if (is.null(tr)) return(NULL)
    fp <- tempfile(fileext = ".pt")
    m <- tryCatch({
      torch::jit_save(tr, fp)
      torch::jit_load(fp)
    }, error = function(e) {
      if (debug) message("jaba.torch jit: save/load failed: ", conditionMessage(e))
      NULL
    }, finally = unlink(fp))
    if (is.null(m)) return(NULL)
    fn <- local({
      m <- m
      function(...) m(...)
    })
    ok <- is.null(check) || isTRUE(tryCatch(check(fn), error = function(e) FALSE))
    if (debug) message(sprintf("jaba.torch jit: attempt %d check %s", k, ok))
    if (ok) return(fn)
  }
  NULL
}
is_t <- function(v) inherits(v, "torch_tensor")
ts <- function(v) {
  if (is_t(v)) {
    if (v$dtype == dt64()) v else v$to(dtype = dt64())
  } else {
    torch::torch_scalar_tensor(as.numeric(v), dtype = dt64())
  }
}
log2pi <- log(2 * pi)

# ---- torch 版密度（名稱同 jaba 的 vec_dist）----
data_tensor <- function(st, x, long = FALSE) {
  # 純 torch 路徑傳進來的是張量（as_jtp_t）：直接轉型、不進快取
  if (is_t(x)) {
    return(if (long) x$to(dtype = torch_long()) else x$to(dtype = dt64()))
  }
  st$n_x <- st$n_x + 1L
  k <- st$n_x
  ca <- if (k <= length(st$xcache)) st$xcache[[k]]
  if (is.null(ca)) {
    ca <- if (long) tl(x) else tt(as.numeric(x))
    st$xcache[[k]] <- ca
  }
  ca
}

t_logit_pick <- function(st, x, z) {
  zz <- torch_stack(torch_broadcast_tensors(z), dim = -1L)
  lse <- torch_logsumexp(zz, dim = -1L)
  xi <- data_tensor(st, x, long = TRUE)
  shp <- zz$shape
  idx <- xi$view(c(rep(1L, length(shp) - 2L), shp[length(shp) - 1L], 1L))$expand(c(shp[-length(shp)], 1L))
  torch_gather(zz, -1L, idx)$squeeze(-1L) - lse
}

t_pcm_core <- function(st, x, eta, discs, cuts) {
  et <- if (is_t(eta)) eta else tt(eta)
  z <- list(et * ts(0))
  for (k in seq_along(cuts)) {
    dk <- if (is_t(discs[[k]])) discs[[k]] else tt(discs[[k]])
    ck <- if (is_t(cuts[[k]])) cuts[[k]] else tt(cuts[[k]])
    z[[k + 1]] <- z[[k]] + dk * (et - ck)
  }
  t_logit_pick(st, x, z)
}

# 把 (K)、(N, K) 或 (S, N, K) 的張量沿最後一軸拆成 K 個切片
t_cols <- function(v) {
  vt <- if (is_t(v)) v else tt(v)
  if (vt$ndim <= 1L) {
    lapply(seq_len(max(1L, vt$numel())), \(k) vt$reshape(c(-1L))[k])
  } else {
    k_len <- vt$shape[vt$ndim]
    lapply(seq_len(k_len), \(k) vt$select(vt$ndim, k))
  }
}

t_ordlogit_eval <- function(st, x, eta, cuts) {
  et <- if (is_t(eta)) eta else tt(eta)
  cuts <- lapply(cuts, \(ck) if (is_t(ck)) ck else tt(ck))
  k_max <- length(cuts) + 1L
  # 只算觀察到的那一類（TE229）：先取出每列上下兩個切點，log(σ(a) − σ(b)) = a + log(1 − e^(b − a)) − sp(a) − sp(b)。
  # 最低與最高類別用 ∓1000 當缺的那個切點，這時式子正好退化成 −sp(−a) 與 −sp(b)，在倍精度下沒有誤差。
  # 原本的寫法把 k_max 類全部算出來再 gather，節點多時多做 k_max / 1 倍的工。切點帶節點維度時仍走原本的寫法
  if (all(vapply(cuts, \(ck) ck$ndim <= 1L, logical(1)))) {
    xi <- if (is_t(x)) x$to(dtype = torch_long()) else data_tensor(st, x, long = TRUE)
    n_row <- xi$numel()
    if (all(vapply(cuts, \(ck) ck$numel() %in% c(1L, n_row), logical(1)))) {
      big <- torch::torch_full(c(n_row, 1L), 1000, dtype = et$dtype, device = et$device)
      cp <- torch::torch_cat(c(list(-big), lapply(cuts, \(ck) ck$reshape(c(-1L, 1L))$expand(c(n_row, 1L))), list(big)), dim = 2L)
      xr <- xi$reshape(c(n_row, 1L))
      a <- torch_gather(cp, 2L, xr + 1L)$squeeze(2L) - et
      b <- torch_gather(cp, 2L, xr)$squeeze(2L) - et
      d_ba <- b - a
      ok <- d_ba < ts(0)
      lp <- a + lumos::td_log1mexp(torch::torch_where(ok, d_ba, ts(-1))) - nnf_softplus(a) - nnf_softplus(b)
      return(torch::torch_where(ok, lp, ts(-Inf)))
    }
  }
  sp <- function(v) nnf_softplus(v)
  neg_inf <- ts(-Inf)
  neg_one <- ts(-1)
  lp <- vector("list", k_max)
  lp[[1L]] <- -sp(-(cuts[[1L]] - et))
  lp[[k_max]] <- -sp(cuts[[k_max - 1L]] - et)
  if (k_max > 2L) {
    for (k in seq_len(k_max)[-c(1L, k_max)]) {
      a <- cuts[[k]] - et
      b <- cuts[[k - 1L]] - et
      diff_ba <- b - a
      ok_ord <- diff_ba < ts(0)
      diff_safe <- torch::torch_where(ok_ord, diff_ba, neg_one)
      log_diff <- torch::torch_where(ok_ord, lumos::td_log1mexp(diff_safe), neg_inf)
      lp[[k]] <- a + log_diff - sp(a) - sp(b)
    }
  }
  zz <- torch_stack(torch_broadcast_tensors(lp), dim = -1L)
  xi <- if (is_t(x)) x$to(dtype = torch_long()) else data_tensor(st, x, long = TRUE)
  if (zz$ndim == 1L) {
    zz <- zz$unsqueeze(1L)$expand(c(xi$numel(), zz$shape[1L]))
  } else if (zz$ndim == 2L && zz$shape[1L] == 1L && xi$numel() > 1L) {
    zz <- zz$expand(c(xi$numel(), zz$shape[2L]))
  }
  shp <- zz$shape
  idx <- xi$reshape(c(rep(1L, length(shp) - 2L), shp[length(shp) - 1L], 1L))$expand(c(shp[-length(shp)], 1L))
  torch_gather(zz, -1L, idx)$squeeze(-1L)
}

t_ordprobit_eval <- function(st, x, eta, cuts) {
  et <- if (is_t(eta)) eta else tt(eta)
  cuts <- lapply(cuts, \(ck) if (is_t(ck)) ck else tt(ck))
  k_max <- length(cuts) + 1L
  neg_inf <- ts(-Inf)
  one_s <- ts(1)
  lp <- vector("list", k_max)
  lp[[1L]] <- lumos::t_log_ndtr(cuts[[1L]] - et)
  lp[[k_max]] <- lumos::t_log_ndtr(-(cuts[[k_max - 1L]] - et))
  if (k_max > 2L) {
    for (k in seq_len(k_max)[-c(1L, k_max)]) {
      ok_ord <- cuts[[k]] > cuts[[k - 1L]]
      hi_safe <- torch::torch_where(ok_ord, cuts[[k]], cuts[[k - 1L]] + one_s)
      lp_k <- lumos::td_log_ndtr_diff_safe(cuts[[k - 1L]], hi_safe, et, one_s)
      lp[[k]] <- torch::torch_where(ok_ord, lp_k, neg_inf)
    }
  }
  zz <- torch_stack(torch_broadcast_tensors(lp), dim = -1L)
  xi <- if (is_t(x)) x$to(dtype = torch_long()) else data_tensor(st, x, long = TRUE)
  if (zz$ndim == 1L) {
    zz <- zz$unsqueeze(1L)$expand(c(xi$numel(), zz$shape[1L]))
  } else if (zz$ndim == 2L && zz$shape[1L] == 1L && xi$numel() > 1L) {
    zz <- zz$expand(c(xi$numel(), zz$shape[2L]))
  }
  shp <- zz$shape
  idx <- xi$reshape(c(rep(1L, length(shp) - 2L), shp[length(shp) - 1L], 1L))$expand(c(shp[-length(shp)], 1L))
  torch_gather(zz, -1L, idx)$squeeze(-1L)
}

make_t_dist <- function(st) {
  list(
    dnorm = function(x, mean, sd) {
      if (!is_t(x)) x <- data_tensor(st, x)
      mv <- if (is_t(mean)) mean else tt(mean)
      sv <- if (is_t(sd)) sd else tt(sd)
      z <- (x - mv) / sv
      (z * z) * ts(-0.5) - torch_log(sv) - ts(0.5 * log2pi)
    },
    dunif = function(x, min, max) {
      if (!is_t(x)) x <- data_tensor(st, x)
      minv <- if (is_t(min)) min else tt(min)
      maxv <- if (is_t(max)) max else tt(max)
      lp <- x * ts(0) - torch_log(maxv - minv)
      out_bounds <- (x < minv) | (x > maxv) | (maxv <= minv)
      torch::torch_where(out_bounds, ts(-Inf), lp)
    },
    dlnorm = function(x, meanlog, sdlog) {
      if (!is_t(x)) x <- data_tensor(st, x)
      ml <- if (is_t(meanlog)) meanlog else tt(meanlog)
      sl <- if (is_t(sdlog)) sdlog else tt(sdlog)
      pos <- x > ts(0)
      x_safe <- torch::torch_where(pos, x, ts(1))
      lx <- torch_log(x_safe)
      z <- (lx - ml) / sl
      lp <- (z * z) * ts(-0.5) - lx - torch_log(sl) - ts(0.5 * log2pi)
      torch::torch_where(pos, lp, ts(-Inf))
    },
    dexp = function(x, rate) {
      if (!is_t(x)) x <- data_tensor(st, x)
      rt <- if (is_t(rate)) rate else tt(rate)
      lp <- torch_log(rt) - rt * x
      torch::torch_where(x >= ts(0), lp, ts(-Inf))
    },
    dpc_sd = function(x, u, alpha) {
      if (!is_t(x)) x <- data_tensor(st, x)
      uv <- if (is_t(u)) u else tt(u)
      al <- if (is_t(alpha)) alpha else tt(alpha)
      lam <- -torch_log(al) / uv
      lp <- torch_log(lam) - lam * x
      torch::torch_where(x >= ts(0), lp, ts(-Inf))
    },
    dpc_prec = function(x, u, alpha) {
      if (!is_t(x)) x <- data_tensor(st, x)
      uv <- if (is_t(u)) u else tt(u)
      al <- if (is_t(alpha)) alpha else tt(alpha)
      lam <- -torch_log(al) / uv
      pos <- x > ts(0)
      x_safe <- torch::torch_where(pos, x, ts(1))
      sx <- x_safe$sqrt()
      lp <- torch_log(lam * ts(0.5)) - torch_log(x_safe) * ts(1.5) - lam / sx
      torch::torch_where(pos, lp, ts(-Inf))
    },
    dbern_logit = function(x, size = 1, eta) {
      xv <- data_tensor(st, x)
      et <- if (is_t(eta)) eta else tt(eta)
      xv * et - nnf_softplus(et)
    },
    # 二項（logit）：log C(size, x) + x eta - size log(1 + e^eta)；同 RTMB::dbinom_robust（任務 Y：g015、g016、g023）
    dbin_logit = function(x, size, eta) {
      xv <- data_tensor(st, x)
      nv <- data_tensor(st, size)
      et <- if (is_t(eta)) eta else tt(eta)
      lc <- if (is_t(x) || is_t(size)) {
        torch::torch_lgamma(nv + ts(1)) - torch::torch_lgamma(xv + ts(1)) - torch::torch_lgamma(nv - xv + ts(1))
      } else {
        data_tensor(st, lchoose(size, x))
      }
      lc + xv * et - nv * nnf_softplus(et)
    },
    # 部分給分（PCM／GPCM）：cut 是 (K) 或 (N, K)，disc 是純量或 (N)
    dpcm = function(x, eta, cut, disc) {
      cuts <- t_cols(cut)
      dv <- if (is_t(disc)) disc else tt(disc)
      t_pcm_core(st, x, eta, rep(list(dv), length(cuts)), cuts)
    },
    # 兩參數部分給分（TPPCM）：disc 與 cut 都是 (K) 或 (N, K)
    dtppcm = function(x, eta, cut, disc) {
      t_pcm_core(st, x, eta, t_cols(disc), t_cols(cut))
    },
    dtppcm_cols = function(x, eta, ...) {
      a <- list(...)
      h <- length(a) / 2
      t_pcm_core(st, x, eta, a[h + seq_len(h)], a[seq_len(h)])
    },
    dpcm_cols = function(x, eta, disc, ...) {
      cuts <- list(...)
      t_pcm_core(st, x, eta, rep(list(disc), length(cuts)), cuts)
    },
    dcatlogit_cols = function(x, ...) t_logit_pick(st, x, list(...)),
    dordlogit_cols = function(x, eta, ...) {
      t_ordlogit_eval(st, x, eta, list(...))
    },
    dordlogit = function(x, eta, cut) {
      t_ordlogit_eval(st, x, eta, t_cols(cut))
    },
    dbeta = function(x, shape1, shape2) {
      if (!is_t(x)) x <- data_tensor(st, x)
      s1 <- if (is_t(shape1)) shape1 else tt(shape1)
      s2 <- if (is_t(shape2)) shape2 else tt(shape2)
      in_supp <- (x > ts(0)) & (x < ts(1))
      x_safe <- torch::torch_where(in_supp, x, ts(0.5))
      lp <- torch::torch_lgamma(s1 + s2) - torch::torch_lgamma(s1) - torch::torch_lgamma(s2) +
        (s1 - ts(1)) * torch_log(x_safe) + (s2 - ts(1)) * torch_log(ts(1) - x_safe)
      torch::torch_where(in_supp, lp, ts(-Inf))
    },
    ddirch = function(x, alpha) {
      if (!is_t(x)) x <- data_tensor(st, x)
      al <- if (is_t(alpha)) alpha else tt(alpha)
      in_supp <- (x > ts(0)) & (x < ts(1))
      x_safe <- torch::torch_where(in_supp, x, ts(0.5))
      lp <- torch::torch_lgamma(torch_sum(al, dim = -1L)) -
        torch_sum(torch::torch_lgamma(al), dim = -1L) +
        torch_sum((al - ts(1)) * torch_log(x_safe), dim = -1L)
      all_ok <- in_supp$all(dim = -1L)
      torch::torch_where(all_ok, lp, ts(-Inf))
    },
    dgamma = function(x, shape, scale) {
      if (!is_t(x)) x <- data_tensor(st, x)
      sh <- if (is_t(shape)) shape else tt(shape)
      sc <- if (is_t(scale)) scale else tt(scale)
      pos <- x > ts(0)
      x_safe <- torch::torch_where(pos, x, ts(1))
      lp <- -sh * torch_log(sc) - torch::torch_lgamma(sh) + (sh - ts(1)) * torch_log(x_safe) - x_safe / sc
      torch::torch_where(pos, lp, ts(-Inf))
    },
    dbern = function(x, prob) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      pr <- if (is_t(prob)) prob else tt(prob)
      in_01 <- (pr >= ts(0)) & (pr <= ts(1))
      p_safe <- torch::torch_where((pr > ts(0)) & (pr < ts(1)), pr, ts(0.5))
      lp_in <- xv * torch_log(p_safe) + (ts(1) - xv) * torch_log(ts(1) - p_safe)
      lp_p0 <- torch::torch_where(xv == ts(0), ts(0), ts(-Inf))
      lp_p1 <- torch::torch_where(xv == ts(1), ts(0), ts(-Inf))
      lp <- torch::torch_where(pr == ts(0), lp_p0, torch::torch_where(pr == ts(1), lp_p1, lp_in))
      torch::torch_where(in_01, lp, ts(-Inf))
    },
    dpois = function(x, lambda) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      lm <- if (is_t(lambda)) lambda else tt(lambda)
      pos <- lm > ts(0)
      lm_safe <- torch::torch_where(pos, lm, ts(1))
      lp_pos <- xv * torch_log(lm_safe) - lm_safe - torch::torch_lgamma(xv + ts(1))
      lp_zero <- torch::torch_where(xv == ts(0), ts(0), ts(-Inf))
      torch::torch_where(lm < ts(0), ts(-Inf), torch::torch_where(pos, lp_pos, lp_zero))
    },
    dpois_log = function(x, log_lambda) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      ll <- if (is_t(log_lambda)) log_lambda else tt(log_lambda)
      lumos::td_pois_log(xv, ll)
    },
    dbern_probit = function(x, size = 1, eta) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      et <- if (is_t(eta)) eta else tt(eta)
      lumos::td_bern_probit(xv, et)
    },
    dbin_probit = function(x, size, eta) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      nv <- if (is_t(size)) size else tt(size)
      et <- if (is_t(eta)) eta else tt(eta)
      lc <- torch::torch_lgamma(nv + ts(1)) - torch::torch_lgamma(xv + ts(1)) - torch::torch_lgamma(nv - xv + ts(1))
      lc + xv * lumos::t_log_ndtr(et) + (nv - xv) * lumos::t_log_ndtr(-et)
    },
    dbern_cloglog = function(x, size = 1, eta) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      et <- if (is_t(eta)) eta else tt(eta)
      lumos::td_bern_cloglog(xv, et)
    },
    dbin_cloglog = function(x, size, eta) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      nv <- if (is_t(size)) size else tt(size)
      et <- if (is_t(eta)) eta else tt(eta)
      lc <- torch::torch_lgamma(nv + ts(1)) - torch::torch_lgamma(xv + ts(1)) - torch::torch_lgamma(nv - xv + ts(1))
      lp1 <- lumos::td_bern_cloglog(ts(1), et)
      rem <- nv - xv
      ev_safe <- torch::torch_where(rem == ts(0), ts(0), et)
      term2 <- torch::torch_where(rem == ts(0), ts(0), rem * torch::torch_exp(ev_safe))
      lc + xv * lp1 - term2
    },
    dbin = function(x, prob, size) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      nv <- if (is_t(size)) size else tt(size)
      pr <- if (is_t(prob)) prob else tt(prob)
      in_01 <- (pr >= ts(0)) & (pr <= ts(1))
      p_safe <- torch::torch_where((pr > ts(0)) & (pr < ts(1)), pr, ts(0.5))
      lc <- torch::torch_lgamma(nv + ts(1)) - torch::torch_lgamma(xv + ts(1)) - torch::torch_lgamma(nv - xv + ts(1))
      lp_in <- lc + xv * torch_log(p_safe) + (nv - xv) * torch_log(ts(1) - p_safe)
      lp_p0 <- torch::torch_where(xv == ts(0), ts(0), ts(-Inf))
      lp_p1 <- torch::torch_where(xv == nv, ts(0), ts(-Inf))
      lp <- torch::torch_where(pr == ts(0), lp_p0, torch::torch_where(pr == ts(1), lp_p1, lp_in))
      torch::torch_where(in_01, lp, ts(-Inf))
    },
    dnegbin = function(x, prob, size) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      sz <- if (is_t(size)) size else tt(size)
      pr <- if (is_t(prob)) prob else tt(prob)
      in_01 <- (pr > ts(0)) & (pr <= ts(1))
      p_safe <- torch::torch_where((pr > ts(0)) & (pr < ts(1)), pr, ts(0.5))
      lp_in <- torch::torch_lgamma(xv + sz) - torch::torch_lgamma(sz) - torch::torch_lgamma(xv + ts(1)) +
        sz * torch_log(p_safe) + xv * torch_log(ts(1) - p_safe)
      lp_p1 <- torch::torch_where(xv == ts(0), ts(0), ts(-Inf))
      lp <- torch::torch_where(pr == ts(1), lp_p1, lp_in)
      torch::torch_where(in_01, lp, ts(-Inf))
    },
    dinvgamma = function(x, shape, rate) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      sh <- if (is_t(shape)) shape else tt(shape)
      rt <- if (is_t(rate)) rate else tt(rate)
      pos <- xv > ts(0)
      x_safe <- torch::torch_where(pos, xv, ts(1))
      sc <- ts(1) / rt
      lp <- sh * torch_log(sc) - torch::torch_lgamma(sh) - (sh + ts(1)) * torch_log(x_safe) - sc / x_safe
      torch::torch_where(pos, lp, ts(-Inf))
    },
    dloglik = function(x, ll) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      lv <- if (is_t(ll)) ll else tt(ll)
      lv + xv * ts(0)
    },
    dt = function(x, df, mu, sigma) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      dfv <- if (is_t(df)) df else tt(df)
      mv <- if (is_t(mu)) mu else tt(mu)
      sv <- if (is_t(sigma)) sigma else tt(sigma)
      z <- (xv - mv) / sv
      torch::torch_lgamma((dfv + ts(1)) * ts(0.5)) - torch::torch_lgamma(dfv * ts(0.5)) -
        torch_log(dfv * ts(pi)) * ts(0.5) - (dfv + ts(1)) * ts(0.5) * torch::torch_log1p((z * z) / dfv) - torch_log(sv)
    },
    dweib = function(x, shape, scale) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      sh <- if (is_t(shape)) shape else tt(shape)
      sc <- if (is_t(scale)) scale else tt(scale)
      pos <- xv > ts(0)
      x_safe <- torch::torch_where(pos, xv, ts(1))
      u_safe <- x_safe / sc
      lp_pos <- torch_log(sh) - torch_log(sc) + (sh - ts(1)) * torch_log(u_safe) - u_safe^sh
      lp_zero <- torch::torch_where(sh == ts(1), -torch_log(sc),
        torch::torch_where(sh > ts(1), ts(-Inf), ts(Inf)))
      torch::torch_where(xv < ts(0), ts(-Inf), torch::torch_where(pos, lp_pos, lp_zero))
    },
    dlogis = function(x, location, scale) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      loc <- if (is_t(location)) location else tt(location)
      sc <- if (is_t(scale)) scale else tt(scale)
      z <- (xv - loc) / sc
      -z - torch_log(sc) - nnf_softplus(-z) * ts(2)
    },
    dflat = function(x) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      xv * ts(0)
    },
    dhalfflat = function(x) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      torch::torch_where(xv >= ts(0), xv * ts(0), ts(-Inf))
    },
    dzipois = function(x, lambda, zi) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      lm <- if (is_t(lambda)) lambda else tt(lambda)
      zv <- if (is_t(zi)) zi else tt(zi)
      pos <- lm > ts(0)
      lm_safe <- torch::torch_where(pos, lm, ts(1))
      log_p_pos <- xv * torch_log(lm_safe) - lm_safe - torch::torch_lgamma(xv + ts(1))
      log_p <- torch::torch_where(pos, log_p_pos, ts(-Inf))
      log_z0 <- torch_logsumexp(
        torch_stack(torch_broadcast_tensors(list(torch_log(zv), torch_log(ts(1) - zv) - lm)), dim = -1L),
        dim = -1L
      )
      torch::torch_where(xv == ts(0), log_z0, torch_log(ts(1) - zv) + log_p)
    },
    dordprobit = function(x, eta, cut) {
      t_ordprobit_eval(st, x, eta, t_cols(cut))
    },
    dordprobit_cols = function(x, eta, ...) {
      t_ordprobit_eval(st, x, eta, list(...))
    },
    dshash = function(x, mu, sigma, nu, tau) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      mv <- if (is_t(mu)) mu else tt(mu)
      sv <- if (is_t(sigma)) sigma else tt(sigma)
      nv <- if (is_t(nu)) nu else tt(nu)
      tv <- if (is_t(tau)) tau else tt(tau)
      z <- (xv - mv) / sv
      r <- torch::torch_sinh(tv * torch::torch_asinh(z) - nv)
      torch_log(tv) - torch_log(sv) - ts(0.5 * log2pi) - (r * r) * ts(0.5) +
        torch::torch_log1p(r * r) * ts(0.5) - torch::torch_log1p(z * z) * ts(0.5)
    },
    dcat = function(x, prob) {
      pr <- if (is_t(prob)) prob else tt(prob)
      p_pos <- (pr + torch::torch_sqrt(pr * pr + ts(1e-30))) * ts(0.5)
      xi <- if (is_t(x)) x$to(dtype = torch_long()) else data_tensor(st, x, long = TRUE)
      if (pr$ndim == 1L) {
        lp <- torch_log(p_pos) - torch_log(torch_sum(p_pos))
        lp$index_select(1L, xi$reshape(c(-1L)))
      } else {
        lp <- torch_log(p_pos) - torch_log(torch_sum(p_pos, dim = -1L, keepdim = TRUE))
        if (lp$ndim == 2L && lp$shape[1L] == 1L && xi$numel() > 1L) {
          lp <- lp$expand(c(xi$numel(), lp$shape[2L]))
        }
        shp <- lp$shape
        idx <- xi$reshape(c(rep(1L, length(shp) - 2L), shp[length(shp) - 1L], 1L))$expand(c(shp[-length(shp)], 1L))
        torch_gather(lp, -1L, idx)$squeeze(-1L)
      }
    },
    dcat_sum_one = function(x, prob) {
      pr <- if (is_t(prob)) prob else tt(prob)
      p_pos <- (pr + torch::torch_sqrt(pr * pr + ts(1e-30))) * ts(0.5)
      xi <- if (is_t(x)) x$to(dtype = torch_long()) else data_tensor(st, x, long = TRUE)
      if (pr$ndim == 1L) {
        torch_log(p_pos)$index_select(1L, xi$reshape(c(-1L)))
      } else {
        lp <- torch_log(p_pos)
        if (lp$ndim == 2L && lp$shape[1L] == 1L && xi$numel() > 1L) {
          lp <- lp$expand(c(xi$numel(), lp$shape[2L]))
        }
        shp <- lp$shape
        idx <- xi$reshape(c(rep(1L, length(shp) - 2L), shp[length(shp) - 1L], 1L))$expand(c(shp[-length(shp)], 1L))
        torch_gather(lp, -1L, idx)$squeeze(-1L)
      }
    },
    dcatlogit = function(x, z) {
      zt <- if (is_t(z)) z else tt(z)
      xi <- if (is_t(x)) x$to(dtype = torch_long()) else data_tensor(st, x, long = TRUE)
      if (zt$ndim == 1L) {
        lp <- zt - torch_logsumexp(zt, dim = 1L)
        lp$index_select(1L, xi$reshape(c(-1L)))
      } else {
        lp <- zt - torch_logsumexp(zt, dim = -1L, keepdim = TRUE)
        if (lp$ndim == 2L && lp$shape[1L] == 1L && xi$numel() > 1L) {
          lp <- lp$expand(c(xi$numel(), lp$shape[2L]))
        }
        shp <- lp$shape
        idx <- xi$reshape(c(rep(1L, length(shp) - 2L), shp[length(shp) - 1L], 1L))$expand(c(shp[-length(shp)], 1L))
        torch_gather(lp, -1L, idx)$squeeze(-1L)
      }
    },
    dmnorm = function(x, mean, cov) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      mv <- if (is_t(mean)) mean else tt(mean)
      cv <- if (is_t(cov)) cov else tt(cov)
      k <- xv$shape[length(xv$shape)]
      if (cv$ndim == 1L) cv <- cv$view(c(k, k))$t()
      t_mnorm_safe(xv, mv, cv)
    },
    dmnorm_rows = function(x, mean, cov) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      mv <- if (is_t(mean)) mean else tt(mean)
      cv <- if (is_t(cov)) cov else tt(cov)
      k <- xv$shape[length(xv$shape)]
      if (cv$ndim == 1L) cv <- cv$view(c(k, k))$t()
      t_mnorm_safe(xv, mv, cv)
    },
    dwish = function(x, df, scale) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      sv <- if (is_t(scale)) scale else tt(scale)
      dfv <- if (is_t(df)) df else tt(df)
      if (xv$ndim == 1L) {
        p <- as.integer(round(sqrt(xv$numel())))
        xv <- xv$view(c(p, p))$t()
      } else {
        p <- xv$shape[xv$ndim]
      }
      if (sv$ndim == 1L) sv <- sv$view(c(p, p))$t()
      L_x <- linalg_cholesky(xv)
      L_s <- linalg_cholesky(sv)
      log_det_x <- torch_sum(torch_log(torch_diagonal(L_x, dim1 = -2L, dim2 = -1L)), dim = -1L) * ts(2)
      log_det_s <- torch_sum(torch_log(torch_diagonal(L_s, dim1 = -2L, dim2 = -1L)), dim = -1L) * ts(2)
      sol <- torch::torch_cholesky_solve(xv, L_s)
      trace_term <- torch_sum(torch_diagonal(sol, dim1 = -2L, dim2 = -1L), dim = -1L)
      shifts <- tt((1 - seq_len(p)) / 2)
      df_term <- if (dfv$ndim == 0L || dfv$numel() == 1L) {
        torch_sum(torch::torch_lgamma(dfv * ts(0.5) + shifts))
      } else {
        torch_sum(torch::torch_lgamma(dfv$unsqueeze(-1L) * ts(0.5) + shifts), dim = -1L)
      }
      lmgamma <- ts(p * (p - 1) / 4 * log(pi)) + df_term
      (dfv - ts(p + 1)) * log_det_x * ts(0.5) - trace_term * ts(0.5) -
        dfv * ts(0.5 * p * log(2)) - dfv * log_det_s * ts(0.5) - lmgamma
    },
    dinvwish = function(x, df, scale) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      sv <- if (is_t(scale)) scale else tt(scale)
      dfv <- if (is_t(df)) df else tt(df)
      if (xv$ndim == 1L) {
        p <- as.integer(round(sqrt(xv$numel())))
        xv <- xv$view(c(p, p))$t()
      } else {
        p <- xv$shape[xv$ndim]
      }
      if (sv$ndim == 1L) sv <- sv$view(c(p, p))$t()
      L_x <- linalg_cholesky(xv)
      L_s <- linalg_cholesky(sv)
      log_det_x <- torch_sum(torch_log(torch_diagonal(L_x, dim1 = -2L, dim2 = -1L)), dim = -1L) * ts(2)
      log_det_s <- torch_sum(torch_log(torch_diagonal(L_s, dim1 = -2L, dim2 = -1L)), dim = -1L) * ts(2)
      sol <- if (sv$ndim == 2L && xv$ndim == 3L) {
        torch::torch_cholesky_solve(sv$unsqueeze(1L)$expand(xv$shape), L_x)
      } else {
        torch::torch_cholesky_solve(sv, L_x)
      }
      trace_term <- torch_sum(torch_diagonal(sol, dim1 = -2L, dim2 = -1L), dim = -1L)
      shifts <- tt((1 - seq_len(p)) / 2)
      df_term <- if (dfv$ndim == 0L || dfv$numel() == 1L) {
        torch_sum(torch::torch_lgamma(dfv * ts(0.5) + shifts))
      } else {
        torch_sum(torch::torch_lgamma(dfv$unsqueeze(-1L) * ts(0.5) + shifts), dim = -1L)
      }
      lmgamma <- ts(p * (p - 1) / 4 * log(pi)) + df_term
      dfv * log_det_s * ts(0.5) - (dfv + ts(p + 1)) * log_det_x * ts(0.5) -
        trace_term * ts(0.5) - dfv * ts(0.5 * p * log(2)) - lmgamma
    },
    dald = function(x, mu, sigma, tau) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      mv <- if (is_t(mu)) mu else tt(mu)
      sv <- if (is_t(sigma)) sigma else tt(sigma)
      tv <- if (is_t(tau)) tau else tt(tau)
      u <- (xv - mv) / sv
      torch_log(tv) + torch_log(ts(1) - tv) - torch_log(sv) -
        (torch::torch_abs(u) + (tv * ts(2) - ts(1)) * u) * ts(0.5)
    }
  )
}
t_fun <- list(
  ilogit = function(x) torch_sigmoid(x),
  expit = function(x) torch_sigmoid(x),
  pow = function(a, b) a^b
)

# 二維的數值常數（例如 Q 矩陣）：在 R 裡取子集（含 Q[cbind(i, k)] 的矩陣索引），結果轉成 float64 張量。
# torch 張量不認 R 的 cbind 索引（任務 Y：g319 的 inprod(Q[item, ], eta) 展開成 Q[cbind(item, k)]）
#' @export
`[.jconst` <- function(x, i, j) {
  v <- if (missing(j)) x$val[i] else x$val[i, j]
  data_tensor(x$st, v)
}

# ---- 變數物件 ----
#' @export
`[.jpsi` <- function(x, i, j) {
  st <- x$st
  st$n_g <- st$n_g + 1L
  k <- st$n_g
  ca <- if (k <= length(st$gcache)) st$gcache[[k]]
  if (is.null(ca)) {
    lin <- if (!missing(j)) (as.integer(j) - 1L) * x$dim[1] + as.integer(i)
      else if (is.matrix(i)) (i[, 2] - 1L) * x$dim[1] + i[, 1] else as.integer(i)
    pos <- x$pos[lin]
    if (length(pos) == 1 && st$n_rows > 1) pos <- rep(pos, st$n_rows)
    if (length(pos) != st$n_rows) stop("jaba.torch: a gather of ", x$name, " is not row-aligned")
    ca <- list(pos = pos, pos_t = tl(pos), n = length(pos), line = st$line)
    st$gcache[[k]] <- ca
  }
  v <- st$psi$index_select(1L, ca$pos_t)
  if (st$mode == "unit") v <- v$unsqueeze(1L)$expand(c(st$n_t, ca$n))
  st$reg[[length(st$reg) + 1L]] <- v
  st$reg_k <- c(st$reg_k, k)
  v
}
#' @export
`[.jnode` <- function(x, i) {
  st <- x$st
  st$n_u <- st$n_u + 1L
  k <- st$n_u
  ca <- if (k <= length(st$ucache)) st$ucache[[k]]
  if (is.null(ca)) {
    ca <- tl(x$row[as.integer(i)])
    st$ucache[[k]] <- ca
  }
  st$shared$u_t$index_select(2L, ca)
}
#' @export
`[.jphi` <- function(x, i, j) {
  st <- x$st
  st$n_f <- st$n_f + 1L
  k <- st$n_f
  ca <- if (k <= length(st$fcache)) st$fcache[[k]]
  if (is.null(ca)) {
    lin <- if (!missing(j)) (as.integer(j) - 1L) * x$dim[1] + as.integer(i)
      else if (is.matrix(i)) (i[, 2] - 1L) * x$dim[1] + i[, 1] else as.integer(i)
    ca <- tl(lin)
    st$fcache[[k]] <- ca
  }
  st$phi_flat[[x$name]]$index_select(1L, ca)
}

# ---- Layer 1 IR：參數空間變換（identity / log / logit）與 Jacobian 規格 ----
# logit：dbeta 先驗的參數（例如 lkj_corr 的典型偏相關 R_cpc）在 logit 尺度上估計，z = plogis(p)，
# log Jacobian = log z + log(1 − z)，對 p 的導數 1 − 2z（TE90；之前快速路徑遇到相關矩陣就退回通用 Laplace）
torch_ir_supported_kinds <- c("identity", "log", "logit")


