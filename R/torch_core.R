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
torch_state <- new.env(parent = emptyenv())
torch_state$used <- FALSE
# control$torch$threads：在呼叫者的函數裡設 torch 的執行緒數，離開時用 on.exit 還原（不改全域設定；研究組 TE15）。
# n 是 NULL 或已經是 n 時什麼都不做，所以巢狀呼叫（with_moments → moment_centre → fn）只在最外層設、最外層還原
torch_local_threads <- function(n, envir = parent.frame()) {
  if (is.null(n)) return(invisible(NULL))
  old <- torch_get_num_threads()
  if (old == n) return(invisible(NULL))
  torch_set_num_threads(n)
  do.call(on.exit, list(call("torch_set_num_threads", old), add = TRUE), envir = envir)
  invisible(NULL)
}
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
jtp_trace <- function(f, args, check = NULL, tries = 3L) {
  debug <- isTRUE(getOption("jaba.torch.jit_debug"))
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
t_log <- function(v) if (is_t(v)) torch_log(v) else log(v)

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
      L <- linalg_cholesky(cv)
      lumos::td_mnorm_rows(xv, mv, L)
    },
    dmnorm_rows = function(x, mean, cov) {
      xv <- if (is_t(x)) x else data_tensor(st, x)
      mv <- if (is_t(mean)) mean else tt(mean)
      cv <- if (is_t(cov)) cov else tt(cov)
      k <- xv$shape[length(xv$shape)]
      if (cv$ndim == 1L) cv <- cv$view(c(k, k))$t()
      L <- linalg_cholesky(cv)
      lumos::td_mnorm_rows(xv, mv, L)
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

# 任務 Z1、Z1b（eng_Z1 §2.2、eng_Z1b §1.2；研究組 prep_T1b §2、audit_Z1 §2）：control$torch$chunks 沒寫時，依一次
# 完整求值的 torch 記憶體估計決定批數，小問題 1 批（8 批的固定開銷讓 golden 的 fn + gr 慢很多）。
# 估計 = Σ 行 列數 × torch_bytes_per_row(寬 W) × 節點數 n_t（+ 稠密 Louis 項）。每列位元組是 torch 物件建好並做
# 2 次 fn + gr 時的峰值增量（不是整個行程的峰值；研究組 z1_mem_rows.R 的量法，N 10000、6 題、1 批）。
# W：類別型密度（.d_*_cols）的類別數（引數個數 − 1，tppcm 會估高），其他 1。
# n_t：純 Laplace 1，稠密 torch_louis 是 q（只支援一維單位；多維要改成 q^d）。
# 稠密 Louis（k_dense = Laplace 元素數）：dd 是 [單位 × k, n_t]，約 3 份；bb 是 k²，約 4 份，不隨批數變小。
# 每批的預算：options(jaba.torch_chunk_bytes)；沒寫時是可用記憶體的 1/4（MemAvailable 與 ulimit -v 剩下的較小值，
# 下限 2.5e8；讀不到 /proc 時 4e9）
# 任務 Z1b-fix（eng_Z1b_fix §1.2；研究組 audit_Z1b §2）：依分配族與潛在維度 d 估計每列峰值記憶體增量。
# - dordlogit_cols（GRM）：中間類別逐類算 log(-expm1) - softplus - softplus，隨類別數 K 線性成長：max(1400, 2100 * (K - 1))
# - dpcm_cols、dtppcm_cols、dcatlogit_cols：每類單次累加加 logsumexp：max(1400, 700 * K)（各自依簽章正確算 K）
# - 一般密度（dnorm、dbern_logit、dbin_logit 等）：Hessian 反傳次數隨 d 增加：700 + 350 * d
torch_line_bpr <- function(dens, d = 1L) {
  bpr <- 700 + 350 * max(1, as.numeric(d))
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    fn <- e[[1]]
    if (is.name(fn)) {
      nm <- as.character(fn)
      n_arg <- length(e) - 1L
      if (nm == ".d_dordlogit_cols") {
        k_cat <- max(2, n_arg - 1)
        bpr <<- max(bpr, 1400, 2100 * (k_cat - 1))
      } else if (nm == ".d_dpcm_cols") {
        k_cat <- max(2, n_arg - 2)
        bpr <<- max(bpr, 1400, 700 * k_cat)
      } else if (nm == ".d_dtppcm_cols") {
        k_cat <- max(2, (n_arg - 2) / 2 + 1)
        bpr <<- max(bpr, 1400, 700 * k_cat)
      } else if (nm == ".d_dcatlogit_cols") {
        k_cat <- max(2, n_arg - 1)
        bpr <<- max(bpr, 1400, 700 * k_cat)
      }
    }
    for (a in as.list(e)[-1]) if (!missing(a)) walk(a)
    invisible()
  }
  walk(dens)
  bpr
}
torch_mem_budget <- function() {
  opt <- getOption("jaba.torch_chunk_bytes")
  if (!is.null(opt)) return(as.numeric(opt))
  avail <- tryCatch({
    if (file.exists("/proc/meminfo")) {
      mi <- readLines("/proc/meminfo")
      kb <- function(lines, key) {
        v <- grep(paste0("^", key, ":"), lines, value = TRUE)
        if (length(v) == 0) NA_real_ else as.numeric(gsub("[^0-9]", "", v)) * 1024
      }
      mem <- kb(mi, "MemAvailable")
      lim <- grep("^Max address space", readLines("/proc/self/limits"), value = TRUE)
      lim_b <- suppressWarnings(as.numeric(strsplit(trimws(sub("^Max address space", "", lim)), "[[:space:]]+")[[1]][1]))
      vm <- kb(readLines("/proc/self/status"), "VmSize")
      as_left <- if (is.finite(lim_b)) lim_b - vm else Inf
      min(mem, as_left, na.rm = TRUE)
    } else if (identical(Sys.info()[["sysname"]], "Darwin")) {
      as.numeric(system2("sysctl", c("-n", "hw.memsize"), stdout = TRUE, stderr = FALSE))
    } else {
      NA_real_
    }
  }, error = function(e) NA_real_, warning = function(w) NA_real_)
  if (!is.finite(avail)) return(4e9)
  max(2.5e8, 0.25 * avail)
}
torch_mem_estimate <- function(prep, n_t = 1L, k_dense = 0, d = 1L) {
  bytes <- sum(vapply(prep$lines, \(l) as.numeric(l$n) * torch_line_bpr(l$dens, d), numeric(1)))
  list(per_unit = bytes * n_t + 24 * prep$n_unit * k_dense * n_t, fixed = 32 * k_dense^2)
}
torch_auto_chunks <- function(prep, n_t = 1L, k_dense = 0, d = 1L) {
  est <- torch_mem_estimate(prep, n_t, k_dense, d)
  total <- torch_mem_budget()
  budget <- max(total - est$fixed, 0.1 * total)
  as.integer(max(1, min(prep$n_unit, ceiling(est$per_unit / budget))))
}

# ---- 讀產生的逐單位函數，把每一行分成「單位」或「全域」----
# ul：單位標記（unit_labels() 的結果）。NULL 時用 sr 的單位（求積模式，恰好一個 sr 變數）；
# 純 Laplace 的模式（D1，R/torch_laplace.R）給 Laplace 變數的單位標記，可以沒有 sr
torch_prepare <- function(model, ul = NULL) {
  lay <- model$layers
  if (is.null(ul) && length(lay$sr) != 1) stop("jaba.torch: exactly one quadrature variable is supported")
  if (!is.null(ul) && length(lay$sr) > 0) stop("jaba.torch: quadrature variables need the adaptive engine")
  if (length(lay$marginalize) > 0) stop("jaba.torch: marginalized variables are not supported yet")
  if (is.null(ul)) ul <- sr_unit_info(model)$ul
  n_unit <- ul$n_unit
  fu <- model$make_unit_f(ul$unit_gid, n_unit)
  ue <- environment(fu)
  stmts <- as.list(body(fu))[-1]
  is_llu <- vapply(stmts, \(s) is.call(s) && identical(s[[1]], as.name("<-")) &&
    identical(s[[2]], as.name(".llu")) && is.call(s[[3]]) && length(s[[3]]) == 3, logical(1))
  lines <- lapply(stmts[is_llu], \(s) {
    agg <- s[[3]][[3]]
    mm <- agg[[2]]
    if (!identical(agg[[1]], as.name("as.vector")) || !identical(mm[[1]], as.name("%*%"))) {
      stop("jaba.torch: unexpected line ", paste(deparse(s), collapse = " "))
    }
    u_mat <- get(as.character(mm[[2]]), envir = ue)
    unit <- u_mat@i + 1L
    glob <- all(unit == n_unit + 1L)
    idx_syms <- grep("^\\.i[0-9]+_[a-z]$", all.vars(mm[[3]]), value = TRUE)
    list(dens = mm[[3]], unit = unit, glob = glob, n = length(unit), u_name = as.character(mm[[2]]),
      idx_syms = idx_syms)
  })
  other <- stmts[!is_llu]
  other_txt <- vapply(other, \(s) paste(deparse(s, width.cutoff = 500), collapse = " "), character(1))
  skip <- grepl(paste0("^(\\.ll|\\.jac|\\.llu) <- (0|numeric)|RTMB::AD\\(\\.init|^\\.tr <- \\.tr_(identity|log)|",
    "<- \\.tr\\$x$|\\.jac \\+ \\.tr\\$jac|\\.put_random|^\\.llu$"), other_txt)
  det_stmts <- list()
  det_deps <- list()
  phi_all <- setdiff(names(model$ir$values), c(lay$random, lay$sr))
  if (any(!skip)) {
    bad_txt <- character(0)
    for (idx_o in which(!skip)) {
      s <- other[[idx_o]]
      parsed <- NULL
      if (is.call(s) && identical(s[[1]], as.name("<-")) && length(s) == 3L &&
          is.call(s[[2]]) && identical(s[[2]][[1]], as.name("[")) && length(s[[2]]) == 3L &&
          is.name(s[[2]][[2]])) {
        v <- as.character(s[[2]][[2]])
        init_v <- model$ir$values[[v]]
        rhs_expr <- s[[3]]
        if (!is.null(init_v) && length(intersect(all.vars(rhs_expr), c(lay$random, lay$sr))) == 0L) {
          idx_val <- tryCatch(eval(s[[2]][[3]], envir = ue), error = function(e) NULL)
          dm <- dim(init_v)
          n_v <- length(init_v)
          lin_idx <- NULL
          if (is.matrix(idx_val) && ncol(idx_val) == 2L && length(dm) == 2L) {
            r_i <- as.integer(idx_val[, 1L])
            c_i <- as.integer(idx_val[, 2L])
            if (all(is.finite(r_i) & is.finite(c_i) & r_i >= 1L & r_i <= dm[1L] & c_i >= 1L & c_i <= dm[2L])) {
              lin_idx <- (c_i - 1L) * dm[1L] + r_i
            }
          } else if (is.numeric(idx_val) && !is.matrix(idx_val)) {
            li <- as.integer(idx_val)
            if (length(li) > 0L && all(is.finite(li) & li >= 1L & li <= n_v)) lin_idx <- li
          }
          if (!is.null(lin_idx) && length(lin_idx) > 0L && !anyDuplicated(lin_idx)) {
            keep_idx <- setdiff(seq_len(n_v), lin_idx)
            parsed <- list(
              var = v,
              rhs_expr = rhs_expr,
              lin_idx = lin_idx,
              keep_idx_t = if (length(keep_idx) > 0L) tl(keep_idx) else NULL,
              inv_perm_t = tl(order(c(keep_idx, lin_idx)))
            )
          }
        }
      }
      if (is.null(parsed)) {
        bad_txt <- c(bad_txt, other_txt[idx_o])
      } else {
        det_stmts[[length(det_stmts) + 1L]] <- parsed
        cand_v <- intersect(all.vars(parsed$rhs_expr), c(phi_all, names(det_deps)))
        up_v <- unique(unlist(lapply(cand_v, \(u) if (!is.null(det_deps[[u]])) det_deps[[u]] else u), use.names = FALSE))
        det_deps[[parsed$var]] <- unique(c(det_deps[[parsed$var]], up_v))
      }
    }
    if (length(bad_txt) > 0L) {
      stop("jaba.torch: statements not handled:\n", paste(bad_txt, collapse = "\n"))
    }
  }
  kinds <- vapply(model$ir$layer$transform, \(x) x$kind, character(1))
  bad_kinds <- setdiff(unique(kinds), torch_ir_supported_kinds)
  if (length(bad_kinds) > 0) {
    stop("jaba.torch: transforms (", paste(bad_kinds, collapse = ", "), ") are not supported yet")
  }
  # 密度都要有 torch 版（make_t_dist()）；沒有的話求值時會掉到 RTMB 的函數，錯誤訊息看不懂（任務 Y）
  dens_used <- unique(unlist(lapply(lines, \(l) grep("^\\.d_", all.names(l$dens), value = TRUE))))
  no_torch <- setdiff(sub("^\\.d_", "", dens_used), names(make_t_dist(NULL)))
  if (length(no_torch) > 0) {
    stop("jaba.torch: the distribution ", paste(no_torch, collapse = ", "), " has no torch version yet")
  }
  list(model = model, ue = ue, lines = lines, ul = ul, n_unit = n_unit,
    num_consts = torch_num_consts(lines, ue, names(model$idx)),
    det_stmts = det_stmts, det_deps = det_deps)
}

torch_ir_apply_det <- function(ph, prep) {
  if (length(prep$det_stmts) == 0L) return(ph)
  st_det <- new.env(parent = emptyenv())
  st_det$phi_flat <- ph
  # `[.jphi` 用 n_f／fcache 記索引快取；沒有初始化時，確定性敘述裡對矩陣變數取元素（例如 lkj 的 R_L[2, 1]）會失敗（TE91）
  st_det$n_f <- 0L
  st_det$fcache <- list()
  det_env <- new.env(parent = prep$ue)
  for (nm in names(t_fun)) assign(nm, t_fun[[nm]], envir = det_env)
  bind_var <- function(nm) {
    dm <- dim(prep$model$ir$values[[nm]])
    if (length(dm) >= 2L) {
      st_det$phi_flat[[nm]] <- ph[[nm]]
      assign(nm, structure(list(name = nm, dim = dm, st = st_det), class = "jphi"), envir = det_env)
    } else {
      assign(nm, ph[[nm]], envir = det_env)
    }
  }
  for (nm in names(ph)) bind_var(nm)
  for (ds in prep$det_stmts) {
    v <- ds$var
    if (is.null(ph[[v]])) {
      ph[[v]] <- tt(as.numeric(prep$model$ir$values[[v]]))
      bind_var(v)
    }
    rhs_val <- eval(ds$rhs_expr, envir = det_env)
    rhs_t <- if (is_t(rhs_val)) rhs_val else tt(as.numeric(rhs_val))
    if (rhs_t$dim() == 0L) rhs_t <- rhs_t$unsqueeze(1L)
    if (rhs_t$shape[1L] == 1L && length(ds$lin_idx) > 1L) rhs_t <- rhs_t$expand(length(ds$lin_idx))
    out_v <- if (is.null(ds$keep_idx_t)) {
      rhs_t$index_select(1L, ds$inv_perm_t)
    } else {
      torch_cat(list(ph[[v]]$index_select(1L, ds$keep_idx_t), rhs_t))$index_select(1L, ds$inv_perm_t)
    }
    ph[[v]] <- out_v
    bind_var(v)
  }
  ph
}

# ---- Layer 1 IR：參數空間變換（identity / log / logit）與 Jacobian 規格 ----
# logit：dbeta 先驗的參數（例如 lkj_corr 的典型偏相關 R_cpc）在 logit 尺度上估計，z = plogis(p)，
# log Jacobian = log z + log(1 − z)，對 p 的導數 1 − 2z（TE90；之前快速路徑遇到相關矩陣就退回通用 Laplace）
torch_ir_supported_kinds <- c("identity", "log", "logit")

torch_ir_check_transforms <- function(model) {
  kinds <- vapply(model$ir$layer$transform, \(x) x$kind, character(1))
  bad <- setdiff(unique(kinds), torch_ir_supported_kinds)
  if (length(bad) > 0L) {
    return(sprintf("transforms of fixed variables (%s) are not supported yet",
      paste(bad, collapse = ", ")))
  }
  NULL
}

# 統一組裝 φ（外層自由參數 + map/常數），對 log 參數記錄索引與 multiplicity（供 .jac）
torch_ir_phi_spec <- function(phi_vars, tmb, ir, par = tmb$par, fail = \(why) stop(why, call. = FALSE)) {
  par_names <- names(par)
  n_par <- length(par)
  base <- eng_par_list(tmb, par)
  map <- eng_map(tmb)
  tr_plan <- ir$layer$transform %||% list()
  bayes <- isTRUE(ir$layer$bayes)

  const <- numeric(0)
  phi_pos <- list()
  is_log_p <- logical(n_par)
  is_logit_p <- logical(n_par)
  jac_mult <- numeric(n_par)
  jac_mult_lg <- numeric(n_par)
  jac_const <- 0
  fwd <- function(kind, x) if (kind == "log") exp(x) else stats::plogis(x)
  ljac <- function(kind, x) if (kind == "log") x else stats::plogis(x, log.p = TRUE) + stats::plogis(x, lower.tail = FALSE, log.p = TRUE)

  for (v in phi_vars) {
    bv <- as.numeric(base[[v]])
    tr <- tr_plan[[v]]
    kind <- if (is.null(tr)) "identity" else tr$kind
    if (!kind %in% torch_ir_supported_kinds) {
      fail(sprintf("transform `%s` on `%s` is not supported yet", kind, v))
    }
    tr_idx <- if (kind %in% c("log", "logit")) as.integer(tr$info$idx) else integer(0)

    ix <- integer(length(bv))
    pos_p <- which(par_names == v)
    fm <- map[[v]]
    if (is.null(fm)) {
      if (length(pos_p) > 0L) {
        if (length(pos_p) != length(bv)) fail(sprintf("cannot line up the free elements of `%s`", v))
        ix <- pos_p
      } else {
        ix <- n_par + length(const) + seq_along(bv)
        bv_const <- bv
        if (length(tr_idx) > 0L) {
          bv_const[tr_idx] <- fwd(kind, bv[tr_idx])
          jac_const <- jac_const + sum(ljac(kind, bv[tr_idx]))
        }
        const <- c(const, bv_const)
      }
    } else {
      sel <- !is.na(fm)
      lev <- as.integer(factor(fm[sel]))
      if (length(pos_p) != max(c(0L, lev))) fail(sprintf("cannot line up the map of `%s`", v))
      ix[sel] <- pos_p[lev]
      fix_j <- which(!sel)
      if (length(fix_j) > 0L) {
        ix[fix_j] <- n_par + length(const) + seq_along(fix_j)
        bv_fix <- bv[fix_j]
        fix_tr <- intersect(fix_j, tr_idx)
        if (length(fix_tr) > 0L) {
          m_tr <- match(fix_tr, fix_j)
          bv_fix[m_tr] <- fwd(kind, bv[fix_tr])
          jac_const <- jac_const + sum(ljac(kind, bv[fix_tr]))
        }
        const <- c(const, bv_fix)
      }
    }

    if (length(tr_idx) > 0L) {
      for (j in tr_idx) {
        p_pos <- ix[j]
        if (p_pos <= n_par) {
          if (kind == "log") {
            is_log_p[p_pos] <- TRUE
            jac_mult[p_pos] <- jac_mult[p_pos] + 1
          } else {
            is_logit_p[p_pos] <- TRUE
            jac_mult_lg[p_pos] <- jac_mult_lg[p_pos] + 1
          }
        }
      }
    }
    full_val <- ir$values[[v]]
    if (!is.null(full_val) && length(bv) < length(full_val) &&
        !is.null(tr$info$idx) && length(bv) == length(tr$info$idx)) {
      ix_full <- integer(length(full_val))
      ix_full[tr$info$idx] <- ix
      rem <- setdiff(seq_along(ix_full), tr$info$idx)
      if (length(rem) > 0L) {
        ix_full[rem] <- n_par + length(const) + seq_along(rem)
        const <- c(const, as.numeric(full_val)[rem])
      }
      ix <- ix_full
    }
    phi_pos[[v]] <- ix
  }

  phi_idx <- lapply(phi_pos, tl)
  if (any(is_log_p & is_logit_p)) fail("a parameter is shared between log and logit transforms")
  id_p_idx <- which(!is_log_p & !is_logit_p)
  log_p_idx <- which(is_log_p)
  logit_p_idx <- which(is_logit_p)
  log_jac_idx <- which(jac_mult > 0)
  log_jac_mult <- jac_mult[log_jac_idx]
  logit_jac_idx <- which(jac_mult_lg > 0)
  logit_jac_mult <- jac_mult_lg[logit_jac_idx]

  # 供 torch_elgm_build 探測用的受限尺度初始 z0（含 log 位置標記）
  p0 <- unname(as.numeric(par))
  p0_tr <- p0
  if (length(log_p_idx) > 0L) p0_tr[log_p_idx] <- exp(p0[log_p_idx])
  if (length(logit_p_idx) > 0L) p0_tr[logit_p_idx] <- stats::plogis(p0[logit_p_idx])
  z0_tr <- c(p0_tr, const)
  is_log_z <- rep(FALSE, length(z0_tr))
  if (length(log_p_idx) > 0L) is_log_z[log_p_idx] <- TRUE
  is_logit_z <- rep(FALSE, length(z0_tr))
  if (length(logit_p_idx) > 0L) is_logit_z[logit_p_idx] <- TRUE
  perm_parts <- c(id_p_idx, log_p_idx, logit_p_idx)

  list(
    n_par = n_par,
    par_names = par_names,
    bayes = bayes,
    phi_pos = phi_pos,
    phi_idx = phi_idx,
    const = const,
    const_t = tt(const),
    z0_tr = z0_tr,
    is_log_z = is_log_z,
    is_logit_z = is_logit_z,
    id_p_idx = id_p_idx,
    log_p_idx = log_p_idx,
    logit_p_idx = logit_p_idx,
    all_log = length(log_p_idx) > 0L && length(id_p_idx) == 0L && length(logit_p_idx) == 0L,
    id_p_idx_t = if (length(id_p_idx) > 0L) tl(id_p_idx) else NULL,
    log_p_idx_t = if (length(log_p_idx) > 0L) tl(log_p_idx) else NULL,
    logit_p_idx_t = if (length(logit_p_idx) > 0L) tl(logit_p_idx) else NULL,
    inv_perm_t = if (sum(c(length(id_p_idx), length(log_p_idx), length(logit_p_idx)) > 0L) > 1L) tl(order(perm_parts)) else NULL,
    log_jac_idx = log_jac_idx,
    log_jac_idx_t = if (length(log_jac_idx) > 0L) tl(log_jac_idx) else NULL,
    log_jac_mult = log_jac_mult,
    log_jac_mult_t = if (length(log_jac_idx) > 0L) tt(log_jac_mult) else NULL,
    logit_jac_idx = logit_jac_idx,
    logit_jac_idx_t = if (length(logit_jac_idx) > 0L) tl(logit_jac_idx) else NULL,
    logit_jac_mult = logit_jac_mult,
    logit_jac_mult_t = if (length(logit_jac_idx) > 0L) tt(logit_jac_mult) else NULL,
    jac_const = jac_const
  )
}

# bayes = TRUE 時 log Jacobian 對未受限 p 的梯度（R 向量，長度 n_par）：log 為 multiplicity，logit 為 mult × (1 − 2 plogis(p))
torch_ir_jac_grad <- function(spec, p) {
  g <- numeric(spec$n_par)
  if (!isTRUE(spec$bayes)) return(g)
  if (length(spec$log_jac_idx) > 0L) g[spec$log_jac_idx] <- spec$log_jac_mult
  if (length(spec$logit_jac_idx %||% integer(0)) > 0L) {
    pl <- as.numeric(p)[spec$logit_jac_idx]
    g[spec$logit_jac_idx] <- g[spec$logit_jac_idx] + spec$logit_jac_mult * (1 - 2 * stats::plogis(pl))
  }
  g
}
# 外層梯度從受限尺度 z 換回未受限 p 的因子（R 向量）：identity 1、log exp(p)、logit z(1 − z)
torch_ir_dz_dp <- function(spec, p) {
  d <- rep(1, spec$n_par)
  pv <- as.numeric(p)
  if (length(spec$log_p_idx) > 0L) d[spec$log_p_idx] <- exp(pv[spec$log_p_idx])
  if (length(spec$logit_p_idx %||% integer(0)) > 0L) {
    zl <- stats::plogis(pv[spec$logit_p_idx])
    d[spec$logit_p_idx] <- zl * (1 - zl)
  }
  d
}

# 將未受限向量 p_t 解包為受限尺度 z（供求值器）、ph（具名清單）與 jac_t（bayes = TRUE 時的對數 Jacobian）
torch_ir_unpack_phi <- function(p_t, spec) {
  n_lg <- length(spec$logit_p_idx)
  if (length(spec$log_p_idx) == 0L && n_lg == 0L) {
    p_tr <- p_t
  } else if (spec$all_log) {
    p_tr <- torch::torch_exp(p_t)
  } else if (is.null(spec$inv_perm_t)) {
    p_tr <- torch::torch_sigmoid(p_t) # 全部都是 logit
  } else {
    parts <- list()
    if (length(spec$id_p_idx) > 0L) parts <- c(parts, list(p_t$index_select(1L, spec$id_p_idx_t)))
    if (length(spec$log_p_idx) > 0L) parts <- c(parts, list(torch::torch_exp(p_t$index_select(1L, spec$log_p_idx_t))))
    if (n_lg > 0L) parts <- c(parts, list(torch::torch_sigmoid(p_t$index_select(1L, spec$logit_p_idx_t))))
    p_tr <- torch_cat(parts)$index_select(1L, spec$inv_perm_t)
  }
  z <- torch_cat(list(p_tr, spec$const_t))
  ph <- lapply(spec$phi_idx, \(ix) z$index_select(1L, ix))
  jac_t <- NULL
  if (isTRUE(spec$bayes)) {
    if (length(spec$log_jac_idx) > 0L) {
      jac_t <- torch_sum(p_t$index_select(1L, spec$log_jac_idx_t) * spec$log_jac_mult_t)
    }
    if (length(spec$logit_jac_idx %||% integer(0)) > 0L) {
      # log z + log(1 − z) = −softplus(−p) − softplus(p)
      pl <- p_t$index_select(1L, spec$logit_jac_idx_t)
      j_lg <- -torch_sum((torch::nnf_softplus(-pl) + torch::nnf_softplus(pl)) * spec$logit_jac_mult_t)
      jac_t <- if (is.null(jac_t)) j_lg else jac_t + j_lg
    }
    if (spec$jac_const != 0) jac_t <- if (is.null(jac_t)) tt(spec$jac_const) else jac_t + spec$jac_const
  }
  list(p_t = p_t, z = z, ph = ph, jac_t = jac_t)
}

# 浮點陷阱：float64 張量乘 R 的 double 向量時，R torch 先把向量轉成 float32（實測 0.1 變成 0.1 + 1.5e-9），
# 精度掉到 1e-8。在密度式子裡當「值」用的 double 常數（共變數、指示變數、cut 第二步當資料的 ψ̂）在求值器裡
# 先換成 float64 張量；R 的純量不受影響（實測 x * 0.1 精確），不換。
# 不換的：出現在索引位置的（ind[...] 裡的 ind，要留在 R），以及密度的 x 引數（資料，data_tensor() 自己轉）
torch_num_consts <- function(lines, ue, skip = character()) {
  ctx <- list(value = character(), other = character())
  walk <- function(e, where) {
    if (is.name(e)) {
      nm <- as.character(e)
      if (nzchar(nm)) ctx[[where]] <<- c(ctx[[where]], nm)
      return(invisible())
    }
    if (!is.call(e)) return(invisible())
    fn <- e[[1]]
    args <- as.list(e)[-1]
    if (identical(fn, as.name("[")) || identical(fn, as.name("[["))) {
      walk(args[[1]], where)
      for (a in args[-1]) if (!missing(a)) walk(a, "other")
      return(invisible())
    }
    is_dens <- is.name(fn) && startsWith(as.character(fn), ".d_")
    nms <- names(args) %||% rep("", length(args))
    for (q in seq_along(args)) {
      # 二項的 size 也是資料（dbin_logit 在 R 裡算 lchoose(size, x)），留在 R
      data_arg <- is_dens && (nms[q] %in% c("x", "size") || (q == 1 && !"x" %in% nms))
      walk(args[[q]], if (data_arg) "other" else where)
    }
    if (!is.name(fn)) walk(fn, where)
    invisible()
  }
  for (l in lines) walk(l$dens, "value")
  nms <- setdiff(unique(ctx$value), unique(ctx$other))
  nms <- setdiff(nms[!grepl("^\\.", nms)], skip)
  # 只找模式自己的環境（逐單位函數到建模的常數環境），不往上找到 globalenv（同名的使用者物件不算）
  find_const <- function(nm) {
    e <- ue
    while (!identical(e, globalenv()) && !identical(e, emptyenv()) && !identical(e, baseenv())) {
      if (exists(nm, envir = e, inherits = FALSE)) return(get(nm, envir = e, inherits = FALSE))
      e <- parent.env(e)
    }
    NULL
  }
  keep <- vapply(nms, \(nm) {
    x <- find_const(nm)
    is.double(x) && length(x) > 1 && length(dim(x)) <= 2
  }, logical(1))
  nms[keep]
}

# ψ 的排列：Laplace 變數依模式順序，pos 把變數的線性索引對到 ψ 的位置
torch_layout <- function(prep) {
  model <- prep$model
  rnd <- model$layers$random
  idx <- model$idx
  off <- 0L
  info <- list()
  for (v in rnd) {
    val <- model$ir$values[[v]]
    dm <- if (is.null(dim(val))) length(val) else dim(val)
    pos <- rep(NA_integer_, prod(dm))
    pos[idx[[v]]] <- off + seq_along(idx[[v]])
    info[[v]] <- list(name = v, dim = dm, pos = pos)
    off <- off + length(idx[[v]])
  }
  list(rnd = rnd, info = info, k = off)
}

# 求值器：line_ids 這幾行；rows[[li]] 是那一行要算的資料列（NULL = 全部）；unit_loc[[li]] 是每一列在
# 這一批裡的單位編號（1..n_loc）；shared$u_t 是 θ 節點 [n_t, n_elem]（換中心時只改 shared）
torch_evaluator <- function(prep, lay, shared, line_ids, rows = NULL, unit_loc = NULL, n_loc = 0L) {
  model <- prep$model
  sr <- model$layers$sr
  st <- new.env()
  st$shared <- shared
  st$gcache <- list()
  st$ucache <- list()
  st$xcache <- list()
  st$fcache <- list()
  env <- new.env(parent = prep$ue)
  tdist <- make_t_dist(st)
  for (nm in names(tdist)) assign(paste0(".d_", nm), tdist[[nm]], envir = env)
  for (nm in names(t_fun)) assign(nm, t_fun[[nm]], envir = env)
  for (v in lay$rnd) assign(v, structure(c(lay$info[[v]], list(st = st)), class = "jpsi"), envir = env)
  for (nm in prep$num_consts) {
    val <- get(nm, envir = prep$ue)
    assign(nm, if (length(dim(val)) == 2) structure(list(val = val, st = st), class = "jconst") else tt(val), envir = env)
  }
  # 純 Laplace（D1）沒有求積變數：沒有 θ 節點，n_t = 1
  if (length(sr) == 1) {
    sr_val <- model$ir$values[[sr]]
    row <- rep(NA_integer_, length(sr_val))
    row[model$idx[[sr]]] <- seq_along(model$idx[[sr]])
    assign(sr, structure(list(row = row, st = st), class = "jnode"), envir = env)
  }
  lines <- prep$lines[line_ids]
  n_rows <- vapply(seq_along(lines), \(q) if (is.null(rows)) lines[[q]]$n else length(rows[[q]]), integer(1))
  if (!is.null(rows)) {
    for (q in seq_along(lines)) {
      for (s in lines[[q]]$idx_syms) assign(s, get(s, envir = prep$ue)[rows[[q]]], envir = env)
    }
  }
  unit_t <- if (!is.null(unit_loc)) lapply(unit_loc, tl)
  meta <- NULL
  eval_model <- function(psi, ph) {
    st$psi <- psi
    st$n_t <- if (length(sr) == 1) shared$u_t$shape[1] else 1L
    st$n_g <- 0L
    st$n_u <- 0L
    st$n_x <- 0L
    st$n_f <- 0L
    st$reg <- list()
    st$reg_k <- integer(0)
    st$phi_flat <- list()
    ph <- torch_ir_apply_det(ph, prep)
    for (nm in names(ph)) {
      dm <- dim(model$ir$values[[nm]])
      if (length(dm) >= 2) {
        st$phi_flat[[nm]] <- ph[[nm]]
        assign(nm, structure(list(name = nm, dim = dm, st = st), class = "jphi"), envir = env)
      } else {
        assign(nm, ph[[nm]], envir = env)
      }
    }
    ll_tn <- NULL
    glob <- NULL
    for (q in seq_along(lines)) {
      l <- lines[[q]]
      st$line <- q
      st$n_rows <- n_rows[q]
      st$mode <- if (l$glob) "glob" else "unit"
      dens <- eval(l$dens, env)
      if (l$glob) {
        s <- torch_sum(dens)
        glob <- if (is.null(glob)) s else glob + s
      } else {
        if (dens$dim() == 1) dens <- dens$unsqueeze(1L)$expand(c(st$n_t, n_rows[q]))
        part <- torch_zeros(c(st$n_t, n_loc), dtype = dt64())$index_add(2L, unit_t[[q]], dens)
        ll_tn <- if (is.null(ll_tn)) part else ll_tn + part
      }
    }
    if (is.null(meta)) {
      ln <- vapply(st$reg_k, \(k) st$gcache[[k]]$line, integer(1))
      slot <- stats::ave(seq_along(ln), ln, FUN = seq_along)
      meta <<- list(line = ln, slot = slot, pos = lapply(st$reg_k, \(k) st$gcache[[k]]$pos))
    }
    list(ll_pt = if (!is.null(ll_tn)) ll_tn$t(), glob = glob, reg = st$reg)
  }
  # 任務 Z7（eng_Z7 §1.2）：只求第一行密度的一個引數 expr（樣板的探測用；每個引數各用一個新的求值器，因為快取依呼叫順序）。
  # 回傳 R 的數值向量，長度 = 這一行的列數
  # tensor = TRUE：回傳帶計算圖的張量、不檢查列對齊（elgm 的事前精度區塊用來對 φ 求導，TE91）
  eval_arg <- function(psi, ph, expr, tensor = FALSE) {
    st$psi <- psi
    st$n_t <- 1L
    st$n_g <- 0L
    st$n_u <- 0L
    st$n_x <- 0L
    st$n_f <- 0L
    st$reg <- list()
    st$reg_k <- integer(0)
    st$phi_flat <- list()
    ph <- torch_ir_apply_det(ph, prep)
    for (nm in names(ph)) {
      dm <- dim(model$ir$values[[nm]])
      if (length(dm) >= 2) {
        st$phi_flat[[nm]] <- ph[[nm]]
        assign(nm, structure(list(name = nm, dim = dm, st = st), class = "jphi"), envir = env)
      } else {
        assign(nm, ph[[nm]], envir = env)
      }
    }
    st$line <- 1L
    st$n_rows <- n_rows[1]
    st$mode <- "unit"
    v <- eval(expr, env)
    if (tensor) return(if (is_t(v)) v else tt(as.numeric(v)))
    v <- if (is_t(v)) as.numeric(v$detach()$reshape(-1L)) else as.numeric(v)
    if (length(v) == 1 && n_rows[1] != 1) v <- rep(v, n_rows[1])
    if (length(v) != n_rows[1]) stop("jaba.torch: an argument is not row-aligned")
    v
  }
  list(eval = eval_model, st = st, lines = lines, n_rows = n_rows, unit_t = unit_t, unit_loc = unit_loc,
    meta = function() meta, eval_arg = eval_arg)
}

# 一批：units 這些單位（升冪）的單位行求值器。任務 Z1b 的內層 active set 也用它建子批
torch_chunk_build <- function(prep, lay, shared, units) {
  lines <- prep$lines
  unit_ids <- which(vapply(lines, \(l) !l$glob, logical(1)))
  rows <- lapply(unit_ids, \(li) which(lines[[li]]$unit %in% units))
  unit_loc <- lapply(seq_along(unit_ids), \(q) match(lines[[unit_ids[q]]]$unit[rows[[q]]], units))
  ev <- torch_evaluator(prep, lay, shared, unit_ids, rows, unit_loc, length(units))
  list(units = units, ev = ev, n_p = length(units))
}

# 按單位切批：每一批是連續的單位，單位行只留那些單位的資料列；全域行另成一個求值器。
# 一行裡有些列不屬於任何單位（單位編號 n_unit + 1，例如不連到任何 Laplace 元素的觀測）時，那些列放進全域求值器
# （D1 之前這些列被漏掉；求積模式的 golden 沒有這種行，所以結果不變）
torch_chunks <- function(prep, lay, shared, n_chunk, n_t = 1L, k_dense = 0, d = 1L) {
  n_unit <- prep$n_unit
  lines <- prep$lines
  if (is.null(n_chunk)) n_chunk <- torch_auto_chunks(prep, n_t, k_dense, d)
  has_unit <- vapply(lines, \(l) !l$glob, logical(1))
  has_glob <- vapply(lines, \(l) l$glob || any(l$unit == n_unit + 1L), logical(1))
  unit_ids <- which(has_unit)
  glob_ids <- which(has_glob)
  mixed <- has_unit & has_glob
  n_chunk <- max(1L, min(as.integer(n_chunk), n_unit))
  cid <- if (n_chunk == 1) rep(1L, n_unit) else cut(seq_len(n_unit), n_chunk, labels = FALSE)
  chunks <- lapply(seq_len(n_chunk), \(cc) torch_chunk_build(prep, lay, shared, which(cid == cc)))
  glob <- if (length(glob_ids) > 0 && !any(mixed)) {
    torch_evaluator(prep, lay, shared, glob_ids)
  } else if (length(glob_ids) > 0) {
    prep_g <- prep
    for (li in which(mixed)) prep_g$lines[[li]]$glob <- TRUE
    rows_g <- lapply(glob_ids, \(li) which(lines[[li]]$unit == n_unit + 1L))
    torch_evaluator(prep_g, lay, shared, glob_ids, rows_g)
  }
  list(chunks = chunks, glob = glob)
}
