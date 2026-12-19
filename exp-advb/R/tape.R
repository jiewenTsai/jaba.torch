# exp-advb：把 lj 換成 lumos 的重播（2026-12-18）。資料是輸入，一份重播步驟給所有的塊用
# 錄完用另一組人數與節點數再比一次值與梯度（實驗記錄 TE252：lj 在 R 讀形狀會把 n 或 S 寫死，有的寫法不報錯）
# 不能錄、比不過、沒有 lumos 時退回 R 的 lj，並把原因放在 attr(, "why")
advb_tape_lj <- function(lj, par, data, d, tol = 1e-9) {
  back <- function(why) structure(lj, backend = "r", why = why)
  if (!requireNamespace("lumos", quietly = TRUE)) return(back("lumos is not installed"))
  np <- length(par)
  nd <- length(data)
  flat <- function(...) {
    x <- list(...)
    lj(stats::setNames(x[seq_len(np)], names(par)), x[[np + 1L]], stats::setNames(x[np + 1L + seq_len(nd)], names(data)))
  }
  n_all <- data[[1L]]$shape[1L]
  ex <- function(n, S, seed, from = 1L) {
    torch_manual_seed(seed)
    c(lapply(unname(par), \(t) t$detach()$clone()$requires_grad_(TRUE)), list(torch_randn(c(n, S, d), dtype = advb_dt)$requires_grad_(TRUE)),
      lapply(unname(data), \(t) t$narrow(1L, from, n)))
  }
  n1 <- min(n_all, 6L)
  tp <- tryCatch(lumos::lumos_tape(flat, ex(n1, 3L, 1L)), error = \(e) conditionMessage(e))
  if (is.character(tp)) return(back(paste("recording failed:", tp)))
  # 第二組形狀：人數與節點數都不同（n_all <= 4 時也要換不同人數，避免 n 寫死沒抓到）
  n2 <- if (n_all <= 4L && n_all >= 2L) n_all - 1L else min(n_all, 4L)
  x <- ex(n2, 5L, 2L, from = n_all - n2 + 1L)
  cmp <- tryCatch({
    one <- function(h) {
      y <- do.call(h, x)
      c(as.numeric(y$detach()), unlist(lapply(advb_grad(y$sum(), x[seq_len(np + 1L)]), \(t) as.numeric(t$detach()))))
    }
    a <- one(tp)
    b <- one(flat)
    if (length(a) != length(b)) Inf else max(abs(a - b) / (1 + abs(b)))
  }, error = \(e) conditionMessage(e))
  if (is.character(cmp)) return(back(paste("replay at another shape failed:", cmp)))
  if (!isTRUE(cmp < tol)) return(back(sprintf("replay at another shape differs (%.2e)", cmp)))
  # 整份資料逐塊再比一次值（一次前向）：lj 若看資料內容分支，前幾個單位錄不到另一條路（對抗審查 C3）
  full <- tryCatch(with_no_grad({
    worst <- 0
    for (a in seq(1L, n_all, by = 5000L)) {
      x <- ex(min(5000L, n_all - a + 1L), 2L, 3L, from = a)
      b <- do.call(flat, x)
      worst <- max(worst, as.numeric(((do.call(tp, x) - b)$abs() / (1 + b$abs()))$max()$item()))
    }
    worst
  }), error = \(e) conditionMessage(e))
  if (is.character(full)) return(back(paste("replay on the full data failed:", full)))
  if (!isTRUE(full < tol)) return(back(sprintf("replay on the full data differs (%.2e): does the function branch on the data?", full)))
  structure(function(par, u, dat) do.call(tp, c(unname(par), list(u), unname(dat))), backend = "lumos_tape", n_ops = attr(tp, "n_ops"))
}
