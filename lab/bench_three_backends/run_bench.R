#!/usr/bin/env Rscript
# 完整 4 後端 × 6 情境跨引擎基準測試（支援 Linux 與 macOS）
#
# 後端：
#   - rtmb_tmb   : jaba::jaba_ml(..., control = list(laplace_engine = "tmb"))
#   - rtmb_louis : jaba::jaba_ml(..., control = list(laplace_engine = "louis"))
#   - rtmb_anvl  : jaba::jaba_ml(..., control = list(backend = "anvl"))
#   - jaba_torch : jaba.torch::jaba_fit(..., method = "ml")
#
# 用法：
#   Rscript run_bench.R                     # 預設多執行緒（mt）
#   Rscript run_bench.R --mode=st           # 單執行緒（OPENBLAS/OMP=1）
#   Rscript run_bench.R --mode=both         # 先跑多執行緒，再跑單執行緒
#   Rscript run_bench.R --timeout=1800      # 單格最長秒數（預設 1800 秒）

args <- commandArgs(trailingOnly = TRUE)
get_opt <- function(prefix, default) {
  hit <- grep(paste0("^", prefix, "="), args, value = TRUE)
  if (length(hit) > 0L) sub(paste0("^", prefix, "="), "", hit[1L]) else default
}
mode_arg <- match.arg(get_opt("--mode", "mt"), c("mt", "st", "both"))
timeout_sec <- as.integer(get_opt("--timeout", "1800"))

# 取得腳本所在目錄（不管從哪裡呼叫 Rscript 都能正確定位 worker.R 與輸出路徑）
script_file <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1L])
root <- if (!is.na(script_file) && nzchar(script_file)) dirname(normalizePath(script_file)) else getwd()
dir.create(file.path(root, "tmp"), showWarnings = FALSE, recursive = TRUE)

sysname <- Sys.info()[["sysname"]]
is_linux <- identical(sysname, "Linux")
has_usr_time <- file.exists("/usr/bin/time")
has_timeout <- nzchar(Sys.which("timeout"))

# 模擬資料產生器（固定種子，所有後端吃完全相同的資料）
sim_ri_rasch <- function(N, J, seed = 101L) {
  set.seed(seed)
  th <- rnorm(N, 0, 1)
  b <- rnorm(J, 0.2, 0.7)
  p <- rep(seq_len(N), each = J)
  i <- rep(seq_len(J), times = N)
  y <- rbinom(N * J, 1L, plogis(th[p] - b[i]))
  list(y = y, p = p, i = i, N = N, J = J)
}

sim_ri_tppcm <- function(N, J, H = 2L, seed = 202L) {
  set.seed(seed)
  th <- rnorm(N, 0, 1)
  la <- matrix(rnorm(J * H, 0, 0.3), J, H)
  b  <- t(apply(matrix(rnorm(J * H, 0, 0.8), J, H), 1L, sort))
  p <- rep(seq_len(N), each = J)
  i <- rep(seq_len(J), times = N)
  y <- integer(N * J)
  for (r in seq_along(y)) {
    jj <- i[r]; pp <- p[r]
    z <- c(0, cumsum(exp(la[jj, ]) * (th[pp] - b[jj, ])))
    pr <- exp(z - max(z)); pr <- pr / sum(pr)
    y[r] <- sample.int(H + 1L, 1L, prob = pr)
  }
  list(y = y, p = p, i = i, N = N, J = J, H = H)
}

sim_ccrem <- function(P, I, seed = 303L) {
  set.seed(seed)
  up <- rnorm(P, 0, 1.0)
  ui <- rnorm(I, 0, 0.6)
  person <- rep(seq_len(P), each = I)
  item <- rep(seq_len(I), times = P)
  y <- rbinom(P * I, 1L, plogis(0.2 + up[person] + ui[item]))
  list(y = y, person = person, item = item, P = P, I = I)
}

all_backends <- c("rtmb_tmb", "rtmb_louis", "rtmb_anvl", "jaba_torch")

scenarios <- list(
  list(tag = "ri_rasch_400x15",  group = "ri_rasch", size = "400 × 15",  model = "ri_rasch", dat = sim_ri_rasch(400L, 15L)),
  list(tag = "ri_rasch_1000x20", group = "ri_rasch", size = "1000 × 20", model = "ri_rasch", dat = sim_ri_rasch(1000L, 20L)),
  list(tag = "ri_tppcm_400x10",  group = "ri_tppcm", size = "400 × 10",  model = "ri_tppcm", dat = sim_ri_tppcm(400L, 10L, 2L)),
  list(tag = "ri_tppcm_1000x15", group = "ri_tppcm", size = "1000 × 15", model = "ri_tppcm", dat = sim_ri_tppcm(1000L, 15L, 2L, seed = 203L)),
  list(tag = "ccrem_300x20",     group = "ccrem",    size = "300 × 20",  model = "ccrem",    dat = sim_ccrem(300L, 20L)),
  list(tag = "ccrem_1000x30",    group = "ccrem",    size = "1000 × 30", model = "ccrem",    dat = sim_ccrem(1000L, 30L))
)

parse_rss_mb <- function(time_log) {
  if (!file.exists(time_log)) return(NA_real_)
  tlines <- readLines(time_log, warn = FALSE)
  if (is_linux) {
    # GNU time -v: "Maximum resident set size (kbytes): 123456"
    ln <- grep("Maximum resident set size", tlines, value = TRUE)
    if (length(ln) == 0L) return(NA_real_)
    kb <- as.numeric(sub(".*:\\s*([0-9]+).*", "\\1", ln[1L]))
    return(kb / 1024)
  } else {
    # macOS /usr/bin/time -l: "  123456789  maximum resident set size"
    ln <- grep("maximum resident set size", tlines, value = TRUE)
    if (length(ln) == 0L) return(NA_real_)
    bytes <- as.numeric(sub("^\\s*([0-9]+).*", "\\1", ln[1L]))
    return(bytes / (1024^2))
  }
}

run_cell <- function(sc, data_rds, backend, thread_mode) {
  # CCREM 為雙層 laplace+laplace，架構上不適用專打 quad+laplace 的 louis / anvl
  if (sc$model == "ccrem" && backend %in% c("rtmb_louis", "rtmb_anvl")) {
    cat(sprintf("Skipping %-17s | %-10s | %s : 不適用（僅限 quad+laplace）\n", sc$tag, backend, thread_mode))
    return(list(
      tag = sc$tag, group = sc$group, size = sc$size, model = sc$model,
      backend = backend, thread_mode = thread_mode,
      status = "na_arch", ok = FALSE, nll = NA_real_, par = numeric(),
      wall_sec = NA_real_, warm_sec = NA_real_, peak_rss_mb = NA_real_,
      convergence = NA_integer_, error = "僅限 quadrature + laplace"
    ))
  }

  out_rds  <- file.path(root, "tmp", sprintf("%s__%s__%s.rds", sc$tag, backend, thread_mode))
  time_log <- file.path(root, "tmp", sprintf("%s__%s__%s.time", sc$tag, backend, thread_mode))
  unlink(c(out_rds, time_log))

  env_prefix <- if (thread_mode == "st") "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 " else ""
  time_cmd <- if (has_usr_time) {
    if (is_linux) "/usr/bin/time -v " else "/usr/bin/time -l "
  } else {
    ""
  }
  to_cmd <- if (has_timeout && is.finite(timeout_sec) && timeout_sec > 0L) {
    sprintf("timeout %d ", timeout_sec)
  } else {
    ""
  }

  cmd <- sprintf(
    "%s%s%sRscript %s %s %s %s %s 2> %s",
    env_prefix, to_cmd, time_cmd,
    shQuote(file.path(root, "worker.R")),
    shQuote(data_rds), shQuote(sc$model), shQuote(backend), shQuote(out_rds), shQuote(time_log)
  )
  cat(sprintf("Running  %-17s | %-10s | %s ... ", sc$tag, backend, thread_mode))
  flush.console()
  exit_code <- system(cmd)
  rss_mb <- parse_rss_mb(time_log)

  if (file.exists(out_rds)) {
    r <- readRDS(out_rds)
  } else {
    r <- list(
      model = sc$model, backend = backend, ok = FALSE,
      status = if (exit_code == 124L) "timeout" else "error",
      nll = NA_real_, par = numeric(), wall_sec = NA_real_, warm_sec = NA_real_,
      convergence = NA_integer_,
      error = if (exit_code == 124L) sprintf("逾時 (>%ds)", timeout_sec) else sprintf("exit %d", exit_code)
    )
  }
  r$tag <- sc$tag
  r$group <- sc$group
  r$size <- sc$size
  r$thread_mode <- thread_mode
  r$peak_rss_mb <- rss_mb

  cat(sprintf("%-11s nll=%-10s wall=%-7s warm=%-7s rss=%-6s %s\n",
    r$status,
    if (is.finite(r$nll)) sprintf("%.4f", r$nll) else "-",
    if (is.finite(r$wall_sec)) sprintf("%.2fs", r$wall_sec) else "-",
    if (is.finite(r$warm_sec)) sprintf("%.2fs", r$warm_sec) else "-",
    if (is.finite(rss_mb)) sprintf("%.0fMB", rss_mb) else "-",
    if (nzchar(r$error)) substr(r$error, 1L, 65L) else ""
  ))
  r
}

hardware_info <- function() {
  cpu <- if (is_linux) {
    ln <- grep("^model name", readLines("/proc/cpuinfo", warn = FALSE), value = TRUE)
    if (length(ln) > 0L) trimws(sub(".*:", "", ln[1L])) else Sys.info()[["machine"]]
  } else {
    tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE)[1L], error = function(e) Sys.info()[["machine"]])
  }
  cores <- parallel::detectCores(logical = TRUE)
  ram_gb <- if (is_linux) {
    ln <- grep("^MemTotal:", readLines("/proc/meminfo", warn = FALSE), value = TRUE)
    if (length(ln) > 0L) round(as.numeric(gsub("[^0-9]", "", ln[1L])) / (1024^2), 1) else NA_real_
  } else {
    tryCatch(round(as.numeric(system("sysctl -n hw.memsize", intern = TRUE)[1L]) / (1024^3), 1), error = function(e) NA_real_)
  }
  list(os = paste(Sys.info()[["sysname"]], Sys.info()[["release"]]), cpu = cpu, cores = cores, ram_gb = ram_gb)
}

pkg_versions <- function() {
  pkgs <- c("jaba.ir", "lumos", "jaba.torch", "jaba", "RTMB", "TMB", "torch", "anvl", "pjrt", "stablehlo")
  vapply(pkgs, \(p) if (requireNamespace(p, quietly = TRUE)) as.character(utils::packageVersion(p)) else "未安裝", character(1))
}

fmt_report <- function(tab, thread_mode, hw, pvers) {
  mode_label <- if (thread_mode == "mt") "預設多執行緒（系統預設執行緒數）" else "單執行緒（OPENBLAS/OMP/MKL = 1）"
  lines <- c(
    sprintf("# 四後端跨引擎完整基準報告（%s）", if (thread_mode == "mt") "多執行緒" else "單執行緒"),
    "",
    sprintf("- **日期**：%s", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
    sprintf("- **系統**：%s｜CPU：%s（%d 執行緒）｜RAM：%.1f GB", hw$os, hw$cpu, hw$cores, hw$ram_gb),
    sprintf("- **執行緒模式**：%s", mode_label),
    sprintf("- **R 版本**：%s", R.version.string),
    sprintf("- **套件版本**：%s", paste(sprintf("`%s %s`", names(pvers), pvers), collapse = ", ")),
    "",
    "### 後端說明",
    "- `rtmb_tmb`：`jaba::jaba_ml(..., control = list(laplace_engine = \"tmb\"))`（標準 TMB 展開磁帶）",
    "- `rtmb_louis`：`jaba::jaba_ml(..., control = list(laplace_engine = \"louis\"))`（結構化 Louis，專打 `quad + laplace`）",
    "- `rtmb_anvl`：`jaba::jaba_ml(..., control = list(backend = \"anvl\"))`（Louis 核心換成 XLA JIT，專打 `quad + laplace`）",
    "- `jaba_torch`：`jaba.torch::jaba_fit(..., method = \"ml\")`（純 `torch` + `lumos` 後端）",
    ""
  )

  groups <- list(
    list(id = "ri_rasch", title = "1. 隨機試題 Rasch IRT（`quadrature(7) + laplace()`，含 `log` 轉換）"),
    list(id = "ri_tppcm", title = "2. 隨機試題 TPPCM（`quadrature(7) + laplace()`，多分類 2 維隨機試題）"),
    list(id = "ccrem",    title = "3. 交叉隨機效果 IRT / CCREM（`laplace() + laplace()`）")
  )

  for (g in groups) {
    sub_tab <- tab[tab$group == g$id, , drop = FALSE]
    lines <- c(lines, paste0("## ", g$title), "",
      "| 規模 | 後端 | 狀態 | 時間（冷 / 暖） | 峰值記憶體 | `-logLik` | 與基準最大參數差 |",
      "|---|---|---|---:|---:|---:|---:|")
    for (r_i in seq_len(nrow(sub_tab))) {
      row <- sub_tab[r_i, ]
      st_txt <- switch(row$status,
        ok = "OK",
        na_arch = "不適用（僅限 quad+laplace）",
        unsupported = paste0("不支援（", substr(row$error, 1L, 45L), "）"),
        timeout = row$error,
        paste0("失敗（", substr(row$error, 1L, 45L), "）")
      )
      t_txt <- if (is.finite(row$wall_sec)) {
        if (is.finite(row$warm_sec)) sprintf("%.2f s / %.2f s", row$wall_sec, row$warm_sec) else sprintf("%.2f s", row$wall_sec)
      } else {
        "—"
      }
      rss_txt <- if (is.finite(row$peak_rss_mb)) sprintf("%.0f MB", row$peak_rss_mb) else "—"
      nll_txt <- if (is.finite(row$nll)) sprintf("%.4f", row$nll) else "—"
      dif_txt <- if (is.finite(row$max_par_diff)) {
        if (row$max_par_diff == 0) "基準" else sprintf("%.2e", row$max_par_diff)
      } else {
        "—"
      }
      lines <- c(lines, sprintf("| `%s` | `%s` | %s | %s | %s | %s | %s |",
        row$size, row$backend, st_txt, t_txt, rss_txt, nll_txt, dif_txt))
    }
    lines <- c(lines, "")
  }
  lines
}

run_mode <- function(thread_mode) {
  cat(sprintf("\n==================== MODE: %s ====================\n", thread_mode))
  all_res <- list()
  for (sc in scenarios) {
    data_rds <- file.path(root, "tmp", paste0(sc$tag, ".rds"))
    if (!file.exists(data_rds)) saveRDS(sc$dat, data_rds)
    for (bk in all_backends) {
      all_res[[length(all_res) + 1L]] <- run_cell(sc, data_rds, bk, thread_mode)
    }
  }

  rows <- lapply(all_res, \(r) {
    # 基準優先序：rtmb_tmb > rtmb_louis > rtmb_anvl
    refs <- Filter(\(x) x$tag == r$tag && grepl("^rtmb_", x$backend) && isTRUE(x$ok), all_res)
    ref <- if (length(refs) > 0L) refs[[1L]] else NULL
    nll_diff <- if (!is.null(ref) && isTRUE(r$ok)) abs(r$nll - ref$nll) else NA_real_
    par_diff <- if (!is.null(ref) && isTRUE(r$ok) && length(r$par) == length(ref$par)) {
      max(abs(unname(r$par) - unname(ref$par)))
    } else {
      NA_real_
    }
    data.frame(
      scenario = r$tag, group = r$group, size = r$size, model = r$model,
      backend = r$backend, thread_mode = thread_mode,
      status = r$status, ok = isTRUE(r$ok),
      nll = r$nll, nll_diff = nll_diff, max_par_diff = par_diff,
      wall_sec = round(r$wall_sec, 3), warm_sec = round(r$warm_sec, 3),
      peak_rss_mb = round(r$peak_rss_mb, 1),
      convergence = if (length(r$convergence) == 1L) r$convergence else NA_integer_,
      error = r$error,
      stringsAsFactors = FALSE
    )
  })
  tab <- do.call(rbind, rows)
  csv_path <- file.path(root, sprintf("results_%s.csv", thread_mode))
  rds_path <- file.path(root, sprintf("results_%s.rds", thread_mode))
  rep_path <- file.path(root, sprintf("REPORT_%s.md", thread_mode))
  write.csv(tab, csv_path, row.names = FALSE)
  saveRDS(all_res, rds_path)

  hw <- hardware_info()
  pvers <- pkg_versions()
  writeLines(fmt_report(tab, thread_mode, hw, pvers), rep_path)
  cat(sprintf("\n已輸出：%s 與 %s\n", csv_path, rep_path))
  invisible(tab)
}

modes_to_run <- if (mode_arg == "both") c("mt", "st") else mode_arg
for (md in modes_to_run) run_mode(md)

writeLines(capture.output(sessionInfo()), file.path(root, "session_info.txt"))
cat("\n全部基準完成！\n")
