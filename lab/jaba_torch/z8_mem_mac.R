# Z8 記憶體實測腳本（Mac mini 單執行緒，獨立子行程 + /usr/bin/time -l）
# 比較 TMB vs torch_schur 在 g338、g330、synth_2000x50_d2 的 peak RSS 與行程內 RSS 增量

args <- commandArgs(trailingOnly = TRUE)

build_case <- function(case_id, ns_fork, reg, build_formals) {
  if (case_id %in% c("g338", "g330")) {
    rrow <- reg[reg$id == case_id, , drop = FALSE]
    cs <- read_case(file.path("checks/golden", rrow$path), case_id, ns_fork)
    a <- cs$args
    if (!is.null(cs$seed)) assign(".Random.seed", cs$seed, envir = globalenv())
    keep <- intersect(names(a), setdiff(build_formals, c("method", "control", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    b <- c(a[which(nms == "" | is.na(nms))], a[keep])
    b$method <- NULL
    b$control <- NULL
    return(do.call(jaba, b))
  }
  if (identical(case_id, "synth_2000x50_d2")) {
    set.seed(20261210L)
    n_p_big <- 2000L
    n_i_big <- 50L
    n_all <- n_p_big * n_i_big
    keep_big <- sort(sample.int(n_all, as.integer(n_all * 0.5)))
    person_big <- ((keep_big - 1L) %% n_p_big) + 1L
    item_big <- ((keep_big - 1L) %/% n_p_big) + 1L
    x_cov <- rnorm(n_p_big)
    th_big <- rnorm(n_p_big, 0, 0.8)
    z1_big <- rnorm(n_i_big, 0, 1)
    z2_big <- rnorm(n_i_big, 0, 1)
    r_true <- 0.35
    u_int_big <- 0.6 * z1_big
    u_slp_big <- 0.4 * (r_true * z1_big + sqrt(1 - r_true^2) * z2_big)
    eta_big <- -0.1 + (0.3 + u_slp_big[item_big]) * x_cov[person_big] + th_big[person_big] + u_int_big[item_big]
    y_big <- rbinom(length(keep_big), 1L, plogis(eta_big))
    return(jaba(jaba_model({
      mu ~ normal(0, 5)
      b_x ~ normal(0, 5)
      sigma_p ~ half_normal(2)
      s_int ~ half_normal(2)
      s_slope ~ half_normal(2)
      r ~ uniform(-1, 1)
      theta ~ laplace(normal(0, sigma_p, dim = n_p))
      z ~ laplace(normal(0, 1, dim = c(n_i, 2)))
      u_int <- s_int * z[item, 1]
      u_slope <- s_slope * (r * z[item, 1] + sqrt(1 - r^2) * z[item, 2])
      y ~ bernoulli(logit = mu + (b_x + u_slope) * x_p[person] + theta[person] + u_int)
    }), list(y = y_big, person = person_big, item = item_big, x_p = x_cov, n_p = n_p_big, n_i = n_i_big)))
  }
  stop("Unknown case_id: ", case_id)
}

if (length(args) >= 3L && identical(args[1L], "--worker")) {
  case_id <- args[2L]
  backend <- args[3L]

  suppressMessages(pkgload::load_all(".", quiet = TRUE))
  ns_fork <- environment(jaba)
  source("checks/golden/tools/guard_jaba_ns.R")
  options(jaba.internal_bugs = TRUE)
  torch::torch_set_num_threads(1L)

  reg <- read.csv("checks/golden/registry.csv", stringsAsFactors = FALSE)
  build_formals <- names(formals(jaba_build_code))

  t0 <- proc.time()[["elapsed"]]
  rss0 <- as.numeric(ps::ps_memory_info()[["rss"]])
  m <- build_case(case_id, ns_fork, reg, build_formals)
  par0 <- m$obj$par
  if (identical(backend, "tmb")) {
    rss_pre_obj <- rss0
    f <- as.numeric(m$obj$fn(par0))
    g <- as.numeric(m$obj$gr(par0))
  } else if (identical(backend, "schur")) {
    rss_pre_obj <- as.numeric(ps::ps_memory_info()[["rss"]])
    obj <- torch_laplace_obj(m)
    f <- as.numeric(obj$fn(par0))
    g <- as.numeric(obj$gr(par0))
  } else {
    stop("Unknown backend: ", backend)
  }
  gc(FALSE)
  rss1 <- as.numeric(ps::ps_memory_info()[["rss"]])
  elapsed <- proc.time()[["elapsed"]] - t0

  cat(sprintf(
    "WORKER_RESULT|case=%s|backend=%s|rss_before_mb=%.2f|rss_pre_obj_mb=%.2f|rss_after_mb=%.2f|rss_delta_mb=%.2f|elapsed_sec=%.3f|f=%.6f|gnorm=%.6f\n",
    case_id, backend,
    rss0 / (1024^2), rss_pre_obj / (1024^2), rss1 / (1024^2),
    (rss1 - rss_pre_obj) / (1024^2), elapsed, f, sqrt(sum(g^2))
  ))
  quit(save = "no", status = 0L)
}

# Driver mode
cases <- c("g338", "g330", "synth_2000x50_d2")
backends <- c("tmb", "schur")
rows <- list()
log_lines <- character(0)

parse_time_metric <- function(lines, pattern) {
  hit <- grep(pattern, lines, value = TRUE)
  if (length(hit) == 0L) return(NA_real_)
  val <- sub(paste0("^\\s*([0-9]+)\\s+", pattern, ".*$"), "\\1", hit[1L])
  suppressWarnings(as.numeric(val))
}

for (cid in cases) {
  for (bk in backends) {
    cmd <- "/usr/bin/time"
    cmd_args <- c("-l", "Rscript", "lab/jaba_torch/z8_mem_mac.R", "--worker", cid, bk)
    out <- system2(cmd, args = cmd_args, stdout = TRUE, stderr = TRUE)
    log_lines <- c(log_lines, sprintf("=== %s [%s] ===", cid, bk), out)

    wline <- grep("^WORKER_RESULT\\|", out, value = TRUE)
    if (length(wline) == 0L) {
      stop("Worker failed for ", cid, " [", bk, "]:\n", paste(out, collapse = "\n"))
    }
    kv <- strsplit(sub("^WORKER_RESULT\\|", "", wline[1L]), "\\|")[[1L]]
    vals <- setNames(sub("^[^=]+=", "", kv), sub("=.*$", "", kv))

    max_rss_bytes <- parse_time_metric(out, "maximum resident set size")
    peak_fp_bytes <- parse_time_metric(out, "peak memory footprint")

    rows[[length(rows) + 1L]] <- data.frame(
      case = cid,
      backend = bk,
      peak_rss_mb = round(max_rss_bytes / (1024^2), 2),
      peak_footprint_mb = round(peak_fp_bytes / (1024^2), 2),
      rss_before_mb = as.numeric(vals[["rss_before_mb"]]),
      rss_pre_obj_mb = as.numeric(vals[["rss_pre_obj_mb"]]),
      rss_after_mb = as.numeric(vals[["rss_after_mb"]]),
      rss_delta_mb = as.numeric(vals[["rss_delta_mb"]]),
      elapsed_sec = as.numeric(vals[["elapsed_sec"]]),
      stringsAsFactors = FALSE
    )
  }
}

df <- do.call(rbind, rows)
df$peak_rss_ratio_vs_tmb <- NA_real_
for (cid in cases) {
  tmb_rss <- df$peak_rss_mb[df$case == cid & df$backend == "tmb"]
  idx <- df$case == cid
  df$peak_rss_ratio_vs_tmb[idx] <- round(df$peak_rss_mb[idx] / tmb_rss, 3)
}

write.csv(df, "lab/jaba_torch/z8_mem_mac.csv", row.names = FALSE)
writeLines(log_lines, "lab/jaba_torch/z8_mem_mac.log")
print(df)
