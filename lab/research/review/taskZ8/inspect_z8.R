# Z8 事前準備：唯讀檢查 13 個交叉案與 16 個兩層巢套案在 checks/golden/ 中的實際結構
suppressMessages(pkgload::load_all(".", quiet = TRUE))
ns_fork <- environment(jaba)
source("checks/golden/tools/guard_jaba_ns.R")
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)

ver <- read.csv("lab/research/review/taskZ6/z6_verdicts.csv", stringsAsFactors = FALSE)
reg <- read.csv("checks/golden/registry.csv", stringsAsFactors = FALSE)

cross_ids <- ver$id[grepl("交叉", ver$reason)]
nest_ids <- ver$id[grepl("兩層巢套", ver$reason)]
cat("Crossed (", length(cross_ids), "): ", paste(cross_ids, collapse = ", "), "\n", sep = "")
cat("Nested  (", length(nest_ids), "): ", paste(nest_ids, collapse = ", "), "\n", sep = "")

build_formals <- names(formals(jaba_build_code))

# 計算對稱矩陣的連通元件
comp_stats <- function(H) {
  n <- nrow(H)
  if (n == 0) return(list(n_comp = 0L, max_comp = 0L, sizes = integer(0), dens_max = NA_real_))
  Hs <- H + Matrix::t(H)
  adj <- as(Hs, "TsparseMatrix")
  ii <- adj@i + 1L
  jj <- adj@j + 1L
  nb <- split(jj, factor(ii, levels = seq_len(n)))
  comp <- integer(n)
  cid <- 0L
  for (v0 in seq_len(n)) {
    if (comp[v0] != 0L) next
    cid <- cid + 1L
    q <- v0; comp[v0] <- cid; hq <- 1L
    while (hq <= length(q)) {
      u0 <- q[hq]; hq <- hq + 1L
      unv <- nb[[u0]][comp[nb[[u0]]] == 0L]
      if (length(unv)) { comp[unv] <- cid; q <- c(q, unv) }
    }
  }
  csz <- tabulate(comp, cid)
  big_v <- which(comp == which.max(csz))
  Hsub <- Hs[big_v, big_v, drop = FALSE]
  list(n_comp = cid, max_comp = max(csz), sizes = csz, dens_max = Matrix::nnzero(Hsub) / (length(big_v)^2))
}

build_case <- function(id, rrow) {
  cs <- read_case(file.path("checks/golden", rrow$path), id, ns_fork)
  a <- cs$args
  if (!is.null(cs$seed)) assign(".Random.seed", cs$seed, envir = globalenv())
  if (isTRUE(rrow$is_cut)) {
    # 只取原 args 改用 tmb 配適再取兩階段
    a$method <- "ml"
    a$control <- utils::modifyList(a$control %||% list(), list(laplace_engine = "tmb"))
    fr <- suppressWarnings(suppressMessages(do.call(jaba_build_code, a, quote = TRUE)))
    list(case = cs, mods = list(stage1 = fr$modular$stage1$model, stage2 = fr$model))
  } else {
    keep <- intersect(names(a), setdiff(build_formals, c("method", "control", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    b <- c(a[which(nms == "" | is.na(nms))], a[keep])
    b$method <- NULL
    b$control <- NULL
    m <- suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
    list(case = cs, mods = list(m = m))
  }
}

inspect_one <- function(id, kind) {
  rrow <- reg[reg$id == id, , drop = FALSE]
  built <- tryCatch(build_case(id, rrow), error = function(e) e)
  if (inherits(built, "error")) {
    return(list(
      row = data.frame(
        id = id, module = "ERR", kind = kind, ok = FALSE,
        file = rrow$file, test = substr(rrow$test, 1, 70),
        psych = rrow$psych, lap_class = rrow$lap_class,
        torch_layers = rrow$torch_layers, sr_mode = "",
        n_par = rrow$n_par, n_obs = NA_integer_,
        sr_vars = rrow$sr, rnd_vars = rrow$random,
        k_sr = NA_integer_, k_rnd = NA_integer_,
        u_rnd_n = NA_integer_, u_rnd_maxd = NA_integer_,
        H_nrow = NA_integer_, nnz_H = NA_integer_,
        n_comp = NA_integer_, max_comp = NA_integer_, max_comp_dens = NA_real_,
        dens = "", sp_info = paste0("ERR: ", conditionMessage(built)),
        stringsAsFactors = FALSE
      ),
      detail = paste0("=== ", id, " (", kind, ") ERROR: ", conditionMessage(built), "\n")
    ))
  }
  a <- built$case$args
  m_arg <- a[[1]]
  code_txt <- if (is.list(m_arg) && !is.null(m_arg$expr)) {
    paste(deparse(m_arg$expr, width.cutoff = 500L), collapse = "\n")
  } else {
    paste(deparse(m_arg, width.cutoff = 500L), collapse = "\n")
  }
  out_rows <- list()
  details <- character(0)
  for (mn in names(built$mods)) {
    mm <- built$mods[[mn]]
    rnd <- mm$layers$random
    sr <- mm$layers$sr
    marg <- mm$layers$marginalize
    sr_mode <- if (length(sr) == 0) "none" else if (!is.null(mm$sr_adaptive) && any(unlist(mm$sr_adaptive) > 0)) "adaptive" else if (isTRUE(mm$sr_grid)) "grid" else paste0(mm$layers$sr_kind %||% "sr", collapse = ",")
    # 檢查 ir$layer 的確切方法
    lay_tbl <- if (!is.null(mm$ir$layer)) {
      paste(sprintf("%s:%s", mm$ir$layer$var, mm$ir$layer$method), collapse = "; ")
    } else ""
    rnd_dims <- if (length(rnd)) {
      paste(vapply(rnd, \(v) {
        dm <- dim(mm$inits[[v]])
        n_el <- length(mm$idx[[v]])
        if (is.null(dm)) sprintf("%s[%d]", v, n_el) else sprintf("%s[%s](%d)", v, paste(dm, collapse = "x"), n_el)
      }, character(1)), collapse = "; ")
    } else ""
    sr_dims <- if (length(sr)) {
      paste(vapply(sr, \(v) {
        dm <- dim(mm$inits[[v]])
        n_el <- length(mm$idx[[v]])
        if (is.null(dm)) sprintf("%s[%d]", v, n_el) else sprintf("%s[%s](%d)", v, paste(dm, collapse = "x"), n_el)
      }, character(1)), collapse = "; ")
    } else ""
    k_rnd <- sum(vapply(rnd, \(v) length(mm$idx[[v]]), integer(1)))
    k_sr <- sum(vapply(sr, \(v) length(mm$idx[[v]]), integer(1)))

    ul_rnd <- if (length(rnd)) tryCatch(unit_labels(mm$ir, rnd, character(), mm$idx), error = function(e) e) else NULL
    u_rnd_n <- if (is.list(ul_rnd) && !inherits(ul_rnd, "error")) ul_rnd$n_unit else NA_integer_
    u_rnd_maxd <- if (is.list(ul_rnd) && !inherits(ul_rnd, "error")) max(tabulate(ul_rnd$elem_unit, ul_rnd$n_unit)) else NA_integer_

    sp_info <- ""
    nnz_H <- NA_integer_; H_nrow <- NA_integer_
    n_comp <- NA_integer_; max_comp <- NA_integer_; max_comp_dens <- NA_real_
    if (!is.null(mm$obj) && length(mm$obj$env$random) > 0) {
      H <- tryCatch(mm$obj$env$spHess(random = TRUE), error = function(e) e)
      if (!inherits(H, "error")) {
        Hs <- H + Matrix::t(H)
        H_nrow <- nrow(Hs)
        nnz_H <- Matrix::nnzero(Hs)
        cs <- comp_stats(H)
        n_comp <- cs$n_comp
        max_comp <- cs$max_comp
        max_comp_dens <- cs$dens_max

        r_names <- names(mm$obj$env$par)[mm$obj$env$random]
        vns <- unique(r_names)
        var_pos <- lapply(stats::setNames(vns, vns), \(rv) which(r_names == rv))
        blk_summary <- vapply(vns, \(rv) {
          idx_v <- var_pos[[rv]]
          Hsub <- Hs[idx_v, idx_v, drop = FALSE]
          cs2 <- comp_stats(Hsub)
          dens <- Matrix::nnzero(Hsub) / (length(idx_v)^2)
          sprintf("%s(n=%d, nblk=%d, blksz=%s, dens=%.3f)", rv, length(idx_v),
                  cs2$n_comp, paste(unique(sort(cs2$sizes)), collapse = "/"), dens)
        }, character(1))
        x_summary <- character(0)
        if (length(vns) >= 2) {
          for (a1 in seq_len(length(vns) - 1)) {
            for (a2 in (a1 + 1):length(vns)) {
              Hx <- Hs[var_pos[[vns[a1]]], var_pos[[vns[a2]]], drop = FALSE]
              x_summary <- c(x_summary, sprintf("%s x %s: nnz=%d (dens=%.3f)",
                vns[a1], vns[a2], Matrix::nnzero(Hx), Matrix::nnzero(Hx) / length(Hx)))
            }
          }
        }
        sp_info <- paste(c(blk_summary, x_summary), collapse = " | ")
      }
    }

    dens_list <- unique(vapply(mm$ir$lines, \(l) if (!is.null(l$dens)) as.character(l$dens[[1]]) else "", character(1)))
    dens_list <- dens_list[nzchar(dens_list)]
    n_obs <- if (!is.null(a$data$y)) length(a$data$y) else if (!is.null(a$data$r2)) length(a$data$r2) else NA_integer_

    ms <- tryCatch(model_structure(mm), error = function(e) NULL)
    ms_txt <- if (!is.null(ms)) paste(utils::capture.output(print(ms)), collapse = "\n") else ""

    out_rows[[mn]] <- data.frame(
      id = id, module = mn, kind = kind, ok = TRUE,
      file = rrow$file, test = substr(rrow$test, 1, 70),
      psych = rrow$psych, lap_class = rrow$lap_class,
      torch_layers = rrow$torch_layers, sr_mode = lay_tbl,
      n_par = length(mm$obj$par), n_obs = n_obs,
      sr_vars = sr_dims, rnd_vars = rnd_dims,
      k_sr = k_sr, k_rnd = k_rnd,
      u_rnd_n = u_rnd_n, u_rnd_maxd = u_rnd_maxd,
      H_nrow = H_nrow, nnz_H = nnz_H,
      n_comp = n_comp, max_comp = max_comp, max_comp_dens = round(max_comp_dens, 4),
      dens = paste(dens_list, collapse = " "),
      sp_info = sp_info,
      stringsAsFactors = FALSE
    )
    details <- c(details, paste0(
      "=== ", id, " [", mn, "] (", kind, ") ", rrow$file, " :: ", rrow$test, "\n",
      "  n_par=", length(mm$obj$par), " n_obs=", n_obs, " dens=[", paste(dens_list, collapse = " "), "]\n",
      "  ir$layer: ", lay_tbl, "\n",
      "  layers: sr=[", sr_dims, "] rnd=[", rnd_dims, "] marg=[", paste(marg, collapse = ","), "]\n",
      "  unit_labels(rnd): n_unit=", u_rnd_n, " max_d=", u_rnd_maxd, "\n",
      "  spHess(sym): nrow=", H_nrow, " nnz=", nnz_H, " n_comp=", n_comp, " max_comp=", max_comp,
      " dens=", round(max_comp_dens, 4), "\n",
      "  blocks: ", sp_info, "\n",
      "  code:\n", code_txt, "\n",
      if (nzchar(ms_txt)) paste0("  model_structure:\n", ms_txt, "\n") else "", "\n"
    ))
  }
  list(row = do.call(rbind, out_rows), detail = paste(details, collapse = ""))
}

res_cross <- lapply(cross_ids, inspect_one, kind = "crossed")
res_nest <- lapply(nest_ids, inspect_one, kind = "nested")
all_res <- c(res_cross, res_nest)

df <- do.call(rbind, lapply(all_res, `[[`, "row"))
write.csv(df, "lab/research/review/taskZ8/z8_inventory.csv", row.names = FALSE)
writeLines(vapply(all_res, `[[`, character(1), "detail"), "lab/research/review/taskZ8/z8_details.txt")

cat("\n=== SUMMARY TABLE (CROSSED) ===\n")
print(df[df$kind == "crossed", c("id", "ok", "torch_layers", "sr_mode", "sr_vars", "rnd_vars", "H_nrow", "n_comp", "max_comp", "max_comp_dens")], row.names = FALSE)
cat("\n--- CROSSED BLOCKS ---\n")
for (i in which(df$kind == "crossed")) {
  cat(sprintf("%-5s %-12s | %s\n", df$id[i], df$torch_layers[i], df$sp_info[i]))
}
cat("\n=== SUMMARY TABLE (NESTED) ===\n")
print(df[df$kind == "nested", c("id", "module", "ok", "torch_layers", "sr_mode", "sr_vars", "rnd_vars", "H_nrow", "n_comp", "max_comp", "max_comp_dens")], row.names = FALSE)
cat("\n--- NESTED BLOCKS ---\n")
for (i in which(df$kind == "nested")) {
  cat(sprintf("%-5s %-6s %-12s | %s\n", df$id[i], df$module[i], df$torch_layers[i], df$sp_info[i]))
}
