# 把 capture.R 的輸出整理成 registry.csv 與 cases/gNNN.rds。
# 參考值一律取自 golden.csv（jaba a5f2cd6，git show a5f2cd6:bench/golden/golden.csv），不取 capture 當場算的值；
# capture 的值只用來核對「抽出來的案例在 a5f2cd6 上重現 golden」。
# 標籤：
#   torch_*：lab/research/s2/scan_golden.csv（E50，快照比 a5f2cd6 舊，用 file/test/call 對）
#   lap_class：lab/research/audit/audit.csv 的 class_final（E51，快照 02d8fbf），psych 同表
#   mplus：依測試名稱、密度、層自動判斷（research_T1.md §4 的 M1–M19），要人工複查
#   methods：適用的估計法（自動判斷，見 methods_of()）
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
golden <- utils::read.csv(file.path(gdir, "golden_a5f2cd6.csv"), stringsAsFactors = FALSE)
cap <- do.call(rbind, lapply(list.files(file.path(gdir, "capture"), "^capture_p[0-9]+[.]csv$", full.names = TRUE),
  utils::read.csv, stringsAsFactors = FALSE))
scan <- utils::read.csv(file.path(root, "lab/research/s2/scan_golden.csv"), stringsAsFactors = FALSE)
aud <- utils::read.csv(file.path(root, "lab/research/audit/audit.csv"), stringsAsFactors = FALSE)
aud <- aud[aud$source == "tests", ]

key <- function(d) paste(d$file, d$test, d$call, sep = " | ")
golden$id <- sprintf("g%03d", seq_len(nrow(golden)))
m <- merge(golden, cap, by = c("file", "test", "call"), all.x = TRUE, suffixes = c("", "_cap"))
m <- m[order(m$id), ]
m$ref_source <- "golden.csv a5f2cd6"
# capture 裡有、golden.csv 沒有的呼叫（golden.csv 錄製之後才加的測試，例如 test-l3-louis.R）：另編 xNNN，
# 參考值暫用 capture 在 a5f2cd6 上當場算的值，ref_source 標明，不算正式 golden
extra <- cap[!key(cap) %in% key(golden), ]
if (nrow(extra) > 0) {
  extra <- extra[order(extra$file, extra$test, extra$call), ]
  ex <- data.frame(file = extra$file, test = extra$test, call = extra$call, n_par = extra$n_par,
    fn_start = extra$fn_start, fn_moved = extra$fn_moved, id = sprintf("x%03d", seq_len(nrow(extra))))
  ex <- cbind(ex, extra[setdiff(names(extra), c(names(ex), "n_par", "fn_start", "fn_moved"))])
  ex$n_par_cap <- extra$n_par
  ex$fn_start_cap <- extra$fn_start
  ex$fn_moved_cap <- extra$fn_moved
  ex$ref_source <- "capture a5f2cd6 (not in golden.csv)"
  m <- rbind(m, ex[names(m)])
}
rel <- function(a, b) ifelse(is.na(a) & is.na(b), 0, abs(a - b) / pmax(1, abs(a)))
m$cap_rel_start <- rel(m$fn_start, m$fn_start_cap)
m$cap_rel_moved <- rel(m$fn_moved, m$fn_moved_cap)
m$cap_n_par_ok <- (is.na(m$n_par) & is.na(m$n_par_cap)) | (!is.na(m$n_par_cap) & m$n_par == m$n_par_cap)

# 案例檔：raw 搬成 cases/gNNN.rds（加上參考值與來源）
dir.create(file.path(gdir, "cases"), showWarnings = FALSE)
m$path <- NA_character_
for (i in seq_len(nrow(m))) {
  if (is.na(m$raw[i]) || !isTRUE(m$saved[i])) next
  case <- readRDS(file.path(gdir, "capture", "raw", m$raw[i]))
  case$id <- m$id[i]
  case$reference <- list(n_par = m$n_par[i], fn_start = m$fn_start[i], fn_moved = m$fn_moved[i],
    source = m$ref_source[i])
  rel_path <- file.path("cases", paste0(m$id[i], ".rds"))
  saveRDS(case, file.path(gdir, rel_path))
  m$path[i] <- rel_path
}
# 有 method 的呼叫照原樣整個重跑：ML 會改 model$obj（例如自動加密格點），golden 記的是配適後的 model$obj
m$replay <- ifelse(m$is_cut %in% TRUE | !is.na(m$method), "fit", "build")

# torch 掃描的狀態
scan$key <- key(scan)
sc <- scan[match(key(m), scan$key), ]
m$torch_scan <- ifelse(is.na(sc$file), "not_scanned",
  ifelse(sc$row_loop, "row_loop",
    ifelse(sc$marginalize, "marginalize",
      ifelse(sc$cdf, "cdf",
        ifelse(sc$mvn, "mvn",
          ifelse(sc$level_rec, "level_recursion", ifelse(sc$scatter, "scatter_ok", "ok")))))))
m$torch_dens <- sc$dens
m$torch_layers <- sc$layers

# Laplace 結構
au <- aud[match(key(m), key(aud)), ]
m$lap_class <- ifelse(is.na(au$file), "not_audited", au$class_final)
m$psych <- au$psych

# Mplus 類別（自動，要人工複查）
has <- function(pat, x) grepl(pat, x, ignore.case = TRUE)
# 縮寫（SAM、LTA、LCA、EFA、DIF ...）區分大小寫並要求字界，避免 same、delta 之類誤中
has_cs <- function(pat, x) grepl(pat, x, perl = TRUE)
mplus_of <- function(r) {
  t <- r$test
  f <- r$file
  d <- paste(r$torch_dens, "")
  if (isTRUE(r$is_cut) || f == "test-l4-cut.R" || has("cut\\(\\)|modular|two-step", t) || has_cs("\\bSAM\\b", t)) return("MOD（cut/SAM）")
  if (has("hidden markov|latent transition", t) || has_cs("\\b(LTA|HMM)\\b", t)) return("M11")
  if (has("growth", t) || has_cs("\\b(LGM|GMM|LCGA)\\b", t)) return(if (nzchar(r$marginalize %||% "")) "M13" else "M12")
  if (has("cox|surviv|weibull|hazard|censor", t) || has("cox|censor", f)) return("M16")
  if (nzchar(r$marginalize %||% "") || has("latent class|mixture|enumerate", t) || has_cs("\\bLCA\\b", t)) {
    return(if (nzchar(r$sr %||% "")) "M10" else if (has("dnorm", d)) "M9" else "M8")
  }
  if (has("rotat", t) || has_cs("\\b(EFA|ESEM)\\b", t) || f == "test-l4-efa.R") return("M7")
  if (has("bifactor|two-dimensional|multidimensional", t) || has_cs("\\b(MIRT|2D)\\b", t)) return("M4")
  if (has("multilevel|three-level|two-level|school|cluster|nested", t)) return("M14")
  if (has("crossed|cross-classified", t) || has_cs("\\bCCREM\\b", t)) return("M15")
  if (has("invariance|multiple group|multi-group|multigroup", t) || has_cs("\\b(DIF|MNLFA)\\b", t) || f == "test-l4-mnlfa.R") return("M5")
  if (has("time series|autoreg", t) || has_cs("\\b(ARMA|AR\\(1\\))", t)) return("M18")
  if (has("latent interaction", t) || has_cs("\\b(XWITH|LMS)\\b", t)) return("M17")
  if (has("guess", t) || has_cs("\\b(3PL|4PL)\\b", t)) return("M3")
  if (has("dtppcm|dpcm|dordlogit|dordprobit|dbern_logit|dcatlogit", d) && nzchar(r$sr %||% "")) return("M2")
  if (has("factor|lavaan|PoliticalDemocracy|HolzingerSwineford", t) || has_cs("\\b(CFA|SEM)\\b", t)) return("M1")
  if (has("dmnorm|dwish", d)) return("M1")
  "其他（非 Mplus 心理計量類）"
}
m$mplus <- vapply(seq_len(nrow(m)), \(i) mplus_of(m[i, ]), character(1))

# 適用的估計法：ML 都可以；ELGM 要外層維度小（jaba_aghq 的 k^d ≤ 1e5，k = 3 時 d ≤ 10）；
# cut 是有 cut() 的模式；SAM（global）= cut 的兩步 ML（cut.R:10-12），只給 SEM／CFA 類；SMI jaba 還沒有
methods_of <- function(r) {
  out <- "ML"
  if (!is.na(r$n_par) && r$n_par <= 10) out <- c(out, "ELGM")
  if (isTRUE(r$is_cut)) {
    out <- c(out, "cut")
    if (r$mplus %in% c("MOD（cut/SAM）") && has("SEM|factor|CFA|structural|measurement", r$test)) out <- c(out, "SAM")
    out <- c(out, "SMI(未實作)")
  }
  paste(out, collapse = " ")
}
m$methods <- vapply(seq_len(nrow(m)), \(i) methods_of(m[i, ]), character(1))
m$source_commit <- "a5f2cd6"

keep <- c("id", "file", "test", "call", "n_par", "fn_start", "fn_moved", "ref_source", "source_commit", "path", "replay", "method",
  "sec_call", "cap_rel_start", "cap_rel_moved", "cap_n_par_ok", "mplus", "lap_class", "psych", "torch_scan",
  "torch_dens", "torch_layers", "sr", "random", "marginalize", "bayes", "is_cut", "methods")
utils::write.csv(m[keep], file.path(gdir, "registry.csv"), row.names = FALSE)
cat(sprintf("registry: %d cases, %d with a case file, capture reproduces golden: %d at 1e-10, %d at 1e-8\n", nrow(m),
  sum(!is.na(m$path)), sum(m$cap_rel_start <= 1e-10 & m$cap_rel_moved <= 1e-10 & m$cap_n_par_ok, na.rm = TRUE),
  sum(m$cap_rel_start <= 1e-8 & m$cap_rel_moved <= 1e-8 & m$cap_n_par_ok, na.rm = TRUE)))
print(table(m$mplus))
print(table(m$lap_class, useNA = "ifany"))
print(table(m$torch_scan, useNA = "ifany"))
