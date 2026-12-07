# TD-R：D1 受影響的 golden 案例分類（讀 d1_scan.csv、registry、ml_ref/full），寫 d1_cases.csv
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
x <- utils::read.csv(file.path(root, "lab/jaba_torch/d1_scan.csv"), stringsAsFactors = FALSE)
r <- utils::read.csv(file.path(root, "checks/golden/registry.csv"), stringsAsFactors = FALSE)
s <- utils::read.csv(file.path(root, "checks/golden/ml_ref/full/summary.csv"), stringsAsFactors = FALSE)
`%||%` <- function(a, b) if (length(a) == 0 || is.null(a)) b else a
reason_row <- function(z) {
  if (startsWith(z$readable, "build")) return("建模失敗（掃描）")
  if (grepl("transform: pd", z$readable)) return("潛在變數的 pd 變換（T3a）")
  if (grepl("transform: log", z$readable)) return("潛在變數的 log 變換（T3a）")
  if (z$readable != "ok") return(paste("逐單位函數有 torch 讀不了的敘述：", substr(sub("^statements: ", "", z$readable), 1, 30)))
  if (z$max_dim > 8) return(sprintf("單一單位 %d 維（稠密，D1 只做 ≤ 8 維的區塊）", z$max_dim))
  if (z$n_glob > 0) return("有跨單位的 Laplace 元素")
  "ok"
}
x$why <- vapply(seq_len(nrow(x)), \(i) reason_row(x[i, ]), character(1))
by_id <- split(x, x$id)
out <- do.call(rbind, lapply(names(by_id), \(id) {
  z <- by_id[[id]]
  rr <- r[r$id == id, ]
  ss <- s[s$id == id, ]
  why <- unique(z$why[z$why != "ok"])
  if (length(why) == 0 && rr$torch_scan != "ok") why <- paste("分配：", rr$torch_scan)
  scope <- if (length(why) == 0) "D1" else "out"
  data.frame(id = id, scope = scope, why = if (length(why)) paste(why, collapse = "; ") else "",
    is_cut = rr$is_cut, method = rr$method, mplus = rr$mplus, k = max(z$k), n_unit = max(z$n_unit), max_dim = max(z$max_dim),
    tmb_ml_ok = isTRUE(ss$ok), tmb_conv = ss$convergence %||% NA, tmb_sec_fit = ss$sec_fit %||% NA,
    tmb_peak_gb = ss$peak_gb %||% NA, test = substr(rr$test, 1, 80))
}))

# 任務 Y（TD35、研究組 audit_X §2.3）：範圍改由實際求值決定（d1_inventory.R → d1_inventory.csv：ML 重播的模式在 φ₀
# 建 torch 物件、求 fn 與 gr、和 TMB 比；weights、cut 的 sandwich／md 列為範圍外）。上面依名字的分類只留作對照（why_scan）
inv <- utils::read.csv(file.path(root, "lab/jaba_torch/d1_inventory.csv"), stringsAsFactors = FALSE)
out$why_scan <- out$why
k <- match(out$id, inv$id)
out$scope <- inv$scope[k]
out$why <- ifelse(is.na(inv$why[k]), "", inv$why[k])
utils::write.csv(out, file.path(root, "lab/jaba_torch/d1_cases.csv"), row.names = FALSE)
cat("pure-Laplace golden cases:", nrow(out), "\n")
print(table(out$scope))
print(table(out$why[out$scope == "out"]))
d1 <- out[out$scope == "D1", ]
cat("D1 cases with TMB ML ok:", sum(d1$tmb_ml_ok), " conv 0:", sum(d1$tmb_conv == 0, na.rm = TRUE), "\n")
print(table(d1$max_dim))
print(table(d1$mplus))
cat("cut:", paste(d1$id[d1$is_cut], collapse = ","), "\n")
cat("TMB ML >= 1 s:", paste(sprintf("%s(%.1f s)", d1$id[d1$tmb_sec_fit >= 1], d1$tmb_sec_fit[d1$tmb_sec_fit >= 1]), collapse = ", "), "\n")
cat("D1 ids:", paste(d1$id, collapse = ","), "\n")
cat("out ids:", paste(sprintf("%s", out$id[out$scope == "out"]), collapse = ","), "\n")
