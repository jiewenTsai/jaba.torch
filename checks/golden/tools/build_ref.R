# golden 參考值的新版本（TD26）：以 registry（a5f2cd6）為底，只把受某個 jaba commit 影響的案例換成重新凍結的值。
# 受影響 = freeze_<tag>.csv（有這一步）與 freeze_<tag>_nopolish.csv（拿掉這一步）的相對差 > 1e-10。
# 其餘案例保留 a5f2cd6 的值（包括原本就和 a5f2cd6 快照差 1e-10 的 7 案，見 lab/jaba_torch/eng_D1.md §4）。
# 眾數閘門（使用者 TD22）：conv = 0 而且每次 newton_polish 之後的 decrement ≤ 1e-5。沒過的照樣凍結（golden 是回歸檢核，
# 不是引擎比較的參考值），gate 欄寫 fail，引擎比較時不用。
# 用法：Rscript build_ref.R <tag>   輸出 checks/golden/golden_<tag>.csv
tag <- commandArgs(trailingOnly = TRUE)[1]
g <- file.path(Sys.getenv("JT_ROOT", "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"), "checks/golden")
reg <- utils::read.csv(file.path(g, "registry.csv"), stringsAsFactors = FALSE)
fp <- utils::read.csv(file.path(g, sprintf("freeze_%s.csv", tag)), stringsAsFactors = FALSE)
fn <- utils::read.csv(file.path(g, sprintf("freeze_%s_nopolish.csv", tag)), stringsAsFactors = FALSE)
rel <- function(a, b) ifelse(is.na(a) & is.na(b), 0, abs(a - b) / pmax(1, abs(a)))
out <- data.frame(id = reg$id, n_par = reg$n_par, fn_start = reg$fn_start, fn_moved = reg$fn_moved, source = "a5f2cd6",
  conv = NA_integer_, n_polish = 0L, nu_before = NA_real_, nu_after = NA_real_, gate = NA_character_)
i <- match(out$id, fp$id)
j <- match(out$id, fn$id)
d <- pmax(rel(fn$fn_start[j], fp$fn_start[i]), rel(fn$fn_moved[j], fp$fn_moved[i]))
hit <- which(!is.na(j) & !is.na(d) & d > 1e-10)
out$conv <- fp$conv[i]
out$n_polish <- fp$n_polish[i]
out$nu_before <- fp$nu_before[i]
out$nu_after <- fp$nu_after[i]
out$gate <- ifelse(out$n_polish > 0, ifelse(out$conv %in% 0 & out$nu_after <= 1e-5, "pass",
  ifelse(is.na(out$conv) & out$nu_after <= 1e-5, "pass_no_conv", "fail")), NA_character_)
out[hit, c("n_par", "fn_start", "fn_moved")] <- fp[i[hit], c("n_par", "fn_start", "fn_moved")]
out$source[hit] <- tag
utils::write.csv(out, file.path(g, sprintf("golden_%s.csv", tag)), row.names = FALSE)
cat("re-frozen from", tag, ":", paste(out$id[hit], collapse = ", "), "\n")
print(out[hit, ], digits = 13)
