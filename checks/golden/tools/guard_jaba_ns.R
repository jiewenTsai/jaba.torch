# 已安裝的 jaba 被載入時的防護（2026-12-07 查核，lab/jaba_torch/v3_jaba_ns_audit.R）。
# 29 個 golden 案例的 jaba_dsl env 裡留著測試的 fit 等物件，裡面的 closure 指向已安裝的 jaba 命名空間；
# readRDS() 反序列化時 R 會載入已安裝的 jaba，它的 S3 方法（print/coef/vcov/summary/logLik.jaba_fit 等）
# 蓋掉分叉版登記的方法。同一個行程之後的案例，分叉版內部呼叫 vcov()、coef() 等就會派到已安裝的 jaba。
# read_case()：讀 rds 之後，若已安裝的 jaba 在這次被載入（或已經載入），把分叉版的 S3 方法重新登記回去，
# 並記下這一案觸發了載入。
guard_state <- new.env()
guard_state$loaded_by <- character()
reregister_fork_s3 <- function(ns) {
  # 分叉版的方法表只取一次（registerS3method(envir = 命名空間) 會改動它，所以登記時用 globalenv 找 generic）
  if (is.null(guard_state$m)) {
    m <- getNamespaceInfo(ns, "S3methods")
    guard_state$m <- matrix(as.character(unlist(m[, 1:3])), ncol = 3)
  }
  m <- guard_state$m
  for (i in seq_len(nrow(m))) {
    if (!is.na(m[i, 3]) && exists(m[i, 3], envir = ns, inherits = FALSE)) {
      registerS3method(m[i, 1], m[i, 2], get(m[i, 3], envir = ns, inherits = FALSE), envir = globalenv())
    }
  }
  invisible(nrow(m))
}
read_case <- function(path, id, ns) {
  before <- "jaba" %in% loadedNamespaces()
  case <- suppressMessages(readRDS(path))
  if (!before && "jaba" %in% loadedNamespaces()) guard_state$loaded_by <- c(guard_state$loaded_by, id)
  if ("jaba" %in% loadedNamespaces()) reregister_fork_s3(ns)
  case
}
# 檢查：分叉版的方法是否仍在作用（例如 vcov.jaba_fit 的環境是分叉版命名空間）
fork_s3_intact <- function(ns) {
  f <- utils::getS3method("vcov", "jaba_fit", optional = TRUE)
  !is.null(f) && identical(environment(f), ns)
}
