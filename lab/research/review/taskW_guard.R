# 任務 W 第 3 點：guard_jaba_ns.R 是否把分叉版的 S3 方法全部登記回去（不只 vcov）
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
suppressMessages(pkgload::load_all(root, quiet = TRUE))
ns <- asNamespace("jaba.torch")
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
m <- getNamespaceInfo(ns, "S3methods")
m <- matrix(as.character(unlist(m[, 1:3])), ncol = 3)
# 看 S3 登記表本身（R ≥ 3.6 在 globalenv 呼叫時不找搜尋路徑上的方法，直接查登記表；getS3method() 會找到
# load_all 附加在搜尋路徑上的版本，看不出登記表被蓋掉）
who <- function() {
  vapply(seq_len(nrow(m)), \(i) {
    gen <- get(m[i, 1], envir = globalenv())
    def <- topenv(environment(gen))
    if (is.null(def) || identical(def, globalenv())) def <- baseenv()
    tb <- get(".__S3MethodsTable__.", envir = def)
    f <- tb[[paste(m[i, 1], m[i, 2], sep = ".")]]
    if (is.null(f)) "missing" else environmentName(topenv(environment(f)))
  }, character(1))
}
dispatch_env <- function() {
  x <- structure(list(), class = "jaba_fit")
  vcov_body <- tryCatch(environmentName(topenv(environment(utils::getS3method("vcov", "jaba_fit", envir = baseenv())))),
    error = function(e) conditionMessage(e))
  vcov_body
}
cat("fork S3 methods:", nrow(m), "\n")
w0 <- who(); print(table(before = w0))
case <- readRDS(file.path(root, "checks/golden/cases/g010.rds"))
cat("installed jaba loaded:", "jaba" %in% loadedNamespaces(), "\n")
w1 <- who(); print(table(after_readRDS = w1))
cat("overridden:", paste(paste(m[w1 != w0, 1], m[w1 != w0, 2], sep = "."), collapse = " "), "\n")
reregister_fork_s3(ns)
w2 <- who(); print(table(after_guard = w2))
cat("still not fork:", paste(paste(m[w2 != "jaba.torch", 1], m[w2 != "jaba.torch", 2], sep = "."), collapse = " "), "\n")
ij <- getNamespaceInfo(asNamespace("jaba"), "S3methods")
ij <- paste(ij[, 1], ij[, 2], sep = ".")
extra <- setdiff(ij, paste(m[, 1], m[, 2], sep = "."))
cat("methods only in installed jaba (stay registered):", length(extra), paste(head(extra, 20), collapse = " "), "\n")
