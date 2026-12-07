# 原型用到 jaba 的哪些東西：codetools 找每個函數的全域名稱，對到 jaba 命名空間（匯出或內部）；
# 再列出原型讀的模式欄位（model$...）。結果寫到 jt_needs.txt
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
ns <- asNamespace("jaba")
exports <- getNamespaceExports("jaba")
fns <- Filter(is.function, mget(ls(jt), envir = jt))
glob <- sort(unique(unlist(lapply(fns, codetools::findGlobals, merge = TRUE))))
in_jaba <- glob[vapply(glob, exists, logical(1), envir = ns, inherits = FALSE)]
src <- c(readLines("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_core.R"),
  readLines("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_louis.R"),
  readLines("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R"))
fields <- sort(unique(unlist(regmatches(src, gregexpr("model\\$[A-Za-z_.]+(\\$[A-Za-z_.]+)*", src)))))
lap_fields <- sort(unique(unlist(regmatches(src, gregexpr("\\b(lap|o|obj)\\$[A-Za-z_.]+", src)))))
sink("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_needs.txt")
cat("jaba 命名空間裡被原型用到的名稱（exported = 已匯出）：\n")
for (nm in in_jaba) cat(sprintf("  %-22s %s\n", nm, if (nm %in% exports) "exported" else "internal"))
cat("\n原型讀的模式欄位：\n")
cat(paste0("  ", fields), sep = "\n")
cat("\n原型讀的 RTMB 物件欄位：\n")
cat(paste0("  ", lap_fields), sep = "\n")
sink()
cat(readLines("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_needs.txt"), sep = "\n")
