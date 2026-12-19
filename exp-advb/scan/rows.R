# golden 各案例每個單位的觀測列數：補齊成「單位 × 最多列數」會浪費多少
# 用法：LIB=lib37 Rscript rows.R <k> <5 個工作中的第幾個> <輸出 csv>
source("common.R")
jaba::jaba_register(fun = list(sq_plus = function(x, c) x^2 + c))
sq_plus <- function(x, c) x^2 + c
a <- commandArgs(TRUE)
k <- as.integer(a[1])
ids <- reg$id[(seq_len(nrow(reg)) - 1L) %% 5L == k]
one <- function(id) {
  b <- build_prog(id)
  lay <- b$prog$meta$ir$layer$vars
  kind <- paste(c("quad", "laplace", "enum")[c(length(lay$sr), length(lay$random), length(lay$marginalize)) > 0], collapse = "+")
  o <- jaba.torch:::objective_from_prog(b$prog)
  r <- o$env$unit_n_obs
  if (is.null(r)) return(data.frame(id = id, kind = if (nzchar(kind)) kind else "outer", n_unit = NA, r_min = NA, r_mean = NA, r_max = NA, pad_all = NA, pad_bucket = NA, d_u = NA, err = ""))
  r <- r[r > 0]
  s <- sort(r)
  g <- (seq_along(s) - 1L) %/% max(1L, ceiling(length(s) / 8L))
  data.frame(id = id, kind = kind, n_unit = length(r), r_min = min(r), r_mean = mean(r), r_max = max(r), pad_all = max(r) * length(r) / sum(r),
    pad_bucket = sum(tapply(s, g, \(x) max(x) * length(x))) / sum(r), d_u = o$env$quad_info$d_u %||% NA, err = "")
}
res <- do.call(rbind, lapply(ids, \(id) tryCatch(suppressWarnings(suppressMessages(one(id))), error = \(e) data.frame(id = id, kind = "ERR", n_unit = NA, r_min = NA, r_mean = NA,
  r_max = NA, pad_all = NA, pad_bucket = NA, d_u = NA, err = substr(gsub("[\n,\"]", " ", conditionMessage(e)), 1, 100)))))
write.csv(res, a[2], row.names = FALSE)
