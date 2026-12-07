# T2a-1 的比較（E1、E2、E4）：t2a1_<a>.rds 對 t2a1_<b>.rds 或研究組 elgm_ref 的 tppcm400_louis.rds
# 用法：Rscript t2a1_cmp.R <a 的 rds> <b 的 rds>
args <- commandArgs(trailingOnly = TRUE)
a <- readRDS(args[1])
b <- readRDS(args[2])
cat("a:", args[1], "\nb:", args[2], "\n")
num <- c("mean", "sd", "q025", "q500", "q975")
d_sum <- sapply(num, \(k) max(abs(a$summary[[k]] - b$summary[[k]])))
cat(sprintf("log_ml a %.15f b %.15f |diff| %.3g\n", a$log_ml, b$log_ml, abs(a$log_ml - b$log_ml)))
cat("max |diff| of summary columns:\n")
print(signif(d_sum, 3))
cat(sprintf("mode max |diff| %.3g\n", max(abs(a$mode - b$mode))))
nf <- function(x) x$checks$n_nonfinite %||% NA
cat(sprintf("n_nonfinite a %s b %s; n_nodes a %s b %s\n", nf(a), nf(b), a$checks$n_nodes %||% NA, b$checks$n_nodes %||% NA))
cat(sprintf("identical: log_ml %s, summary %s, mode %s\n", identical(a$log_ml, b$log_ml), identical(a$summary, b$summary),
  identical(a$mode, b$mode)))
