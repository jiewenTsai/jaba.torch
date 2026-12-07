# 工程組 C1（題組 Rasch，N 200）的 TMB 與稠密 torch：nll 與參數差（只讀複製的 rds）
a <- readRDS("c1_tmb_n200.rds")
b <- readRDS("c1_torch_n200.rds")
str(a[setdiff(names(a), c("par"))], max.level = 1)
str(b[setdiff(names(b), c("par"))], max.level = 1)
cat(sprintf("dnll %.4e  max dpar %.3e\n", b$nll - a$nll, max(abs(b$par - a$par))))
print(rbind(tmb = a$par, torch = b$par))
