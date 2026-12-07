# 審查 F 題 4：同一實體核的兩個超執行緒同時跑，單一行程慢多少（R 稠密矩陣 + R 層迴圈各半）
set.seed(1)
a <- crossprod(matrix(rnorm(600 * 400), 600, 400))
t0 <- proc.time()[["elapsed"]]
for (i in 1:900) r <- chol(a + diag(i, 400))
t1 <- proc.time()[["elapsed"]]
s <- 0
for (i in 1:3e8) s <- s + sqrt(i)
t2 <- proc.time()[["elapsed"]]
v <- numeric(0)
for (i in 1:450) v <- c(v, sum(sort(runif(2e5))))
t3 <- proc.time()[["elapsed"]]
cat(sprintf("%s chol %.2f loop %.2f mem %.2f total %.2f\n", commandArgs(TRUE)[1], t1 - t0, t2 - t1, t3 - t2, t3 - t0))
