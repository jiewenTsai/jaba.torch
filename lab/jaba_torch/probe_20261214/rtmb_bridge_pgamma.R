suppressMessages({library(RTMB); library(torch)})
# 1) RTMB tape: pgamma / pbeta derivative wrt shape
n <- 10000; nd <- 200; x <- rgamma(n, 2); a0 <- runif(n, .5, 5)
f <- function(a) log(pgamma(x[1:nd], shape = a))
tp <- MakeTape(f, a0[1:nd])
t0 <- Sys.time(); J <- tp$jacobian(a0[1:nd]); t1 <- Sys.time()
num <- (log(pgamma(x[1:5], a0[1:5]+1e-6)) - log(pgamma(x[1:5], a0[1:5]-1e-6)))/2e-6
cat("pgamma d/dshape  RTMB:", signif(diag(J)[1:5],8), "\n  numeric:", signif(num,8), "\n jacobian time", format(t1-t0), "(dense n x n; diag only needed)\n")
# cheaper: reverse sweep with weight vector (VJP) = what torch backward needs
g <- function(a) sum(log(pgamma(x, shape = a)))
tg <- MakeTape(g, a0); t0 <- Sys.time(); for(i in 1:20) gr <- tg$jacobian(a0); cat("VJP n=1e4 x20:", format(Sys.time()-t0), " maxdiff vs diag:", max(abs(gr[1:nd] - diag(J))), "\n")
# pbeta wrt a,b
y <- rbeta(5, 2, 3)
hb <- MakeTape(function(p) sum(pbeta(y, p[1], p[2])), c(2,3))
gb <- hb$jacobian(c(2,3)); nb <- sapply(1:2, function(k){e<-c(0,0);e[k]<-1e-6; (sum(pbeta(y,2+e[1],3+e[2]))-sum(pbeta(y,2-e[1],3-e[2])))/2e-6})
cat("pbeta grad RTMB", gb, " numeric", nb, "\n")
# 2nd order through tape
H <- MakeTape(function(p) sum(pbeta(y, p[1], p[2])), c(2,3))$jacfun()$jacobian(c(2,3)); cat("pbeta Hessian ok:", all(is.finite(H)), "\n")

# 2) torch autograd_function bridging RTMB VJP
pg_log <- autograd_function(
  forward = function(ctx, a) { av <- as_array(a); ctx$save_for_backward(av = av)
    torch_tensor(log(pgamma(x, av)), dtype = torch_float64()) },
  backward = function(ctx, go) { av <- ctx$saved_variables$av; w <- as_array(go)
    vt <- MakeTape(function(a) sum(w * log(pgamma(x, a))), av)
    list(a = torch_tensor(vt$jacobian(av), dtype = torch_float64())) })
a <- torch_tensor(a0, dtype = torch_float64(), requires_grad = TRUE)
t0 <- Sys.time(); l <- pg_log(a)$sum(); l$backward(); cat("torch<-RTMB bridge backward n=1e4:", format(Sys.time()-t0), " maxdiff:", max(abs(as_array(a$grad)[1:nd] - diag(J))), "\n")
