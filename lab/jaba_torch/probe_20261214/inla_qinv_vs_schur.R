suppressMessages({library(INLA); library(Matrix)})
set.seed(2); P <- 3000; I <- 400; nobs <- 60000
p <- sample(P, nobs, TRUE); i <- sample(I, nobs, TRUE)
w <- runif(nobs, .1, .25)                       # Bernoulli-logit weights at mode
Z <- sparseMatrix(rep(1:nobs, 2), c(p, P+i), x = 1, dims = c(nobs, P+I))
Q <- crossprod(Z, Diagonal(x = w) %*% Z) + Diagonal(P+I, c(rep(1/0.8, P), rep(1/0.5, I)))
Q <- as(forceSymmetric(Q), "CsparseMatrix")
t0 <- Sys.time(); Qi <- inla.qinv(Q); t1 <- Sys.time()
cat("inla.qinv (selected inverse) dim", P+I, "time", format(t1-t0), "\n")
# reference: Schur elimination (the jaba.torch Z8 route), dense in I
Dp <- diag(Q)[1:P]; B <- Q[1:P, P+1:I]; Di <- as.matrix(Q[P+1:I, P+1:I])
t0 <- Sys.time(); S <- Di - as.matrix(crossprod(B, Diagonal(x = 1/Dp) %*% B)); Si <- solve(S)
ld <- sum(log(Dp)) + as.numeric(determinant(S)$modulus); t1 <- Sys.time()
cat("Schur  time", format(t1-t0), "\n")
cat("item-block var max abs diff:", max(abs(diag(Qi)[P+1:I] - diag(Si))), "\n")
# person var: 1/Dp + (Dp^-1 B) S^-1 (..)^T diag
DB <- as.matrix(Diagonal(x=1/Dp) %*% B); vp <- 1/Dp + rowSums((DB %*% Si) * DB)
cat("person var max abs diff:", max(abs(diag(Qi)[1:P] - vp)), "\n")
cat("logdet Cholesky vs Schur:", as.numeric(determinant(Q)$modulus) - ld, "\n")
