`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a
src <- readLines("z5_rep.R")
eval(parse(text = src[1:grep("^rep_grad", src) - 1]))
P <- torch_tensor(matrix(phi0, 1, k), dtype = dt)
for (h in c(0, 1e-5, -1e-5)) { pp <- phi0; pp[1] <- pp[1] + h; cat(h, as.numeric(ll_lap(torch_tensor(matrix(pp, 1, k), dtype = dt), Yt[1, , drop = FALSE])), "\n") }
cat("Y row dims", Yt[1, , drop = FALSE]$shape, " P[,1:J] dims", P[, 1:J]$shape, "\n")
Pr <- torch_tensor(matrix(phi0, U, k, byrow = TRUE), dtype = dt)
v_rep <- as.numeric(ll_lap(Pr, Yt))
v_loop <- sapply(1:5, function(i) as.numeric(ll_lap(Pr[i:i, ], Yt[i:i, ])))
print(rbind(v_rep[1:5], v_loop))
v_gh <- as.numeric(ll_gh(Pr, Yt)); print(v_gh[1:5])
U <- 5L; Yt <- Yt[1:5, ]
Gr <- rep_grad <- NULL
src2 <- src[grep("^rep_grad", src):(grep("^for \\(nm", src) - 1)]
eval(parse(text = src2))
Gr <- rep_grad(ll_lap); Gl <- loop_grad(ll_lap); Gf <- fd_grad(ll_lap, 1:2)
print(round(rbind(rep = Gr[1, 1:6], loop = Gl[1, 1:6], fd = Gf[1, 1:6]), 5))
