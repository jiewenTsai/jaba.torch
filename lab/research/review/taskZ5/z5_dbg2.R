`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a
src <- readLines("z5_rep.R")
eval(parse(text = src[1:(grep("^for \\(nm", src) - 1)]))
Gr <- rep_grad(ll_lap); Gl <- loop_grad(ll_lap)
d <- apply(abs(Gr - Gl), 1, max); w <- which(d > 1e-8)
cat("rows differing:", length(w), " first:", head(w), "\n")
i <- w[1]; cat("Y row", Y[i, ], " theta", th[i], "\n")
print(round(rbind(rep = Gr[i, 1:6], loop = Gl[i, 1:6], fd = fd_grad(ll_lap, i)[1, 1:6]), 4))
