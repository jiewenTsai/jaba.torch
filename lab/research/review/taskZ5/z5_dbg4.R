`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a
src <- readLines("z5_rep.R")
eval(parse(text = src[1:(grep("^for \\(nm", src) - 1)]))
Gl <- loop_grad(ll_lap); cat("loop only row6:", round(Gl[6, 1:6], 4), "\n")
Gl2 <- loop_grad(ll_lap); cat("again row6:", round(Gl2[6, 1:6], 4), " rows differing between two loops:", sum(apply(abs(Gl - Gl2), 1, max) > 1e-8), "\n")
