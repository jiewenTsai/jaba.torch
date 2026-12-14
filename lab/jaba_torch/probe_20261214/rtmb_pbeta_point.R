suppressMessages(library(RTMB))
for (y in c(0.2, 0.5, 0.8)) {
 tp <- MakeTape(function(p) pbeta(y, p[1], p[2]), c(2,3))
 g <- tp$jacobian(c(2,3))
 nd <- sapply(1:2, function(k){h<-1e-5;e<-c(0,0);e[k]<-h;(pbeta(y,2+e[1],3+e[2])-pbeta(y,2-e[1],3-e[2]))/(2*h)})
 cat("y", y, " RTMB", signif(g,7), " num", signif(nd,7), " value", tp(c(2,3)), pbeta(y,2,3), "\n")
}
y <- c(.2,.5,.8); tp <- MakeTape(function(p) sum(pbeta(y, p[1], p[2])), c(2,3)); cat("vector sum RTMB", tp$jacobian(c(2,3)), "\n")
tp2 <- MakeTape(function(p) { s <- 0; for (yy in y) s <- s + pbeta(yy, p[1], p[2]); s }, c(2,3)); cat("loop sum  RTMB", tp2$jacobian(c(2,3)), "\n")
cat(as.character(packageVersion("RTMB")), "\n")
