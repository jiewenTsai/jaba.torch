# Reference values for r03b again, on finite ranges with a fine trapezoid grid (integrate() over an infinite range can miss a narrow peak)
g <- seq(-12, 22, by = 1e-4)
for (yv in c(2, 3, 4, 5, 6, 8, 10)) {
  l <- -30 * log1p((yv - g)^2) - 0.5 * g^2 - 0.5 * log(2 * pi)
  cat(sprintf("[D y = %4.1f] truth (grid) %.6f\n", yv, -2 * (max(l) + log(sum(exp(l - max(l))) * 1e-4))))
}
tr <- function(s) -sum(vapply(c(3, 4, 5, 6), \(y) { l <- -2 * (y - g^2 - s * g)^2 - 0.5 * g^2 - log(2 * pi) - log(0.5); max(l) + log(sum(exp(l - max(l))) * 1e-4) }, 0))
one <- function(s, side) -sum(vapply(c(3, 4, 5, 6), \(y) { gg <- g[if (side > 0) g > 0 else g < 0]; l <- -2 * (y - gg^2 - s * gg)^2 - 0.5 * gg^2 - log(2 * pi) - log(0.5); max(l) + log(sum(exp(l - max(l))) * 1e-4) }, 0))
cat(sprintf("[E] truth (grid) at s = 0.3: %.6f | mass on u > 0 only: %.6f | mass on u < 0 only: %.6f\n", tr(0.3), one(0.3, 1), one(0.3, -1)))
