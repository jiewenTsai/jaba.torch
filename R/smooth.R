# 平滑曲線：基底與畫圖在 jaba.ir，這裡只把 jaba_fit() 的估計值與共變異數交過去

#' Smooth curves in jaba.torch
#'
#' [smooth_basis()] and [smooth_curve()] come from jaba.ir, where the help page
#' shows how to write a smooth curve (a P-spline) in the model. Mark the
#' weights with `|> laplace()` and fit with [jaba_fit()]. The curve then has a
#' band that contains the uncertainty of the weights, of the slope and of the
#' SD of the curve.
#'
#' @param fit A fit from [jaba_fit()] with standard errors (`se = TRUE`).
#' @param basis Output of [smooth_basis()].
#' @param slope,w Names of the slope and of the weights in the model.
#' @param at Values of the covariate. By default 101 values over the range.
#' @param level Level of the band.
#' @param ... Not used.
#' @return A data frame, see [jaba.ir::smooth_curve()].
#' @name smooth_curve_torch
#' @export
smooth_curve.lumos_fit <- function(fit, basis, slope = "slope", w = "w", at = NULL, level = 0.95, ...) {
  if (is.null(fit$vcov)) stop("smooth_curve: the fit has no standard errors. Fit again with se = TRUE", call. = FALSE)
  # fit$vcov 和報表的列同一個順序，但沒有名字
  r <- jaba_report(fit)
  smooth_curve(list(estimate = stats::setNames(r$estimate, r$par), vcov = unname(as.matrix(fit$vcov))), basis,
    slope = slope, w = w, at = at, level = level)
}

#' @importFrom jaba.ir smooth_basis
#' @export
jaba.ir::smooth_basis

#' @importFrom jaba.ir smooth_curve
#' @export
jaba.ir::smooth_curve
