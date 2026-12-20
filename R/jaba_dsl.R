#' Write a jaba model
#'
#' `jaba({ ... })` writes a model in the jaba language and returns it unestimated, the same as [jaba_model()].
#' Estimate it with [jaba_fit()] or `fit()`:
#'
#' ```r
#' m <- jaba({
#'   b ~ normal(0, 3, dim = J)
#'   theta ~ normal(0, 1, dim = N) |> quadrature()
#'   y ~ bernoulli(logit = theta[person] - b[item])
#' })
#' f <- m |> fit(dat, method = "mml")
#' ```
#'
#' jaba.torch estimates models with its torch engine only. The RTMB engine (`jaba()` with data, `jaba_ml()`,
#' `jaba_elgm()`, `jaba_mcmc()`) is in the jaba package, and BUGS code (JAGS, WinBUGS, nimble) goes through the
#' jabaBugs package: <https://github.com/jiewenTsai/jabaBugs>.
#'
#' @param code A model block `{ ... }`.
#' @param data,... Not used here; giving them is an error that points to [jaba_fit()].
#' @return An object of class `jaba_dsl`.
#' @export
jaba <- function(code, data = list(), ...) {
  expr_sub <- substitute(code)
  is_block <- is.call(expr_sub) && identical(expr_sub[[1L]], as.name("{"))
  if (is_block && missing(data) && ...length() == 0L) {
    return(structure(list(expr = expr_sub, env = parent.frame()), class = "jaba_dsl"))
  }
  if (is_block || inherits(tryCatch(code, error = function(e) NULL), c("jaba_dsl", "jaba_model"))) {
    stop("jaba: jaba.torch does not build models from data any more; estimate with jaba_fit(model, data) ",
      "or model |> fit(data). The RTMB engine (jaba(model, data), jaba_ml(), jaba_elgm(), jaba_mcmc()) is in ",
      "the jaba package", call. = FALSE)
  }
  stop("jaba: write the model as a block, jaba({ ... }) or jaba_model({ ... }); BUGS code goes through the ",
    "jabaBugs package (https://github.com/jiewenTsai/jabaBugs)", call. = FALSE)
}
