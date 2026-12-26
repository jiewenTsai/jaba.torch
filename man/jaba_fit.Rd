\name{jaba_fit}
\alias{jaba_fit}
\alias{jaba_check}
\alias{jaba_ranef}
\alias{jaba_weak}
\alias{jaba_profile}
\alias{fit.jaba_dsl}
\alias{fit.jaba_check_result}
\title{Check, fit, and inspect jaba_model() specifications}
\usage{
jaba_check(model, data, inits = list(), coords = NULL, bayes = FALSE)

jaba_fit(model, data = NULL,
  method = c("map", "mml", "ml", "laplace", "elbo", "iwvi", "mala", "chees_hmc"),
  inits = list(), coords = NULL, se = TRUE, units = FALSE,
  points = NULL, K = NULL, hessian = c("auto", "fixed", "exact"),
  fixed = NULL, threads = NULL, maxit = 500L, seed = 1L, checks = TRUE,
  jacobian = FALSE, boundary = TRUE, slope_prior = c("float", "model"),
  psi = c("auto", "laplace", "cvi"), ...)

jaba_ranef(fit)

jaba_weak(fit, k = 3L, top = 5L)

jaba_profile(fit, par, index = 1L, grid = NULL, n_points = 7L, span = NULL,
  level = 0.95, natural = TRUE, ...)

\method{fit}{jaba_dsl}(object, data = NULL, ...)

\method{fit}{jaba_check_result}(object, ...)
}
\arguments{
\item{model}{A model created with \code{jaba_model()}.}
\item{data}{Named list or data.frame of observed data and sizes.}
\item{inits}{Optional named list of starting values.}
\item{coords}{Optional named list of coordinate labels (DSL v2).}
\item{bayes}{Logical: include priors and Jacobians?}
\item{method}{Estimation method: \code{"map"} (default), \code{"mml"} (\code{"ml"} is the same), \code{"laplace"}, \code{"elbo"} or \code{"iwvi"}.
\code{"map"} is the posterior mode with the priors written in the model (empirical Bayes for the integrated latent
variables, Bayes modal for the outer parameters); \code{"mml"} ignores the priors of the outer parameters, as mirt
and TAM do by default. \code{"iwvi"} ends with up to 3 Newton steps towards the maximum of the marginal likelihood
(\code{"mml"}). It stops when the next step would move no parameter by more than 0.05 SE. When more than 0.1 SE is
left after the last step, the \code{"mml"} optimizer finishes the fit. The standard errors use the Hessian at the
estimates before the Newton steps. \code{fit$records$iwvi} has the steps and what was left. \code{"mala"} and \code{"chees_hmc"} are deprecated: they warn and call \code{\link[=jaba_draws]{jaba_draws()}}.}
\item{se}{Logical: compute standard errors (default \code{TRUE}).}
\item{units}{Logical: compute unit-level posterior summaries (default \code{FALSE}).}
\item{points}{Optional integer quadrature points per dimension. When neither this argument nor the model gives the number of
points, the fit starts with 10 (7 for three latent variables per unit). If the dense check (see \code{checks}) then finds
that the integral is wrong, a model with one or two latent variables per unit is refitted once with 61 or 21 points, with a
message, unless the data are very large. \code{fit$records$refit} says so.}
\item{K}{Optional integer node count (Halton for d >= 4 or IWVI).}
\item{hessian}{Outer Hessian algorithm: \code{"auto"} (default), \code{"fixed"}, or \code{"exact"}. For a bifactor model with folded
specific factors \code{"auto"} is \code{"exact"}: the row-by-row algorithm of \code{"fixed"} needs many GB there.}
\item{fixed}{Optional named list of outer parameter elements fixed on the natural scale (\code{NA} for free elements).}
\item{threads}{Number of C++ worker threads (\code{NULL} = automatic physical cores).}
\item{maxit}{Maximum outer optimizer iterations. With collapsed variational inference it caps the outer rounds: the smaller of \code{maxit} and the default 20 rounds is used, unless \code{cvi = list(max_rounds = )} is given.}
\item{psi}{How the shared latent layer is handled (latent variables that the units have in common, such as raters or random item effects, marked \code{|> laplace()} or \code{|> variational()}). \code{"auto"} (default) follows the model: \code{|> variational()} (or its short form \code{|> vi()}) on the shared variable together with \code{|> quadrature()} on the variable of each unit gives collapsed variational inference, otherwise Laplace. \code{"cvi"} asks for collapsed variational inference on a model written with \code{|> laplace()}; it needs a variable integrated by quadrature for each unit. \code{"laplace"} uses the Laplace approximation and warns when it overrides a \code{|> variational()} in the model.}
\item{seed}{Integer random seed.}

\item{checks}{Run the default checks (\code{TRUE}). With \code{method = "mml"} or \code{"map"}: the quadrature check
(\code{\link[lumos:lumos-fit]{lumos::lumos_callback_quad_check()}}, two more points, one more evaluation at the estimates; the specific
factors of a bifactor model, which are integrated at fixed points, get more than twice as many); it warns when
the estimates would move by more than 0.5 SE, or, without standard errors, when the objective changes by more
than 0.05 or the information matrix is not positive definite. The dense check computes the integral of each unit
again at the estimates. A small grid around the mode is enough for a unit whose posterior has one peak and whose
integral stays the same with half of the nodes. The other units, and all units when the log-likelihood on this grid
differs from that of the fit by more than 0.1, get a fine grid that finds its own range (one latent variable per
unit) or a wide grid around the mode (two or three). The check warns when the log-likelihood with your points is
wrong by more than 0.1 and
this matters for the estimates, and says how many units have a posterior with two peaks. With four or more latent
variables per unit it looks for a second peak. Large data are checked on a part of the units. With \code{"mml"},
\code{"map"} or \code{"laplace"}: the slope
check, which warns when a parameter multiplying a quadrature latent variable is above 5 latent SDs (the
integral then needs many points) or below 0.05 in absolute value; and the Laplace check, which warns when the
effects integrated by the Laplace approximation have a median below 8 binary observations each. Results are in
\code{fit$records$quad_check}, \code{fit$records$dense_check}, \code{fit$records$latent_slope} and \code{fit$records$laplace_counts}.}
\item{fit}{A fit from \code{jaba_fit()} or draws from \code{jaba_draws()}.}
\item{k}{Number of smallest eigenvalues / flattest directions to display.}
\item{top}{Number of largest loadings to display per direction.}
\item{par}{Outer parameter name to profile.}
\item{index}{Element index within \code{par} (default \code{1L}).}
\item{grid}{Optional numeric vector of natural-scale grid values.}
\item{n_points}{Number of profile grid points when \code{grid} is \code{NULL}.}
\item{span}{Half-width of the grid in unconstrained SEs when \code{grid} is \code{NULL}. The default (\code{NULL}) is 1.5 times the Wald half-width (about 2.94 SEs at \code{level = 0.95}), so that the profile reaches the cutoff on both sides when it is wider than a quadratic. A bound the grid does not reach is \code{NA}, and printing says so.}
\item{level}{Confidence level for profile likelihood interval (default \code{0.95}).}
\item{natural}{Logical: is \code{grid} (and the reported interval) on the natural scale? Default \code{TRUE}.}
\item{object}{A \code{jaba_dsl} or \code{jaba_check_result} object.}
\item{jacobian}{With \code{method = "map"}: include the log-Jacobian of the transforms to the unconstrained scale.
\code{FALSE} (default) gives the mode on the natural scale, as Stan's \code{optimize} and PyMC's \code{find_MAP} do, so a
prior means what the literature means (for example gamma(2, rate) is the boundary-avoiding prior of Chung et
al., 2013). The standard errors come from the inverse Hessian at the mode, on the unconstrained scale: a Laplace
approximation of the posterior of the outer parameters. Without the Jacobian an estimate can lie on a bound of its
prior (\verb{lower =}, \verb{upper =}, \code{uniform()}): it then has no standard error (0), and the other standard errors take
it as fixed. With \code{TRUE} the mode is that of the unconstrained scale;
\code{\link[=jaba_draws]{jaba_draws()}} always uses it, and its draws do not rely on the approximation.}

\item{boundary}{With \code{method = "map"} and \code{jacobian = FALSE}: for the SD of an integrated latent variable
(\code{quadrature()}, \code{laplace()}) whose prior has positive density at SD = 0 (half_normal, exponential, pc_sd, ...),
multiply the prior by the SD, the boundary-avoiding gamma(2, 0) kernel (Chung et al., 2013, Psychometrika;
Stan's prior recommendations for modal estimation), so that the mode is not at SD = 0. The SD is found from the
model, not from how it is written: \code{u ~ normal(0, s)}, \code{s * z} with \code{z ~ normal(0, 1)}, \code{normal(0, sqrt(v))},
\code{normal(0, 1 / sqrt(tau))} and \code{normal(0, exp(ls))} all get log SD. The printed fit names the parameters with
this term, or says why there is none. The \code{sd} vector of a
\code{multi_normal()} latent variable is handled the same way, and its correlation matrix (\verb{corr =}, or \verb{cov =} with
an \code{lkj_corr(eta <= 1)} or \code{wishart(nu <= d + 1)} prior) gets 0.5 log det R added to the log density, so that
together they are the Wishart(d + 2, scale to infinity) prior of Chung et al. (2015, JEBS) and the mode is not
at a correlation of +-1. Default \code{TRUE}.}

\item{slope_prior}{With \code{method = "map"}: \code{"float"} (default) replaces the prior of every parameter that multiplies
a quadrature latent variable (\code{a[item] * theta[person]}, \code{exp(la[item]) * theta[person]}) by the floating prior of
BILOG (Mislevy & Stocking, 1989): log a ~ normal(mu, 0.5), mu the mean of the log slopes. \code{"model"} keeps the
priors written in the model. The floating prior fixes only the ratios of the slopes, so a latent variable whose SD
is also free has no scale; such a model stops with an error, however it is written. Fix the SD at 1 or use
\code{"model"}. The choices are printed with the fit and are in \code{fit$records$map}.}

\item{...}{Additional arguments forwarded to \code{lumos::lumos_setup()} or \code{lumos::lumos_fit()}. A name that neither function knows is an error. \code{cvi = list(...)} sets collapsed variational inference: \code{S} (draws for the expectation over the shared layer, default 16; also \code{|> variational(S = )}), \code{max_rounds} (outer rounds, 20), \code{inner_maxit} (steps of the inner solve for the variational mean, 25), \code{damp} (damping of the precision update in (0, 1], 1 is none), \code{tol_p} and \code{tol_L} (convergence of the outer parameters and of the precision, 5e-4 and 1e-4), \code{warm_start} (\code{"auto"}, \code{"laplace"}, \code{"coarse"}, \code{"cold"}), \code{se_eps} and \code{se_side}.}
}
\section{Collapsed variational inference}{
For crossed designs (persons by raters, persons by random items) the latent variables do not split into independent units. Mark the variable of each unit with \code{|> quadrature()} and the shared one with \code{|> variational()}:

\preformatted{m <- jaba_model({
  b0 ~ normal(0, 5)
  sd_th ~ half_normal(2.5)
  sd_r ~ half_normal(2.5)
  theta ~ normal(0, sd_th, dim = N) |> quadrature(points = 5)
  u ~ normal(0, sd_r, dim = R) |> variational(S = 16)
  y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
})
fit <- jaba_fit(m, data)
}

Each unit's latent variable is integrated out by quadrature, the shared layer gets a Gaussian whose precision matrix follows the graph of the model, and the outer parameters maximize the resulting lower bound. The printed objective is an estimate of that bound from \code{S} draws and quadrature, so it is not itself guaranteed to lie below the log-likelihood (\code{logLik()} warns that it is not a log-likelihood). \code{summary()} and \code{confint()} report the outer parameters with profiled linear-response standard errors and the shared layer with its posterior means and standard deviations. \code{fit$records$cvi} holds the number of draws, the rounds and the bound; \code{fit$records$psi_check} the check that doubles \code{S}.
}
\section{AIC and BIC}{
\code{logLik()} of a MAP fit is the log-likelihood at the posterior mode, without the priors, with the latent variables
integrated out. \code{AIC()} and \code{BIC()} use it and the number of outer parameters. The mode does not maximize the
likelihood, so they are a little larger than those of \code{method = "mml"}. With strong priors the number of parameters
overstates how flexible the model is.
}
\value{
\code{jaba_fit()} returns a \code{lumos_fit}; \code{jaba_check()} a \code{jaba_check_result}; \code{jaba_ranef()} the unit-level posterior list.
}
\description{
Compile, check and fit hierarchical latent-variable models with \pkg{lumos}. \code{jaba_fit()} only optimizes (or fits a variational approximation); sampling is done by \code{jaba_draws()}.
}
