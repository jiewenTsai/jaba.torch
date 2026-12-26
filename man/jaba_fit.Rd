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
\item{fixed}{Optional named list of outer parameter elements fixed on the natural scale (\code{NA} for free elements). This argument does not take variables that are integrated out. \code{|> fix()} in the model does, see the section on fixed values. Not available with \code{method = "iwvi"}.}
\item{threads}{Number of C++ worker threads (\code{NULL} = automatic physical cores).}
\item{maxit}{Maximum outer optimizer iterations. With collapsed variational inference it caps the outer rounds: the smaller of \code{maxit} and the default 20 rounds is used, unless \code{cvi = list(max_rounds = )} is given.}
\item{psi}{How the shared latent layer is handled (latent variables that the units have in common, such as raters or random item effects, marked \code{|> laplace()} or \code{|> variational()}). \code{"auto"} (default) follows the model: \code{|> variational()} (or its short form \code{|> vi()}) on the shared variable together with \code{|> quadrature()} on the variable of each unit gives collapsed variational inference, otherwise Laplace. \code{"cvi"} asks for collapsed variational inference on a model written with \code{|> laplace()}; it needs a variable integrated by quadrature for each unit. \code{"laplace"} uses the Laplace approximation and warns when it overrides a \code{|> variational()} in the model. All shared variables get one method, see the section on marks.}
\item{seed}{Integer random seed. It also sets the random starting values of latent classes, see that section.}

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
\item{index}{Element index within \code{par} (default \code{1L}). With \code{fix()} it is the position in the variable.}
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
\section{Marks that are not followed}{

The marks in the model (\code{quadrature()}, \code{laplace()}, \code{variational()}) say how each latent variable is integrated out. In
some models the fit uses another method. It then gives one message with the names of the variables, what the model says and
what is used. \code{print()} repeats it, and \code{fit$records$marks} holds the text.

\itemize{
\item All shared variables get one method. When one is marked \code{laplace()} and another \code{variational()}, collapsed variational
inference is used for all of them. \code{psi = "laplace"} uses the Laplace approximation for all of them, with a warning.
\item \code{method = "map"}, \code{"mml"} and \code{"laplace"} integrate a variable of the units that is marked \code{variational()} by quadrature or by
the Laplace approximation. \code{method = "elbo"}, the default for such a model, uses the variational approximation.
\item With four or more latent variables per unit the integral uses quasi-Monte Carlo (Halton) points, also when the model has
\code{quadrature(points = )}. The argument \code{points} of \code{jaba_fit()} gives a grid.
}

There is no message when an argument names the method itself, such as \code{method = "elbo"} with \code{quadrature()} in the model or
\code{psi = "cvi"} when all shared variables are marked \code{laplace()}.
}

\section{Fixed values}{

\verb{|> fix(values)} holds elements of a variable at known values (\code{NA} = free): \code{b ~ normal(0, 2, dim = J) |> fix(v)}. This
works for parameters and for variables that are integrated out, such as the abilities of some persons in
\code{theta ~ normal(0, s, dim = N) |> fix(v)}.
\itemize{
\item By default the fixed values do not count as data for the parameters of the prior: \code{s} is estimated from the free
elements only. The observations that depend on a fixed element are in the likelihood as always.
\item \verb{|> fix(v, as_data = TRUE)} counts them, as if the fixed values were observed draws from the prior. Use it for known
values from the same population.
}

Each fit prints which rule it used, and \code{print()} and \code{summary()} repeat it. When the prior has no unknown parameters
both give the same estimates. The rule also holds for the default prior of the slopes (\code{slope_prior = "float"}): a fixed
slope is in the mean of the log slopes only with \code{as_data = TRUE}. This changes the estimates also when the prior in the
model has no unknown parameters.

When all elements that inform a parameter are fixed, for example the effects of group 2 in
\code{u ~ normal(0, tau[group], dim = J) |> fix(v)}, there are no data for \code{tau[2]}. The fit names such parameters. Do not
interpret their values.

\code{coef()}, \code{summary()} and \code{jaba_draws()} show fixed elements at their values. They have no uncertainty (the standard error
is 0, the layer in \code{summary()} is \code{fixed}) and are not in \code{vcov(natural = TRUE)} or in the number of parameters of \code{AIC()}
and \code{BIC()}. With \code{as_data = TRUE} the density of the fixed values is part of \code{logLik()}, so compare \code{AIC()} only between
fits with the same rule.

\code{nobs()}, which \code{BIC()} uses, counts one for each unit with a free latent variable. The responses of a person whose
latent variable is fixed are independent given the parameters, so each of them counts one: 60 free and 60 fixed persons
with 6 responses each give 60 + 360 = 420. With \code{as_data = TRUE} each fixed value counts one more when the prior has
unknown parameters. jaba.rtmb counts in the same way. When no variable is integrated by quadrature (only the Laplace
approximation of effects together), \code{nobs()} is the number of observations, with or without \code{fix()}.

A variable with \code{fix()} cannot be marked with \code{quadrature()} or \code{laplace()}: the method is chosen for it. With
\code{method = "map"} it gets the defaults of a marked variable, the boundary-avoiding term for its SD (\code{boundary = TRUE}) and
the floating slope prior, and the fit prints this. A variable without \code{fix()} and without a mark does not get them. To
compare it with the same model with \code{fix()}, mark it, or fit both with \code{boundary = FALSE} and \code{slope_prior = "model"}.
A variable with \code{fix()} is integrated out only when its prior has an unknown parameter. With \code{theta ~ normal(0, 1, dim = N)
|> fix(v)} the free abilities are estimated as parameters, which is not what \code{quadrature()} does. Write
\code{s ~ half_normal(1)}, \code{theta ~ normal(0, s, dim = N) |> fix(v)} and \code{jaba_fit(fixed = list(s = 1))}.
A variable of the units with \code{fix()} together with \verb{|> variational()} on the shared one gives collapsed variational inference.
\code{fix()} works with \code{tie()}. In \code{multi_normal()} some elements of a row can be fixed; the free ones then have their marginal distribution, and
with 3 or more dimensions they are integrated by the Laplace approximation. Classes cannot be fixed here: give the known
classes in \code{data} with \code{NA} for the others and write \code{z ~ categorical(w, observed = TRUE) |> enumerate()}. They count as data
for \code{w}. \code{fix()} at the end of the range of a prior, such as a guessing parameter with a \code{beta()} prior at 0, stops.

A model with \code{cut()} stops: its estimates come from two stages, see \code{\link[=jaba_cut]{jaba_cut()}}.
}

\section{Predictors with large numbers}{

With \code{method = "mml"} and \code{"laplace"} the slope of a calendar year or of an income gets the same estimate, log-likelihood and
standard error as with the scaled predictor: the optimizer centres and scales by itself. It is still better to subtract the
mean of the predictor and to divide it by its SD:
\itemize{
\item With \code{method = "elbo"} the fit can stop a little short of the best estimates or have no standard errors. Centre and scale the
predictor there.
\item A year next to its square can have no standard errors when it spans only a few years, such as 2018 to 2022, also in a large sample. A
warning says so. The estimates can then be wrong as well. Subtract the mean of the year before you square it.
\item The intercepts, difficulties or thresholds are the values at 0 of the predictor. For a year they are far from the data and have large
standard errors.
\item With \code{method = "map"} the priors of the intercepts act on these values and can change the slope and its standard error a lot. When
the mean of a predictor is more than 5 SDs, as for a year, \code{jaba_fit()} estimates from the information matrix how far the slope, or
the mean of random slopes, would move without the priors of the intercepts. A warning comes when this is more than 0.3 standard
errors, or when the standard error would be more than 1.3 times as large.
The predictor can be multiplied by weights, known loadings or a 0/1 variable, and rates by an exposure, when the model has this
product. When you compute the product first and give it in \code{data}, its mean can be less than 5 SDs, and there is no warning.
\item This cannot be computed with \code{se = FALSE}, when all intercepts or difficulties are integrated out and their prior has no free mean, such as
\code{b ~ normal(0, 3, dim = J) |> laplace()}, or when a positive intercept is estimated at 0. The warning then comes only for predictors
with large numbers, such as a year, and it can come when the priors do not matter. An age with a mean of 15.8 and an SD of 0.3
gives no warning there, although its slope can be far too small. Slopes written as \code{exp(lg) * year} are not checked either.
No warning does not prove that the priors do not matter: the safe way is to subtract the mean.
\item The sampler of \code{\link[=jaba_draws]{jaba_draws()}} is not tested with such predictors.
}
}

\section{Latent classes}{

Without \code{inits} the parameters of all classes (\code{b[item, z[person]]}) usually have the same starting values. The
gradient is then the same for every class, and the optimizer ends at a point where all classes are equal, which is
usually not the maximum. When classes have the same or almost the same estimates, or the fit uses only one class, it
is started again from 10 random points (\code{seed} makes them reproducible, and your own random numbers are not affected):
\itemize{
\item A better fit is found, and you gave no \code{inits} for the classes: the best result is kept, and a message says how many
of the 10 reached it.
\item A better fit is found, and you gave \code{inits} for the classes: your result is kept with \code{convergence = 1} and a
warning. \code{fit$records$class_starts$inits} has the starting values of the better fit.
\item Nothing better is found and the information matrix is positive definite: this is the best fit found, and the data and
the priors do not ask for that many classes. \code{convergence} does not change, and a message says which classes are equal.
\item Nothing better is found and the information matrix is not positive definite: the data do not tell the classes apart,
and the fit has \code{convergence = 1} and a warning.
}

\code{fit$records$class_starts} has the objectives of the 10 fits. They take about 10 times as long as one fit without
standard errors; \code{inits} that differ between the classes avoid them. The starts lie around the first fit, and a fit with
different classes is not checked, so a better maximum can exist: compare several sets of \code{inits}. The numbers of the
classes have no order; \verb{|> ordered()} or \code{inits} sets one.
}

\section{Hidden Markov models and latent transitions}{

\code{markov()} is not supported. For a few time points and few states use one class for each path through the states, with
the paths in \code{data}. For two states, four time points and data in long form (\code{y}, \code{id}, \code{t}):

\if{html}{\out{<div class="sourceCode r">}}\preformatted{state <- as.matrix(expand.grid(rep(list(1:2), 4)))  # one row for each of the 2^4 paths
m <- jaba_model(\{
  mu ~ normal(0, 2, dim = 2) |> ordered()
  p0 ~ dirichlet(c(2, 2))
  P ~ dirichlet(c(2, 2), dim = 2)
  path <- p0[s1] * P[s1, s2] * P[s2, s3] * P[s3, s4]
  z ~ categorical(p = path, dim = N) |> enumerate()
  y ~ normal(mu[state[z[id], t]], 1, observed = TRUE)
\})
fit <- jaba_fit(m, list(N = N, y = y, id = id, t = t, state = state,
  s1 = state[, 1], s2 = state[, 2], s3 = state[, 3], s4 = state[, 4]))
}\if{html}{\out{</div>}}

The likelihood is that of the forward algorithm. With one class variable for each time point
(\code{z2 ~ categorical(p = P[z1[id], ], dim = N) |> enumerate()}) the packages jaba and jaba.rtmb fit the same model.
}

\section{AIC and BIC}{
\code{logLik()} of a MAP fit is the log-likelihood at the posterior mode, without the priors, with the latent variables
integrated out. \code{AIC()} and \code{BIC()} use it and the number of outer parameters. The mode does not maximize the
likelihood, so they are a little larger than those of \code{method = "mml"}. With strong priors the number of parameters
overstates how flexible the model is.
}
\value{
\code{jaba_fit()} returns a \code{lumos_fit}; \code{jaba_check()} a \code{jaba_check_result}; \code{jaba_ranef()} the unit-level posterior list, in which elements held by \code{fix()} keep their place, with their value and an SD of 0, also together with \code{tie()}.
}
\description{
Compile, check and fit hierarchical latent-variable models with \pkg{lumos}. \code{jaba_fit()} only optimizes (or fits a variational approximation); sampling is done by \code{jaba_draws()}.
}
