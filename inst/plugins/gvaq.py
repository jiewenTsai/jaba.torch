"""Plugin 1 of 3: `gvaq`, Gaussian variational approximation with quadrature.

You write the objective of ONE unit; the framework does the rest.

The model gives log p(y_i, z_i | u, h). We approximate the posterior of the latent z_i by a normal q_i with
mean `ctx.mu[i]` and Cholesky factor `ctx.L[i]`, and maximise the evidence lower bound

    ELBO_i = E_q[log p(y_i | z_i, u)] - KL(q_i || N(0, I)).

When the predictor is linear in z, each response needs only a one-dimensional normal integral. `ctx.elbo_1d_gh()`
computes it with `n_points` Gauss-Hermite nodes (an argument of every fit), for any number of latent dimensions.

What `@variational_objective` adds: starting values, L-BFGS over (u, h, all q_i), standard errors that account for the
uncertainty of the q_i (Schur complement), person scores, and the result object.

The same answer from the package: variational(theta = "normal", K = 1).
"""

try:  # inside the R package jaba.torch
    from jaba_py.plugin import variational_objective
except ImportError:  # inside pyjaba
    from pyjaba.plugin import variational_objective


@variational_objective("gvaq")
def gvaq(ctx):
    return ctx.elbo_1d_gh()  # one number per unit
