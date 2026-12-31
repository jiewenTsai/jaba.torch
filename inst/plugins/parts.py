"""Plugin 4 of 4: `parts`, a method put together from the parts of the package.

A fit has three parts: the objective, the layer that solves the units, and the optimiser of the parameters. Here they are used twice:

  1. q of each unit maximises the Gaussian bound (`gvaq.py`). `normal_units()` solves the units by natural gradient steps, and
     `settle()` finds the parameters.
  2. q is held, and the parameters alone maximise the importance-weighted bound on K draws from it. Holding q is what makes this
     bound safe on fixed draws: a free q would collapse onto one of them.

Try next: another objective in step 1 (any function of `ctx`), or `prob.settle(layer, search=...)` with an optimiser of your own.
"""

import math

import torch

try:  # inside the R package jaba.torch
    from jaba_py.plugin import Layer, VariationalProblem, solver
except ImportError:  # inside pyjaba
    from pyjaba.plugin import Layer, VariationalProblem, solver


@solver("parts")
def solve_parts(eng, K=64, draws=1000, seed=1):
    prob = VariationalProblem(eng, seed=seed)

    # 1. The Gaussian bound: units inside, parameters outside
    def gaussian(psi, phi):
        ctx = prob.eval_context(psi, phi)
        return -ctx.sum_observed(ctx.elbo_1d_gh())

    first = prob.settle(prob.normal_units(gaussian))
    phi, fixed = torch.tensor(first["phi"]), {}

    # 2. The importance-weighted bound in the parameters, with q held
    def weighted(psi):
        ctx = prob.eval_context(psi, phi, crn_cache=fixed)  # the same draws in every step
        z, log_q = ctx.sample_z(K, return_log_q=True)
        return -ctx.sum_observed(torch.logsumexp(ctx.log_joint(z) - log_q, dim=1) - math.log(K))

    # A layer is a value, a gradient and a curvature; automatic differentiation gives the last two
    grad = torch.func.grad_and_value(weighted)
    layer = Layer(
        value_grad=lambda x: (lambda g, v: (float(v), g.numpy()))(*grad(torch.tensor(x))),
        curvature=lambda x: torch.autograd.functional.hessian(weighted, torch.tensor(x)).numpy(),
    )
    fit = prob.settle(layer, first["psi"])
    return prob.finish(
        fit["psi"], first["phi"], log_evidence=-fit["loss"], converged=first["converged"] and fit["converged"],
        draws=draws, curvature=fit["curvature"], diagnostics={"method": "parts", "K": K, "distance_sd": fit["distance_sd"]},
    )
