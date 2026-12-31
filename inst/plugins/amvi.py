"""Plugin 3 of 4: `amvi`, amortized inference with a neural network.

`gvaq` keeps separate numbers (mu_i, L_i) for every unit. Here one network reads the responses of a unit and returns
them, so the number of parameters no longer grows with the number of units.

This plugin writes its own optimisation loop, so it uses `VariationalProblem` instead of the decorator of plugin 1:

    prob.encoder_features()   responses of each unit, standardized                [units, inputs]
    prob.init_psi()           starting values of the model parameters psi = (u, h)
    prob.eval_context(...)    the same `ctx` as in plugins 1 and 2
    prob.minimize_lbfgs(...)  exact optimisation from a start
    prob.finish(...)          standard errors, person scores, result object

The network is a restriction: it cannot reach every (mu_i, L_i). The last step therefore frees them for a few L-BFGS
iterations. `amortization_gap` in the diagnostics is what that step gains.

The same idea in the package: variational(theta = "normal", amortized = TRUE).
"""

import torch
import torch.nn as nn

try:  # inside the R package jaba.torch
    from jaba_py.plugin import VariationalProblem, solver
except ImportError:  # inside pyjaba
    from pyjaba.plugin import VariationalProblem, solver


@solver("amvi")
def amvi(eng, hidden=64, max_iter=400, lr=0.02, polish=30, draws=1000, seed=1):
    torch.manual_seed(int(seed))
    prob = VariationalProblem(eng, seed=seed)

    def loss(psi, phi):  # minus the bound of plugin 1, summed over units, plus the priors
        ctx = prob.eval_context(psi, phi)
        return -ctx.sum_observed(ctx.elbo_1d_gh())

    # 1. the network: responses of a unit -> its variational parameters
    X = prob.encoder_features()
    encoder = nn.Sequential(
        nn.Linear(X.shape[1], int(hidden)), nn.SiLU(),
        nn.Linear(int(hidden), int(hidden)), nn.SiLU(),
        nn.Linear(int(hidden), prob.r_phi),
    ).to(prob.device, torch.float64)

    # 2. train the network and the model parameters together
    psi = prob.init_psi(requires_grad=True)
    opt = torch.optim.Adam([psi, *encoder.parameters()], lr=float(lr))
    for _step in range(int(max_iter)):
        opt.zero_grad()
        value = loss(psi, encoder(X))
        value.backward()
        opt.step()

    # 3. free the variational parameters
    start = encoder(X).detach()
    amortized = float(loss(psi.detach(), start))
    fit = prob.minimize_lbfgs(loss, psi, start, max_iter=int(polish))
    return prob.finish(
        fit["psi"], fit["phi"], log_evidence=-fit["loss"], converged=fit["converged"], neg_obj_fn=loss,
        draws=draws, diagnostics={"method": "amvi", "nit": fit["nit"], "max_grad": fit["max_grad"],
                                      "amortization_gap": amortized - fit["loss"]},
    )
