"""Plugin 2 of 4: `gva`, the same bound by Monte Carlo.

Use this when the predictor is NOT linear in the latents, so that no one-dimensional integral exists. We replace the
expectation by an average over K draws of z:

    ELBO_i ~= mean_k log p(y_i, z_ik | u, h) + entropy(q_i),    z_ik = mu_i + L_i eps_ik.

The draws are written through `mu` and `L`, so PyTorch can differentiate through them (the reparameterization trick).
`ctx.sample_z()` keeps the same eps in every iteration, so L-BFGS sees a smooth function.

Three pieces are ready on `ctx`: `sample_z(K)` gives z [units, K, dimensions], `log_joint(z)` gives
log p(y, z) [units, K], and `entropy` is the entropy of each q_i.

Try next: return `torch.logsumexp(ctx.log_joint(z) - log_q, dim=1) - math.log(K)` with
`z, log_q = ctx.sample_z(K, return_log_q=True)`. With fixed draws that importance-weighted bound can be driven up
without limit; `variational()` therefore draws new points in every step.
"""

try:  # inside the R package jaba.torch
    from jaba_py.plugin import variational_objective
except ImportError:  # inside pyjaba
    from pyjaba.plugin import variational_objective


@variational_objective("gva")
def gva(ctx, K=64):
    z = ctx.sample_z(K)
    return ctx.log_joint(z).mean(dim=1) + ctx.entropy
