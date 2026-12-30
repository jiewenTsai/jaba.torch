"""A solver for the tests only: the log joint density of the engine at one random point.

Returns the point on the natural scale (one draw per parameter, one row per unit for the latent variables) and the value
in `log_evidence`, with the Jacobians of the engine taken out, so that R can compare it with jaba.graph::ir_logjoint().
"""
import numpy as np
import torch

from jaba_py.engine import FitResult, register_solver
from jaba_py.ast_eval import eval_ast
from jaba_py.ops import biject_block


@register_solver("logjoint_point")
def logjoint_point(eng, seed=1, **_):
    gen = torch.Generator().manual_seed(int(seed))

    def draw(*size):
        return 0.7 * torch.randn(*size, generator=gen, dtype=torch.float64)

    u, h, z = draw(eng.q_u), draw(eng.dim_h), draw(eng.n_units, eng.d_theta)
    env, lp_u, lp_h = eng._unpack_env(u, h)
    jac = 0.0  # log |d natural / d unconstrained| of every parameter block
    for x, slices in ((h, eng.h_slices), (u, eng.u_slices)):
        for blk, a, b, shp in slices:
            args = [eval_ast(e, env, context="param", device=eng.device) for e in blk["arg_asts"]] if blk["bijector"] == "interval" else []
            jac = jac + biject_block(x[a:b], blk, shp, args)[1]

    states = [{}]
    if eng.C_classes > 1:
        spec = eng.l1_disc[0]
        values, table = eng._disc_states_list(spec)
        states = [dict(disc_state={spec["var"]: v}, disc_spec=spec, disc_c_idx=c, disc_A_t=table) for c, v in enumerate(values)]
    cls = torch.randint(len(states), (eng.n_units,), generator=gen)
    lj = torch.stack([eng._unit_log_joint_cont(z.unsqueeze(1), env, **s)[:, 0] for s in states], dim=1)
    total = lj.gather(1, cls.unsqueeze(1)).sum()

    theta = np.zeros((eng.n_units, 0))
    if eng.d_theta > 0:  # theta = mean + L z: its log determinant, unit by unit

        def natural(zz):
            t = eng._build_l1_cont_tensors(zz.unsqueeze(1), env)
            return torch.cat([t[s["var"]][:, 0, :] for s in eng.l1_cont], dim=1)

        J = torch.autograd.functional.jacobian(lambda zz: natural(zz).sum(dim=0), z)  # [d, N, d]
        total = total - torch.linalg.slogdet(J.permute(1, 0, 2))[1].sum()
        theta = natural(z).detach().numpy()
    if eng.C_classes > 1:
        theta = np.column_stack([theta, cls.numpy() + 1.0])

    nat = eng._to_natural_batch(u.numpy()[None], h.numpy()[None])
    return FitResult(
        par_names=eng.par_names, estimate=nat[0], sd=np.zeros(nat.shape[1]), vcov=np.zeros((nat.shape[1],) * 2),
        draws=np.repeat(nat, 2, axis=0), log_evidence=float(total + lp_u + lp_h - jac), converged=True,
        unit_mean=theta, unit_sd=np.zeros_like(theta), diagnostics={"method": "logjoint_point"},
    )
