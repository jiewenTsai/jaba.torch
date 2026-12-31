"""A distribution of your own for theta: sinh-arcsinh (Jones & Pewsey, 2009), which can be skewed, in place of the normal one.

Give `variational_objective()` a function `q(phi)` that returns a `torch.distributions` object. PyTorch then draws from it, gives log q
and all derivatives; the search, the standard errors and the person scores come from pyjaba.
"""

import math

import torch
import torch.nn.functional as F
from torch.distributions import AffineTransform, Normal, Transform, TransformedDistribution, constraints

try:
    from jaba_py.plugin import variational_objective
except ImportError:
    from pyjaba.plugin import variational_objective


class SinhArcsinh(Transform):
    """y = sinh((asinh(x) + skew) / tail). PyTorch has no such transform; these are the three things that it asks for."""

    domain = codomain = constraints.real
    bijective, sign = True, 1

    def __init__(self, skew, tail):
        super().__init__()
        self.skew, self.tail = skew, tail

    def _call(self, x):
        return torch.sinh((torch.asinh(x) + self.skew) / self.tail)

    def _inverse(self, y):
        return torch.sinh(self.tail * torch.asinh(y) - self.skew)

    def log_abs_det_jacobian(self, x, y):
        t = (torch.asinh(x) + self.skew) / self.tail
        return t + F.softplus(-2.0 * t) - math.log(2.0) - torch.log(self.tail) - 0.5 * torch.log1p(x**2)


def shash(phi):  # phi [N, 4], all 0 at the start: a normal distribution with sd 0.7
    mean, log_sd, skew, log_tail = phi.unsqueeze(-1).unbind(1)
    return TransformedDistribution(Normal(0.0 * mean, 1.0), [SinhArcsinh(skew, log_tail.exp()), AffineTransform(mean, 0.7 * log_sd.exp())])


@variational_objective("shash", q=shash, n_phi=4)  # one latent dimension
def shash_elbo(ctx, K=64):
    z, log_q = ctx.sample_z(K, return_log_q=True)
    return (ctx.log_joint(z) - log_q).mean(dim=1)
