# 2PL 邊際概似（GH 求積）的 fn + gr，用 torch.func 寫，torch.export 後交給 AOTInductor 編譯
import time
import numpy as np
import torch
from torch.export import Dim

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

Q = 21
x, w = np.polynomial.hermite_e.hermegauss(Q)          # 機率學家的 Hermite：權重對 N(0,1)
NODES = torch.tensor(x)
LOGW = torch.log(torch.tensor(w / w.sum()))


def nll(par, y, nodes, logw):
    j = y.shape[1]
    a, b = par[:j], par[j:]
    eta = nodes[:, None] * a[None, :] + b[None, :]      # [Q, J]
    lp1 = torch.nn.functional.logsigmoid(eta)
    lp0 = torch.nn.functional.logsigmoid(-eta)
    ll = y @ lp1.T + (1 - y) @ lp0.T                     # [N, Q]
    return -torch.logsumexp(ll + logw[None, :], dim=1).sum()


class FnGr(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("nodes", NODES)
        self.register_buffer("logw", LOGW)

    def forward(self, par, y):
        g, v = torch.func.grad_and_value(nll)(par, y, self.nodes, self.logw)
        return v, g


if __name__ == "__main__":
    J = 20
    par = torch.cat([torch.full((J,), 1.2), torch.zeros(J)])
    y = (torch.rand(1000, J) < 0.5).double()
    N = Dim("N", min=2, max=10_000_000)
    t0 = time.time()
    from torch.fx.experimental.proxy_tensor import make_fx
    fg = lambda p, yy, nd, lw: torch.func.grad_and_value(nll)(p, yy, nd, lw)[::-1]
    flat = make_fx(fg, tracing_mode="symbolic")(par, y, NODES, LOGW)   # 把 grad 展開成純 aten 運算，常數改成輸入
    class Flat(torch.nn.Module):
        def __init__(self, gm):
            super().__init__()
            self.gm = gm
        def forward(self, par, y, nd, lw):
            return self.gm(par, y, nd, lw)
    ep = torch.export.export(Flat(flat), (par, y, NODES, LOGW), dynamic_shapes={"par": None, "y": {0: N}, "nd": None, "lw": None})
    path = torch._inductor.aoti_compile_and_package(ep, package_path="/tmp/claude-1000/s/212431275679/scratchpad/aoti/twopl.pt2")
    print("compiled", path, f"{time.time() - t0:.1f} s")
    m = torch._inductor.aoti_load_package(path)
    v, g = m(par, y, NODES, LOGW)
    v2, g2 = FnGr()(par, y)
    print("python check", float((v - v2).abs()), float((g - g2).abs().max()))
