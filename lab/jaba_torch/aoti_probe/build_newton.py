# 熱點迴圈：二維 MIRT（2PL 型）每人 Laplace 內層 Newton，固定 K 步，閉式梯度與 2x2 Hessian
import time
import torch
from torch.export import Dim

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
K = 6


def newton(theta, y, a, b):
    # theta [N,2], y [N,J], a [J,2], b [J]；事前 N(0, I)
    for _ in range(K):
        eta = theta @ a.T + b                               # [N,J]
        p = torch.sigmoid(eta)
        g = (y - p) @ a - theta                             # [N,2] 對數後驗梯度
        w = p * (1 - p)                                     # [N,J]
        h = torch.einsum("nj,jd,je->nde", w, a, a) + torch.eye(2)   # [N,2,2] 負 Hessian
        theta = theta + torch.linalg.solve(h, g)
    eta = theta @ a.T + b
    p = torch.sigmoid(eta)
    w = p * (1 - p)
    h = torch.einsum("nj,jd,je->nde", w, a, a) + torch.eye(2)
    ll = (y * torch.nn.functional.logsigmoid(eta) + (1 - y) * torch.nn.functional.logsigmoid(-eta)).sum(1)
    lap = -(ll - 0.5 * (theta ** 2).sum(1) - 0.5 * torch.logdet(h)).sum()
    return theta, lap


class M(torch.nn.Module):
    def forward(self, theta, y, a, b):
        return newton(theta, y, a, b)


if __name__ == "__main__":
    J = 20
    a = torch.rand(J, 2) + 0.5
    b = torch.randn(J)
    y = (torch.rand(1000, J) < 0.5).double()
    th = torch.zeros(1000, 2)
    N = Dim("N", min=2, max=10_000_000)
    t0 = time.time()
    ep = torch.export.export(M(), (th, y, a, b), dynamic_shapes={"theta": {0: N}, "y": {0: N}, "a": None, "b": None})
    path = torch._inductor.aoti_compile_and_package(ep, package_path="/tmp/claude-1000/s/212431275679/scratchpad/aoti/newton.pt2")
    print("compiled", f"{time.time() - t0:.1f} s")
    m = torch._inductor.aoti_load_package(path)
    t1, l1 = m(th, y, a, b)
    t2, l2 = M()(th, y, a, b)
    print("python check", float((l1 - l2).abs()), float((t1 - t2).abs().max()))
