"""louis 目標函數的 JAX 版（上限測試，不是移植）。中心固定在 R 匯出的動差中心。
用法：python -I louis_jax.py <資料夾> <標籤>
"""
import sys
import time
import json
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)

d = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "run"
dat = pd.read_csv(f"{d}/data.csv")
cen = pd.read_csv(f"{d}/centre.csv")
gh = pd.read_csv(f"{d}/gh.csv")
ref = pd.read_csv(f"{d}/r_ref.csv")
psi_r = {lab: pd.read_csv(f"{d}/psi_{lab}.csv") for lab in ["p0", "p1"]}

n_p, n_i, n_s = 400, 10, 3
Y = np.zeros((n_p, n_i), dtype=np.int32)
Y[dat.person.values - 1, dat.item.values - 1] = dat.y.values - 1  # 0..3
Y = jnp.asarray(Y)
mode = jnp.asarray(cen["mode"].values)
h = jnp.asarray(cen["h"].values)
x_gh = jnp.asarray(gh.nodes.values)
w_gh = jnp.asarray(gh.weights.values)
U = mode[:, None] + x_gh[None, :] / jnp.sqrt(h)[:, None]  # 人 × 節點
log_c = jnp.log(w_gh) - (-0.5 * x_gh**2 - 0.5 * jnp.log(2 * jnp.pi))
log_det_u = -0.5 * jnp.log(h)
LOG2PI = jnp.log(2 * jnp.pi)


def lnorm(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - jnp.log(s) - 0.5 * LOG2PI


def unpack(psi):
    # R 的 as.vector：log_a 是 10 × 3 依欄攤平
    la = psi[:30].reshape(n_s, n_i).T
    b = psi[30:].reshape(n_s, n_i).T
    return la, b


def loglik_units(psi):
    la, b = unpack(psi)
    a = jnp.exp(la)  # 題 × 步
    # eta[p, t, j, k] = a_jk (u_pt - b_jk)
    eta = a[None, None, :, :] * (U[:, :, None, None] - b[None, None, :, :])
    logits = jnp.concatenate([jnp.zeros(eta.shape[:3] + (1,)), jnp.cumsum(eta, axis=-1)], axis=-1)
    lp = logits - logsumexp(logits, axis=-1, keepdims=True)
    obs = jnp.take_along_axis(lp, jnp.broadcast_to(Y[:, None, :, None], lp.shape[:3] + (1,)), axis=-1)[..., 0]
    ll = obs.sum(-1) + lnorm(U, 0.0, 1.0)  # 人 × 節點
    m_p = logsumexp(ll + log_c[None, :], axis=1)
    return jnp.sum(log_det_u + m_p)


def prior_psi(psi, phi):
    la, b = unpack(psi)
    mu_a, s_a, mu_b, s_b = phi[0], phi[1], phi[2:5], phi[5]
    return jnp.sum(lnorm(la, mu_a, s_a)) + jnp.sum(lnorm(b, mu_b[None, :], s_b))


def prior_outer(phi):
    # mu_a ~ N(0,1), sigma_a ~ half-N(1), mu_b ~ N(0,3), sigma_b ~ half-N(2)
    return (lnorm(phi[0], 0, 1) + lnorm(phi[1], 0, 1) + jnp.log(2.0) + jnp.sum(lnorm(phi[2:5], 0, 3))
            + lnorm(phi[5], 0, 2) + jnp.log(2.0))


USE_OUTER = False


def J(psi, phi):
    o = prior_psi(psi, phi) + (prior_outer(phi) if USE_OUTER else 0.0)
    return -loglik_units(psi) - o


g_psi = jax.grad(J, 0)
H_psi = jax.hessian(J, 0)


def L(psi, phi):
    hh = H_psi(psi, phi)
    sign, ld = jnp.linalg.slogdet(hh)
    return J(psi, phi) + 0.5 * ld


K = 60


def newton(psi0, phi, tol=1e-8, max_it=50):
    def cond(c):
        psi, g, it = c
        return (jnp.max(jnp.abs(g)) >= tol) & (it < max_it)

    def body(c):
        psi, g, it = c
        step = jnp.linalg.solve(H_psi(psi, phi), g)
        psi = psi - step
        return psi, g_psi(psi, phi), it + 1

    psi, g, it = jax.lax.while_loop(cond, body, (psi0, g_psi(psi0, phi), 0))
    return psi, it


@jax.jit
def fn_only(psi0, phi):
    psi, it = newton(psi0, phi)
    hh = H_psi(psi, phi)
    ld = jnp.linalg.slogdet(hh)[1]
    return J(psi, phi) + 0.5 * ld - K / 2 * LOG2PI, psi, it


@jax.jit
def fn_gr(psi0, phi):
    psi, it = newton(psi0, phi)
    hh = H_psi(psi, phi)
    ld = jnp.linalg.slogdet(hh)[1]
    f = J(psi, phi) + 0.5 * ld - K / 2 * LOG2PI
    l_psi, l_phi = jax.grad(L, (0, 1))(psi, phi)
    v = jnp.linalg.solve(hh, l_psi)
    cross = jax.grad(lambda ph: jnp.vdot(g_psi(psi, ph), v))(phi)
    return f, l_phi - cross, psi, it


p_hat = jnp.asarray(ref[ref.point == "p0"].p.values)
out = {"tag": tag}

# 先驗項的檢查：o 和 R 比
psi0 = jnp.asarray(np.concatenate([psi_r["p0"].log_a.values, psi_r["p0"].b.values]))
o_r = ref[ref.point == "p0"].o.values[0]
o_psi = float(prior_psi(psi0, p_hat))
o_all = o_psi + float(prior_outer(p_hat))
USE_OUTER = abs(o_all - o_r) < abs(o_psi - o_r)
out["o_check"] = {"R": o_r, "psi_only": o_psi, "with_outer": o_all, "use_outer": bool(USE_OUTER)}

# 驗證（P-J1）：兩個點的 fn 與 gr
t0 = time.perf_counter()
f0, g0, psi_a, it0 = fn_gr(psi0, p_hat)
jax.block_until_ready(g0)
out["compile_plus_first_s"] = time.perf_counter() - t0
t0 = time.perf_counter()
fo = fn_only(psi0, p_hat)
jax.block_until_ready(fo[0])
out["compile_fn_only_s"] = time.perf_counter() - t0
val = {}
for lab, p in [("p0", p_hat), ("p1", p_hat + 0.05)]:
    f, g, psi_s, it = fn_gr(psi0, p)
    r = ref[ref.point == lab]
    fr = r.fn.values[0]
    gr = r.gr.values
    psi_rr = np.concatenate([psi_r[lab].log_a.values, psi_r[lab].b.values])
    val[lab] = {"fn_jax": float(f), "fn_R": float(fr), "fn_rel": float(abs(f - fr) / abs(fr)),
                "gr_jax": np.asarray(g).tolist(), "gr_R": gr.tolist(),
                "gr_rel_max": float(np.max(np.abs(np.asarray(g) - gr)) / max(np.max(np.abs(gr)), 1e-12)),
                "gr_abs_max": float(np.max(np.abs(np.asarray(g) - gr))),
                "psi_maxdiff": float(np.max(np.abs(np.asarray(psi_s) - psi_rr))), "newton_it": int(it)}
out["validation"] = val

# 計時：和 R 同樣的新點 p_hat + k 0.01，暖啟動用上一個解（R 的 memo 加隱函數外推）
_, _, psi_prev, _ = fn_gr(psi0, p_hat)
times, its = [], []
for k in range(1, 6):
    p = p_hat + 0.01 * k
    t0 = time.perf_counter()
    f, g, psi_prev, it = fn_gr(psi_prev, p)
    jax.block_until_ready(g)
    times.append(time.perf_counter() - t0)
    its.append(int(it))
out["fresh_fn_gr_s"] = times
out["fresh_fn_gr_median_s"] = float(np.median(times))
out["fresh_newton_it"] = its
times = []
for k in range(1, 6):
    p = p_hat - 0.01 * k
    t0 = time.perf_counter()
    f, psi_prev, it = fn_only(psi_prev, p)
    jax.block_until_ready(f)
    times.append(time.perf_counter() - t0)
out["fresh_fn_only_median_s"] = float(np.median(times))
# 內層從冷起點（ψ = 0）時的 Newton 步數，只是參考
_, _, _, it_cold = fn_gr(jnp.zeros(60), p_hat + 0.01)
out["cold_start_newton_it"] = int(it_cold)
# 單一元件：J、梯度、Hessian 各一次的時間
for name, f_ in [("J", jax.jit(J)), ("grad", jax.jit(g_psi)), ("hess", jax.jit(H_psi))]:
    f_(psi0, p_hat).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(20):
        r_ = f_(psi0, p_hat)
    r_.block_until_ready()
    out[f"t_{name}_ms"] = (time.perf_counter() - t0) / 20 * 1000
print(json.dumps(out, indent=1))
with open(f"{d}/jax_{tag}.json", "w") as fh:
    json.dump(out, fh, indent=1)


# ---- Louis 結構的 Hessian（和 louis.R 同一個演算法）：逐列 6 維區塊的梯度與 Hessian，π 加權 ----
def row_ll(th6, u, yy):
    a = jnp.exp(th6[:3])
    eta = a * (u - th6[3:])
    logits = jnp.concatenate([jnp.zeros(1), jnp.cumsum(eta)])
    return logits[yy] - logsumexp(logits)


row_g = jax.vmap(jax.vmap(jax.vmap(jax.grad(row_ll), (0, None, 0)), (None, 0, None)), (None, 0, 0))
row_h = jax.vmap(jax.vmap(jax.vmap(jax.hessian(row_ll), (0, None, 0)), (None, 0, None)), (None, 0, 0))
row_v = jax.vmap(jax.vmap(jax.vmap(row_ll, (0, None, 0)), (None, 0, None)), (None, 0, 0))
# 區塊內座標 c（0..5：la 步 1..3、b 步 1..3）在 ψ（60）的位置
POS = np.zeros((n_i, 6), dtype=np.int32)
for j in range(n_i):
    for k in range(3):
        POS[j, k] = j + n_i * k
        POS[j, 3 + k] = 30 + j + n_i * k
POS = jnp.asarray(POS)
prior_h = jax.hessian(prior_psi, 0)


def H_louis(psi, phi):
    la, b = unpack(psi)
    th = jnp.concatenate([la, b], axis=1)  # 題 × 6
    ll = row_v(th, U, Y)  # 人 × 節點 × 題
    a = ll.sum(-1) + lnorm(U, 0.0, 1.0) + log_c[None, :]
    pi = jax.nn.softmax(a, axis=1)  # 人 × 節點
    gr = row_g(th, U, Y)  # 人 × 節點 × 題 × 6
    D = jnp.zeros((n_p, U.shape[1], 60)).at[:, :, POS.reshape(-1)].set(gr.reshape(n_p, U.shape[1], -1))
    gbar = jnp.einsum("pt,ptk->pk", pi, D)
    dc = D - gbar[:, None, :]
    C = jnp.einsum("pt,ptk,ptl->kl", pi, dc, dc)
    S = row_h(th, U, Y)  # 人 × 節點 × 題 × 6 × 6
    Bj = jnp.einsum("pt,ptjcd->jcd", pi, S)
    B = jnp.zeros((60, 60)).at[POS[:, :, None], POS[:, None, :]].add(Bj)
    hh = -B - C - prior_h(psi, phi)
    return (hh + hh.T) / 2


def L2(psi, phi):
    return J(psi, phi) + 0.5 * jnp.linalg.slogdet(H_louis(psi, phi))[1]


def newton2(psi0, phi, tol=1e-8, max_it=50):
    def cond(c):
        psi, g, it = c
        return (jnp.max(jnp.abs(g)) >= tol) & (it < max_it)

    def body(c):
        psi, g, it = c
        psi = psi - jnp.linalg.solve(H_louis(psi, phi), g)
        return psi, g_psi(psi, phi), it + 1

    psi, g, it = jax.lax.while_loop(cond, body, (psi0, g_psi(psi0, phi), 0))
    return psi, it


@jax.jit
def fn_only2(psi0, phi):
    psi, it = newton2(psi0, phi)
    return J(psi, phi) + 0.5 * jnp.linalg.slogdet(H_louis(psi, phi))[1] - K / 2 * LOG2PI, psi, it


@jax.jit
def fn_gr2(psi0, phi):
    psi, it = newton2(psi0, phi)
    hh = H_louis(psi, phi)
    f = J(psi, phi) + 0.5 * jnp.linalg.slogdet(hh)[1] - K / 2 * LOG2PI
    l_psi, l_phi = jax.grad(L2, (0, 1))(psi, phi)
    v = jnp.linalg.solve(hh, l_psi)
    cross = jax.grad(lambda ph: jnp.vdot(g_psi(psi, ph), v))(phi)
    return f, l_phi - cross, psi, it


out2 = {"tag": tag + "_louis"}
out2["H_louis_vs_autodiff_maxabs"] = float(jnp.max(jnp.abs(H_louis(psi0, p_hat) - H_psi(psi0, p_hat))))
t0 = time.perf_counter()
r_ = fn_gr2(psi0, p_hat)
jax.block_until_ready(r_[1])
out2["compile_plus_first_s"] = time.perf_counter() - t0
t0 = time.perf_counter()
r_ = fn_only2(psi0, p_hat)
jax.block_until_ready(r_[0])
out2["compile_fn_only_s"] = time.perf_counter() - t0
val = {}
for lab, p in [("p0", p_hat), ("p1", p_hat + 0.05)]:
    f, g, psi_s, it = fn_gr2(psi0, p)
    r = ref[ref.point == lab]
    fr, grr = r.fn.values[0], r.gr.values
    val[lab] = {"fn_rel": float(abs(f - fr) / abs(fr)),
                "gr_rel_max": float(np.max(np.abs(np.asarray(g) - grr)) / max(np.max(np.abs(grr)), 1e-12)),
                "gr_abs_max": float(np.max(np.abs(np.asarray(g) - grr))), "newton_it": int(it)}
out2["validation"] = val
_, _, psi_prev, _ = fn_gr2(psi0, p_hat)
times, its = [], []
for k in range(1, 6):
    p = p_hat + 0.01 * k
    t0 = time.perf_counter()
    f, g, psi_prev, it = fn_gr2(psi_prev, p)
    jax.block_until_ready(g)
    times.append(time.perf_counter() - t0)
    its.append(int(it))
out2["fresh_fn_gr_s"] = times
out2["fresh_fn_gr_median_s"] = float(np.median(times))
out2["fresh_newton_it"] = its
times = []
for k in range(1, 6):
    p = p_hat - 0.01 * k
    t0 = time.perf_counter()
    f, psi_prev, it = fn_only2(psi_prev, p)
    jax.block_until_ready(f)
    times.append(time.perf_counter() - t0)
out2["fresh_fn_only_median_s"] = float(np.median(times))
hj = jax.jit(H_louis)
hj(psi0, p_hat).block_until_ready()
t0 = time.perf_counter()
for _ in range(20):
    r_ = hj(psi0, p_hat)
r_.block_until_ready()
out2["t_H_louis_ms"] = (time.perf_counter() - t0) / 20 * 1000
print(json.dumps(out2, indent=1))
with open(f"{d}/jax_{tag}_louis.json", "w") as fh:
    json.dump(out2, fh, indent=1)
