"""Gate 1 (docs/14, docs/06 acceptance) for a Dreamer-4-style shortcut-forcing predictor on the stochastic toy (src/stoch.py), one step, clean context.
Implements: x-prediction, step-size input d (powers of two up to K_max=4, d_min=1/K_max, K_max=64), tau on the d-grid, bootstrap loss (Eq.7: step d target = mean of two d/2 steps, stop-grad), ramp weight 0.9tau+0.1.
Reading of Eq.7 (to verify against the HTML): the big step d is trained to match the average velocity of two consecutive d/2 steps.
usage: python src/shortcut_gate1.py SEED [--steps N] [--mode shortcut|flow] -> prints JSON"""
import sys, json, argparse, math
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent)); import stoch as S
DBG = ''; PBOOT = None
SC = S.SC; KMAX = 64; DMIN = 1.0 / KMAX   # Dreamer 4 Eq.4: d ~ 1/U({1,2,4,...,K_max}); K_max=64 chosen a priori (paper compares to 64-step baseline; exact K_max not read) ; inference uses K=4
class Net(nn.Module):
    def __init__(s, h=256):
        super().__init__(); s.n = nn.Sequential(nn.Linear(4 + 8 + 16 + 16, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 4))
    def forward(s, z, tau, d, c): return s.n(torch.cat([z, c, S.temb(tau), S.temb(d)], -1))
def batch(rng, bs, T=40):
    P = torch.from_numpy(S.sim(bs, T, rng)).reshape(bs, T, 4); o = rng.integers(0, T - 2, bs); w = torch.stack([P[i, o[i]:o[i] + 3] for i in range(bs)])
    return w[:, :2].flatten(1), (w[:, 2] - w[:, 1]) * SC
def loss_fn(net, c, x1, mode):
    B = len(c); z0 = torch.randn(B, 4); w = lambda t: 0.9 * t + 0.1
    if mode == "flow":   # plain x-pred flow matching with the same ramp weight, d fixed at DMIN, tau uniform
        tau = torch.rand(B); zt = (1 - tau[:, None]) * z0 + tau[:, None] * x1; d = torch.full((B,), DMIN)
        return (((net(zt, tau, d, c) - x1) ** 2).mean(1) * w(tau)).mean()
    j = torch.randint(0, int(math.log2(KMAX)) + 1, (B,)); d = 0.5 ** j.float()       # d in {1,1/2,...,1/K_max}
    if PBOOT is not None: d = torch.where(torch.rand(B) < PBOOT, d, torch.full((B,), DMIN))   # setting 2: only a fraction PBOOT of rows use the sampled step size (shortcut-models practice, 1/4); rest are d_min flow rows
    n_grid = (1.0 / d).round(); tau = torch.floor(torch.rand(B) * n_grid) * d  # tau on the d-grid, <= 1-d
    zt = (1 - tau[:, None]) * z0 + tau[:, None] * x1
    flow = (d <= DMIN * 1.0001)
    with torch.no_grad():
        h = d / 2; xh1 = net(zt, tau, torch.clamp(h, min=1e-3), c); b1 = (xh1 - zt) / (1 - tau[:, None]); z1 = zt + b1 * h[:, None]
        xh2 = net(z1, tau + h, torch.clamp(h, min=1e-3), c); b2 = (xh2 - z1) / (1 - (tau + h)[:, None]); tgt_v = (b1 + b2) / 2
    xh = net(zt, tau, d, c)
    l_flow = ((xh - x1) ** 2).mean(1)
    l_boot = ((1 - tau) ** 2) * ((((xh - zt) / (1 - tau[:, None]) - tgt_v) ** 2).mean(1))
    if DBG == 'noboot': return (l_flow * flow.float() * w(tau)).sum() / flow.float().sum().clamp_min(1)
    return (torch.where(flow, l_flow, l_boot) * w(tau)).mean()
@torch.no_grad()
def sample(net, c, K, flow=False):
    B = len(c); z = torch.randn(B, 4); d = 1.0 / K
    for i in range(K):
        tau = torch.full((B,), i * d); xh = net(z, tau, torch.full((B,), DMIN if flow else d), c); z = z + (xh - z) / (1 - tau[:, None]) * d
    return z / SC            # displacement in position units
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--mode", default="shortcut"); ap.add_argument("--dbg", default=""); ap.add_argument("--pboot", type=float, default=-1); a = ap.parse_args()
    global DBG, PBOOT; DBG = a.dbg; PBOOT = a.pboot if a.pboot >= 0 else None; torch.set_num_threads(1); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); net = Net(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for it in range(a.steps):
        for g in opt.param_groups: g["lr"] = 1e-3 * (1 - it / a.steps) + 1e-5
        c, x1 = batch(rng, 256); l = loss_fn(net, c, x1, a.mode); opt.zero_grad(); l.backward(); opt.step()
        if (it + 1) % 2000 == 0: print("it", it + 1, "loss", float(l), flush=True, file=sys.stderr)
    # evaluation contexts: held-out sims, filter balls away from walls
    r2 = np.random.default_rng(a.seed + 777); P = S.sim(2000, 6, r2).reshape(2000, 6, S.NB, 2); ctx = P[:, 2:4]; vctx = ctx[:, 1] - ctx[:, 0]; pos = ctx[:, 1]
    ok = ((pos > 0.15) & (pos < 0.85)).all(-1).all(-1) & (np.linalg.norm(vctx, axis=-1) > 0.015).all(-1); idx = np.flatnonzero(ok)[:512]
    c = torch.as_tensor(np.concatenate([ctx[idx, 0].reshape(len(idx), 4), ctx[idx, 1].reshape(len(idx), 4)], 1), dtype=torch.float32); vc = vctx[idx]; M = 64
    res = {"seed": a.seed, "mode": a.mode, "n_ctx": int(len(idx))}
    true_speed = float(np.linalg.norm(vc, axis=-1).mean()); s_ball = np.linalg.norm(vc, axis=-1); true_spread = float((s_ball * math.sqrt(1 - (1 - S.Q) ** 2)).mean()); true_turn = S.Q * (1 - 60.0 / 360.0)
    for K in (1, 2, 4, 64):
        cc = c.repeat_interleave(M, 0); dsp = sample(net, cc, K, a.mode == 'flow').reshape(len(idx), M, S.NB, 2)
        sp = np.linalg.norm(dsp.numpy(), axis=-1); mean_speed = float(sp.mean())
        cosang = (dsp.numpy() * vc[:, None]).sum(-1) / (np.linalg.norm(dsp.numpy(), axis=-1) * np.linalg.norm(vc, axis=-1)[:, None] + 1e-12); turn = float((np.degrees(np.arccos(np.clip(cosang, -1, 1))) > 30).mean())
        ds = dsp.numpy(); spread = float(np.sqrt(((ds - ds.mean(1, keepdims=True)) ** 2).sum(-1).mean(1)).mean())
        res[f"K{K}"] = {"mean_speed": mean_speed, "speed_ratio": mean_speed / true_speed, "turn_frac": turn, "turn_ratio": turn / true_turn, "spread": spread, "spread_ratio": spread / true_spread}
    r = res["K4"]; res["true"] = {"speed": true_speed, "turn_frac": true_turn, "spread": true_spread}
    res["GATE1_K4_pass"] = bool(abs(r["speed_ratio"] - 1) <= 0.03 and 1 / 1.5 <= r["turn_ratio"] <= 1.5 and r["spread_ratio"] > 0.5)
    print(json.dumps(res))
if __name__ == "__main__": main()
