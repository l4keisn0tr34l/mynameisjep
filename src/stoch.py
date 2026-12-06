"""Stochastic oracle: balls get random direction kicks (prob q per ball per step; speed kept). Exact-position latent, L=2 context.
Compare deterministic MSE predictor vs flow-matching x-pred diffusion predictor (K=4 Euler, M samples per context).
Metrics (vs ONE true realization): CRPS per coord, ensemble-mean RMSE, mean rollout speed vs true speed (contraction), speed-spread."""
import sys, json, argparse, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
NB = 2; Q = 0.05
def sim(n, T, rng):
    pos = rng.uniform(0.15, 0.85, (n, NB, 2)); ang = rng.uniform(0, 2 * np.pi, (n, NB)); sp = rng.uniform(0.02, 0.05, (n, NB))
    P = np.zeros((n, T, NB, 2), np.float32)
    for t in range(T):
        P[:, t] = pos
        kick = rng.random((n, NB)) < Q; ang = np.where(kick, rng.uniform(0, 2 * np.pi, (n, NB)), ang)
        vel = np.stack([np.cos(ang), np.sin(ang)], -1) * sp[..., None]; pos = pos + vel
        for ax in range(2):
            lo, hi = pos[..., ax] < 0.05, pos[..., ax] > 0.95
            pos[..., ax] = np.clip(pos[..., ax], 0.05, 0.95)
            # reflect heading
            a = np.where(lo | hi, (np.pi - ang) if ax == 0 else -ang, ang); ang = a
    return P
def temb(t, n=16):
    f = torch.exp(torch.linspace(0, math.log(100), n // 2)); a = t[..., None] * f * 2 * math.pi; return torch.cat([a.sin(), a.cos()], -1)
class Net(nn.Module):
    def __init__(s, h=256):
        super().__init__(); s.n = nn.Sequential(nn.Linear(4 + 8 + 16, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 4))
    def forward(s, zt, tau, c): return s.n(torch.cat([zt, c, temb(tau)], -1))
SC = 8.0  # scale deltas so targets are O(1)
def gen(net, c, mode, K=4):
    B = c.shape[0]; last = c[:, 4:]
    if mode == 'det': return last + net(torch.zeros(B, 4), torch.zeros(B), c) / SC
    z = torch.randn(B, 4); d = 1.0 / K
    for i in range(K):
        tau = torch.full((B,), i * d); xh = net(z, tau, c); v = (xh - z) / (1 - tau[:, None]).clamp_min(1e-3); z = z + v * d
    return last + z / SC
def run(seed, mode, steps=6000, bs=256, H=24, n=256, M=16):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); T = 40
    for it in range(steps):
        for g in opt.param_groups: g['lr'] = 1e-3 * (1 - it / steps) + 1e-5
        S = torch.from_numpy(sim(bs, T, rng)).reshape(bs, T, 4); o = rng.integers(0, T - 2, bs); w = torch.stack([S[i, o[i]:o[i] + 3] for i in range(bs)])
        c = w[:, :2].flatten(1); tgt = (w[:, 2] - w[:, 1]) * SC
        if mode == 'det': loss = F.mse_loss(net(torch.zeros(bs, 4), torch.zeros(bs), c), tgt)
        else:
            tau = torch.rand(bs); z0 = torch.randn(bs, 4); zt = (1 - tau[:, None]) * z0 + tau[:, None] * tgt
            loss = (((net(zt, tau, c) - tgt) ** 2) * (0.9 * tau + 0.1)[:, None]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        r2 = np.random.default_rng(seed + 1000); S = torch.from_numpy(sim(n, H + 2, r2)).reshape(n, H + 2, 4)
        m = 1 if mode == 'det' else M
        buf = S[:, None, :2].repeat(1, m, 1, 1).reshape(n * m, 2, 4); out = {}
        spd_true = lambda t: float(((S[:, t + 1] - S[:, t]).reshape(n, NB, 2).norm(dim=-1)).mean())
        for k in range(1, H + 1):
            nz = gen(net, buf.flatten(1), mode); buf = torch.cat([buf[:, 1:], nz[:, None]], 1)
            if k in (1, 4, 8, 16, 24):
                X = nz.reshape(n, m, 4); y = S[:, k + 1]
                mae = (X - y[:, None]).abs().mean(1)
                if m > 1: sp = (X[:, :, None] - X[:, None]).abs().mean((1, 2)); crps = (mae - 0.5 * sp).mean()
                else: crps = mae.mean()
                prev = buf[:, 0]; vel = (nz - prev).reshape(n, m, NB, 2).norm(dim=-1)  # speed of last step
                out[k] = dict(crps=float(crps), ens_mean_rmse=float(((X.mean(1) - y) ** 2).mean().sqrt()), speed=float(vel.mean()), true_speed=spd_true(k),
                              sample_rmse=float(((X - y[:, None]) ** 2).mean().sqrt()))
    return dict(seed=seed, mode=mode, res=out)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int); ap.add_argument("--mode"); a = ap.parse_args(); torch.set_num_threads(1)
    print(json.dumps(run(a.seed, a.mode)))
