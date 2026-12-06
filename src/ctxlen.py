"""Velocity-SNR hypothesis: with context L=2 the latent pair can't resolve velocity (probe floor ~0.046 > per-step motion ~0.035).
Test deterministic predictor with context length L in {2,4,8}. Everything else as testbed.py (det mode)."""
import sys, json, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, 'src')
from testbed import Enc, sim, render, varreg, D, NB, R, eff_rank

class PredL(nn.Module):
    def __init__(s, L, h=256):
        super().__init__(); s.n = nn.Sequential(nn.Linear(D * L, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, D))
    def forward(s, c): return s.n(c.flatten(1))

def run(L, seed, steps=3000, bs=128, H=32, n=256):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    E, P = Enc(), PredL(L); opt = torch.optim.AdamW(list(E.parameters()) + list(P.parameters()), 1e-3, weight_decay=1e-4)
    T = 48
    for it in range(steps):
        Pf = sim(bs, T, rng); off = rng.integers(0, T - L, bs)
        X = torch.from_numpy(render(np.stack([Pf[i, o:o + L + 1] for i, o in enumerate(off)]))); z = E(X)
        loss = F.mse_loss(P(z[:, :L]), z[:, L].detach()) + varreg(z)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        r2 = np.random.default_rng(seed + 1000); Ptr = sim(300, 40, r2); ztr = E(torch.from_numpy(render(Ptr))).reshape(-1, D); ytr = torch.from_numpy(Ptr).reshape(-1, NB * 2)
    probe = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, NB * 2)); po = torch.optim.Adam(probe.parameters(), 3e-3)
    for it in range(5000):
        for g in po.param_groups: g['lr'] = 3e-3 * (1 - it / 5000) + 1e-5
        i = torch.randint(0, len(ztr), (512,)); l = F.mse_loss(probe(ztr[i]), ytr[i]); po.zero_grad(); l.backward(); po.step()
    with torch.no_grad():
        Pt = sim(n, H + L, r2); Z = E(torch.from_numpy(render(Pt))); Y = torch.from_numpy(Pt).reshape(n, H + L, -1)
        pe = lambda z, y: float(((probe(z) - y) ** 2).mean().sqrt())
        probe_real = pe(Z.reshape(-1, D), Y.reshape(-1, NB * 2))
        tf = np.mean([pe(P(Z[:, t - L:t]), Y[:, t]) for t in range(L, H + L)])
        buf = Z[:, :L]; free = {}
        for k in range(1, H + 1):
            nz = P(buf); buf = torch.cat([buf[:, 1:], nz[:, None]], 1)
            if k in (1, 4, 8, 16, 32): free[k] = pe(nz, Y[:, L - 1 + k])   # step k predicts frame (L-1)+k
    return dict(L=L, seed=seed, probe_real=probe_real, tf=float(tf), free=free)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--L", type=int); ap.add_argument("--seed", type=int); ap.add_argument("--steps", type=int, default=3000); a = ap.parse_args()
    torch.set_num_threads(1); print(json.dumps(run(a.L, a.seed, steps=a.steps)))
