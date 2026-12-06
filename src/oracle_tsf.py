"""Oracle-latent TSF: exact positions, horizon-conditioned predictor f(x_{t-s}, x_t; s, Delta)->x_{t+Delta}, direct targets only.
Chained rollout: first jump with ctx spacing 1 (frames 0,1), then spacing=Delta. Compares to stride-1 oracle (results/oracle_summary.txt)."""
import sys, json, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, 'src')
from testbed import sim
STR = [1, 2, 4, 8]
def run(seed, steps, H=32, n=512, bs=256):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    P = nn.Sequential(nn.Linear(10, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 4))
    opt = torch.optim.AdamW(P.parameters(), 1e-3, weight_decay=1e-4); T = 48; ar = np.arange(bs)
    def f(a, b, s, d):
        B = a.shape[0]; sv = torch.full((B, 1), float(s) / 8); dv = torch.full((B, 1), float(d) / 8)
        return P(torch.cat([a, b, sv, dv], -1))
    for it in range(steps):
        for g in opt.param_groups: g['lr'] = 1e-3 * (1 - it / steps) + 1e-5
        s = rng.choice(STR, bs); d = rng.choice(STR, bs); t = rng.integers(s, T - d)
        S = torch.from_numpy(sim(bs, T, rng)).reshape(bs, T, 4)
        a, b, c = S[ar, t - s], S[ar, t], S[ar, t + d]
        sv = torch.from_numpy(s / 8.0).float()[:, None]; dv = torch.from_numpy(d / 8.0).float()[:, None]
        loss = F.mse_loss(P(torch.cat([a, b, sv, dv], -1)), c); opt.zero_grad(); loss.backward(); opt.step()
    out = {}
    with torch.no_grad():
        r2 = np.random.default_rng(seed + 1000); S = torch.from_numpy(sim(n, H + 2, r2)).reshape(n, H + 2, 4)
        for jump in (1, 2, 4, 8):
            prev, cur, sp, t = S[:, 0], S[:, 1], 1, 1; err = {}; calls = 0
            while t + jump <= H + 1:
                nz = f(prev, cur, sp, jump); calls += 1; t += jump; err[t - 1] = float(((nz - S[:, t]) ** 2).mean().sqrt())
                prev, cur, sp = cur, nz, jump
            out[jump] = dict(err={k: v for k, v in err.items() if k in (8, 16, 24, 32)}, calls=calls)
    return dict(seed=seed, steps=steps, res=out)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int); ap.add_argument("--steps", type=int, default=8000); a = ap.parse_args()
    torch.set_num_threads(1); print(json.dumps(run(a.seed, a.steps)))
