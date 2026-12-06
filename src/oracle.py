"""Oracle-latent decomposition: latent = exact ball positions (no encoder). Predictor MLP, L=2 context, one-step MSE.
Isolates predictor/exposure error from encoder precision. ctx_noise: Gaussian noise (position units) on context at train time."""
import sys, json, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, 'src')
from testbed import sim, NB

def run(seed, steps, ctx_noise, wide, param='direct', proj='none', H=32, n=512, bs=256):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    h = 256 if not wide else 512
    P = nn.Sequential(nn.Linear(8, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 4))
    opt = torch.optim.AdamW(P.parameters(), 1e-3, weight_decay=1e-4)
    def pred(c):  # c (B,2,4)
        o = P(c.flatten(1))
        if param == 'first': return c[:, 1] + o
        if param == 'second': return 2 * c[:, 1] - c[:, 0] + o
        return o
    T = 48
    for it in range(steps):
        for g in opt.param_groups: g['lr'] = 1e-3 * (1 - it / steps) + 1e-5
        S = torch.from_numpy(sim(bs, T, rng)).reshape(bs, T, 4); o = rng.integers(0, T - 2, bs)
        w = torch.stack([S[i, o[i]:o[i] + 3] for i in range(bs)])
        c = w[:, :2]
        if ctx_noise > 0: c = c + ctx_noise * torch.randn_like(c)
        loss = F.mse_loss(pred(c), w[:, 2]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        r2 = np.random.default_rng(seed + 1000); S = torch.from_numpy(sim(n, H + 2, r2)).reshape(n, H + 2, 4)
        tf = float(np.mean([((pred(S[:, t - 2:t]) - S[:, t]) ** 2).mean().sqrt() for t in range(2, H + 2)]))
        def project(c, nz):  # enforce conserved per-ball speed (oracle invariant)
            if proj == 'none': return nz
            v0 = (c[:, 1] - c[:, 0]).reshape(-1, NB, 2); v1 = (nz - c[:, 1]).reshape(-1, NB, 2)
            v1 = v1 / v1.norm(dim=-1, keepdim=True).clamp_min(1e-8) * v0.norm(dim=-1, keepdim=True)
            return c[:, 1] + v1.reshape(-1, 4)
        buf = S[:, :2]; free = {}; split = {}
        acc = (S[:, 2:] - 2 * S[:, 1:-1] + S[:, :-2]).abs().amax(-1)  # (n,H) nonzero where bounce
        for k in range(1, H + 1):
            nz = project(buf, pred(buf)); buf = torch.cat([buf[:, 1:], nz[:, None]], 1)
            if k in (1, 4, 8, 16, 24, 32):
                free[k] = float(((nz - S[:, k + 1]) ** 2).mean().sqrt())
                bnc = (acc[:, :k] > 1e-5).any(1); e2 = ((nz - S[:, k + 1]) ** 2).mean(-1)
                split[k] = dict(frac_bounce=float(bnc.float().mean()), err_nobounce=float(e2[~bnc].mean().sqrt()) if (~bnc).any() else None,
                                err_bounce=float(e2[bnc].mean().sqrt()) if bnc.any() else None)
        # decorrelated reference: independent uniform positions
        ref = float(((S[:, 5] - S[torch.randperm(n), 5]) ** 2).mean().sqrt())
    return dict(seed=seed, steps=steps, ctx_noise=ctx_noise, wide=wide, param=param, proj=proj, tf=tf, free=free, split=split, decorrelated_ref=ref)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int); ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--ctx_noise", type=float, default=0.0); ap.add_argument("--wide", type=int, default=0); ap.add_argument("--param", default="direct"); ap.add_argument("--proj", default="none"); a = ap.parse_args()
    torch.set_num_threads(1); print(json.dumps(run(a.seed, a.steps, a.ctx_noise, a.wide, a.param, a.proj)))
