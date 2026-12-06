"""Temporal Shortcut Forcing (TSF) hypothesis test: horizon-conditioned latent predictor f(z_{t-s}, z_t; s, Delta) -> z_{t+Delta}
trained on direct (sg-encoder) targets + semigroup self-consistency f(.;2D) ~ f(f(.;D);D).  Inference: coarse jumps with large Delta
(fewer sequential steps => fewer compounding Jacobian products).  Reuses Enc/Pred/varreg/eff_rank from testbed.py.
"""
import argparse, json, time
import numpy as np, torch, torch.nn.functional as F
from testbed import *

STR = [1, 2, 4, 8]

def train_tsf(steps, cons, seed, bs=128, maxd=8):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    E, P = Enc(), Pred()
    opt = torch.optim.AdamW(list(E.parameters()) + list(P.parameters()), 1e-3, weight_decay=1e-4)
    T = 40; ar = np.arange(bs)
    f = lambda a, b, s, d: P(torch.zeros(a.shape[0], D), torch.as_tensor(s, dtype=torch.float32).expand(a.shape[0]) / 8,
                             torch.as_tensor(d, dtype=torch.float32).expand(a.shape[0]) / 8, torch.cat([a, b], -1))
    for it in range(steps):
        s = rng.choice(STR[:int(np.log2(maxd)) + 1], bs); d = rng.choice(STR[:int(np.log2(maxd)) + 1], bs)
        t = rng.integers(s, T - d)  # t-s>=0, t+d<=T-1
        Pf = sim(bs, T, rng)
        idx = lambda o: render(Pf[ar, o][:, None])[:, 0]
        X = torch.from_numpy(np.stack([idx(t - s), idx(t), idx(t + d)], 1))
        z = E(X)
        loss = F.mse_loss(f(z[:, 0], z[:, 1], s, d), z[:, 2].detach())
        if cons > 0:  # semigroup bootstrap for Delta in {1,2,4}
            ok = d <= maxd // 2
            if ok.any():
                with torch.no_grad():
                    a = f(z[:, 0], z[:, 1], s, d)                    # z_{t+d}
                    b = f(z[:, 1], a, d, d)                          # z_{t+2d}
                loss = loss + cons * F.mse_loss(f(z[:, 0], z[:, 1], s, 2 * d)[torch.as_tensor(ok)], b[torch.as_tensor(ok)])
        loss = loss + varreg(z)
        opt.zero_grad(); loss.backward(); opt.step()
    return E, P, f


@torch.no_grad()
def eval_tsf(E, P, f, jump, seed=123, n=256, H=32):
    rng = np.random.default_rng(seed)
    Ptr = sim(300, 40, rng); Xtr = torch.from_numpy(render(Ptr))
    ztr = E(Xtr).reshape(-1, D); ytr = torch.from_numpy(Ptr).reshape(-1, NB * 2)
    probe = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, NB * 2)); po = torch.optim.Adam(probe.parameters(), 3e-3)
    with torch.enable_grad():
        for it_ in range(5000):
            for g in po.param_groups: g['lr'] = 3e-3 * (1 - it_ / 5000) + 1e-5
            i = torch.randint(0, len(ztr), (512,)); l = F.mse_loss(probe(ztr[i]), ytr[i]); po.zero_grad(); l.backward(); po.step()
    Pt = sim(n, H + 2, rng); Z = E(torch.from_numpy(render(Pt))); Y = torch.from_numpy(Pt).reshape(n, H + 2, -1)
    perr = lambda z, y: float(((probe(z) - y) ** 2).mean().sqrt())
    out = {"probe_real": perr(Z.reshape(-1, D), Y.reshape(-1, NB * 2))}
    # hierarchical rollout with stride `jump`: first jump uses context spacing 1 (frames 0,1), then spacing=jump
    fr = {1: Z[:, 0], 2: Z[:, 1]}
    prev, cur, sp, tcur = Z[:, 0], Z[:, 1], 1, 1
    free = {}; calls = 0
    while tcur + jump <= H + 1:
        nz = f(prev, cur, sp, jump); calls += 1
        tnew = tcur + jump
        free[tnew - 1] = perr(nz, Y[:, tnew])
        # context for next: previous anchor at spacing jump -> (cur, nz) if sp==jump else (Z[:,1]=cur, nz) spacing jump
        prev, cur, sp, tcur = cur, nz, jump, tnew
        if prev is not None and tcur - 1 != 1 and sp != jump: pass
    out["free"] = free; out["calls"] = calls
    ex = [t for t in free]; out["tf_note"] = "TF not defined for hierarchical rollout; compare free[h] with baselines at h=8,16,24,32"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cons", type=float, default=1.0); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--maxd", type=int, default=8)
    ap.add_argument("--jump", type=int, default=8); ap.add_argument("--name", default="tsf")
    a = ap.parse_args(); torch.set_num_threads(2); t0 = time.time()
    E, P, f = train_tsf(a.steps, a.cons, a.seed, maxd=a.maxd)
    r = {str(j): eval_tsf(E, P, f, j) for j in (8, 4, 2)}; r.update(vars(a)); r["secs"] = time.time() - t0
    print(json.dumps(r))
