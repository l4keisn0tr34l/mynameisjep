"""Toy testbed: bouncing balls -> encoder -> latent predictor (det / diffusion / shortcut).
One codebase, flags select the baseline. See docs/00_request_and_plan.md.
Deviations from the cited papers are listed in docs/01_testbed_notes.md.
"""
import argparse, json, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

R = 24      # image size
NB = 2      # balls
D = 16      # latent dim
KMAX = 8    # shortcut max 1/d
dev = "cpu"


def sim(n, T, rng):
    pos = rng.uniform(0.15, 0.85, (n, NB, 2))
    ang = rng.uniform(0, 2 * np.pi, (n, NB))
    sp = rng.uniform(0.02, 0.05, (n, NB))
    vel = np.stack([np.cos(ang), np.sin(ang)], -1) * sp[..., None]
    P = np.zeros((n, T, NB, 2), np.float32)
    for t in range(T):
        P[:, t] = pos
        pos = pos + vel
        for ax in range(2):
            lo, hi = pos[..., ax] < 0.05, pos[..., ax] > 0.95
            vel[..., ax] = np.where(lo | hi, -vel[..., ax], vel[..., ax])
            pos[..., ax] = np.clip(pos[..., ax], 0.05, 0.95)
    return P


def render(P):
    g = (np.arange(R) + 0.5) / R
    gx, gy = np.meshgrid(g, g, indexing="xy")
    x = P[..., 0][..., None, None]; y = P[..., 1][..., None, None]
    img = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * 0.06 ** 2))
    return img.astype(np.float32)  # (n,T,NB,R,R)


class Enc(nn.Module):
    def __init__(s):
        super().__init__()
        s.c = nn.Sequential(nn.Conv2d(NB, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),
                            nn.Flatten(), nn.Linear(32 * (R // 4) ** 2, 128), nn.GELU(), nn.Linear(128, D))

    def forward(s, x):  # (...,NB,R,R)
        sh = x.shape[:-3]
        return s.c(x.reshape(-1, NB, R, R)).reshape(*sh, D)


def temb(t, n=16):
    f = torch.exp(torch.linspace(0, math.log(100), n // 2))
    a = t[..., None] * f * 2 * math.pi
    return torch.cat([a.sin(), a.cos()], -1)


class Pred(nn.Module):
    """x-predicting denoiser of next latent given 2 context latents; det mode ignores z_tau."""
    def __init__(s, h=256):
        super().__init__()
        s.n = nn.Sequential(nn.Linear(D + 2 * D + 32, h), nn.GELU(), nn.Linear(h, h), nn.GELU(),
                            nn.Linear(h, h), nn.GELU(), nn.Linear(h, D))

    def forward(s, zt, tau, d, c):
        return s.n(torch.cat([zt, c, temb(tau), temb(d)], -1))


def sample(P, c, mode, K=4):
    """c: (B,2D) context. returns next latent. tau=1 clean, 0 noise."""
    B = c.shape[0]
    if mode == "det":
        z = torch.zeros(B, D)
        return P(z, torch.zeros(B), torch.ones(B), c)
    z = torch.randn(B, D)
    d = 1.0 / K
    for i in range(K):
        tau = torch.full((B,), i * d)
        xh = P(z, tau, torch.full((B,), d if mode == "short" else 0.0), c)
        v = (xh - z) / (1 - tau[:, None]).clamp_min(1e-3)
        z = z + v * d
    return z


def noisy(z, a):  # a: noise fraction (B,1)
    return (1 - a) * z + a * torch.randn_like(z)


def varreg(z):
    z = z.reshape(-1, D)
    std = (z.var(0) + 1e-4).sqrt()
    v = F.relu(1 - std).mean()
    zc = z - z.mean(0)
    cov = (zc.T @ zc) / (z.shape[0] - 1)
    off = (cov ** 2).sum() - (torch.diag(cov) ** 2).sum()
    return v + 0.05 * off / D


def train(mode, cn_max, switch, steps, seed, bs=128):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    E, P = Enc(), Pred()
    opt = torch.optim.AdamW(list(E.parameters()) + list(P.parameters()), 1e-3, weight_decay=1e-4)
    for it in range(steps):
        Pfull = sim(bs, 40, rng); off = rng.integers(0, 37, bs)
        X = torch.from_numpy(render(np.stack([Pfull[i, o:o + 4] for i, o in enumerate(off)])))  # (B,4,NB,R,R)
        z = E(X)  # (B,4,D)
        tgt = z[:, 3].detach()
        z2 = z[:, 2]
        if switch > 0:
            with torch.no_grad():
                zp = sample(P, torch.cat([z[:, 0], z[:, 1]], -1).detach(), mode)
            m = (torch.rand(bs, 1) < switch).float()
            z2 = m * zp + (1 - m) * z2
        c1, c2 = z[:, 1], z2
        if cn_max > 0:
            a = torch.rand(bs, 1) * cn_max
            c1, c2 = noisy(c1, a), noisy(c2, a)
        c = torch.cat([c1, c2], -1)
        if mode == "det":
            loss = F.mse_loss(P(torch.zeros(bs, D), torch.zeros(bs), torch.ones(bs), c), tgt)
        else:
            lv = int(math.log2(KMAX))
            k = torch.randint(0, lv + 1, (bs,)) if mode == "short" else torch.full((bs,), lv)
            d = 2.0 ** (-k.float())
            dmin = (k == lv)
            ngrid = (1 / d).long()
            tau = (torch.rand(bs) * ngrid).floor() / ngrid
            z0 = torch.randn(bs, D)
            zt = (1 - tau[:, None]) * z0 + tau[:, None] * tgt
            xh = P(zt, tau, d if mode == "short" else torch.zeros(bs), c)
            w = (0.9 * tau + 0.1)[:, None]
            l_small = ((xh - tgt) ** 2)
            if mode == "short" and (~dmin).any():
                with torch.no_grad():
                    h = d / 2
                    x1 = P(zt, tau, h, c); b1 = (x1 - zt) / (1 - tau[:, None])
                    z_ = zt + b1 * h[:, None]; t2 = tau + h
                    x2 = P(z_, t2, h, c); b2 = (x2 - z_) / (1 - t2[:, None])
                    bt = (b1 + b2) / 2
                vh = (xh - zt) / (1 - tau[:, None])
                l_big = ((1 - tau[:, None]) ** 2) * (vh - bt) ** 2
                l = torch.where(dmin[:, None], l_small, l_big)
            else:
                l = l_small
            loss = (w * l).mean()
        loss = loss + 1.0 * varreg(z)
        opt.zero_grad(); loss.backward(); opt.step()
    return E, P


def eff_rank(Z):
    s = torch.linalg.svdvals(Z - Z.mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))


@torch.no_grad()
def evaluate(E, P, mode, cn_eval, seed=123, n=256, H=32, nsamp=2):
    rng = np.random.default_rng(seed)
    Ptr = sim(300, 40, rng); Xtr = torch.from_numpy(render(Ptr))
    ztr = E(Xtr).reshape(-1, D); ytr = torch.from_numpy(Ptr).reshape(-1, NB * 2)
    probe = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, NB * 2))
    po = torch.optim.Adam(probe.parameters(), 3e-3)
    with torch.enable_grad():
        for it_ in range(5000):
            for g in po.param_groups: g['lr'] = 3e-3 * (1 - it_ / 5000) + 1e-5
            i = torch.randint(0, len(ztr), (512,))
            l = F.mse_loss(probe(ztr[i]), ytr[i]); po.zero_grad(); l.backward(); po.step()
    Pt = sim(n, H + 2, rng); X = torch.from_numpy(render(Pt)); Z = E(X)  # (n,H+2,D)
    Y = torch.from_numpy(Pt).reshape(n, H + 2, -1)
    perr = lambda z, y: float(((probe(z) - y) ** 2).mean().sqrt())
    probe_real = perr(Z.reshape(-1, D), Y.reshape(-1, NB * 2))
    # teacher-forced one-step
    tf = []
    for t in range(1, H + 1):
        c = torch.cat([Z[:, t - 1], Z[:, t]], -1)
        if cn_eval > 0: c = noisy(c, torch.full((n, 1), cn_eval))
        tf.append(perr(sample(P, c, mode), Y[:, t + 1]))
    # free-running
    errs = {h: [] for h in (1, 2, 4, 8, 16, 32)}; rk = {}; sd = {}
    for _ in range(nsamp):
        a, b = Z[:, 0], Z[:, 1]; traj = []
        for k in range(1, H + 1):
            c = torch.cat([a, b], -1)
            if cn_eval > 0: c = noisy(c, torch.full((n, 1), cn_eval))
            nz = sample(P, c, mode); traj.append(nz); a, b = b, nz
            if k in errs: errs[k].append(perr(nz, Y[:, k + 1]))
        T = torch.stack(traj, 1)
        for k in (1, 8, 32): rk.setdefault(k, []).append(eff_rank(T[:, k - 1])); sd.setdefault(k, []).append(float(T[:, k - 1].std(0).mean()))
    base = float(((Y - Y.mean((0, 1))) ** 2).mean().sqrt())
    return dict(probe_real=probe_real, mean_baseline=base, tf_mean=float(np.mean(tf)),
                free={h: float(np.mean(v)) for h, v in errs.items()},
                eff_rank={k: float(np.mean(v)) for k, v in rk.items()}, real_rank=eff_rank(Z[:, 1]),
                lat_std={k: float(np.mean(v)) for k, v in sd.items()}, real_std=float(Z[:, 1].std(0).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="det"); ap.add_argument("--cn", type=float, default=0.0)
    ap.add_argument("--cn_eval", type=float, default=0.0); ap.add_argument("--switch", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="run")
    a = ap.parse_args(); torch.set_num_threads(4); t0 = time.time()
    E, P = train(a.mode, a.cn, a.switch, a.steps, a.seed)
    r = evaluate(E, P, a.mode, a.cn_eval); r.update(vars(a)); r["secs"] = time.time() - t0
    print(json.dumps(r))
