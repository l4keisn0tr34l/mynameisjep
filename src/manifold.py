"""Test: does free-run drift = departure from the data-latent manifold? Measure kNN distance of rollout latents to a bank of real latents,
then intervene each step with (b) oracle kNN snap, (c) learned latent denoising autoencoder (DAE) projection. Uses det or diff predictor."""
import sys, json, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, 'src')
from testbed import *

def knn(z, bank, k=1):
    d = torch.cdist(z, bank); v, i = d.topk(k, largest=False); return v, i

def fit_probe(E, rng):
    Ptr = sim(300, 40, rng); ztr = E(torch.from_numpy(render(Ptr))).reshape(-1, D).detach(); ytr = torch.from_numpy(Ptr).reshape(-1, NB * 2)
    pr = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, NB * 2)); po = torch.optim.Adam(pr.parameters(), 3e-3)
    for it in range(5000):
        for g in po.param_groups: g['lr'] = 3e-3 * (1 - it / 5000) + 1e-5
        i = torch.randint(0, len(ztr), (512,)); l = F.mse_loss(pr(ztr[i]), ytr[i]); po.zero_grad(); l.backward(); po.step()
    return pr

def train_dae(bank, steps=3000):
    g = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, D)); o = torch.optim.Adam(g.parameters(), 1e-3)
    sd = bank.std(0)
    for _ in range(steps):
        z = bank[torch.randint(0, len(bank), (512,))]; s = torch.rand(512, 1) * 0.6
        zn = z + s * sd * torch.randn_like(z)
        l = F.mse_loss(g(zn), z); o.zero_grad(); l.backward(); o.step()
    return g

@torch.no_grad()
def run(mode, seed, H=32, n=256):
    torch.manual_seed(seed); rng = np.random.default_rng(seed + 1000)
    with torch.enable_grad():
        E, P = train(mode, 0.0, 0.0, 3000, seed)
        probe = fit_probe(E, rng)
    bank = E(torch.from_numpy(render(sim(1000, 40, rng)))).reshape(-1, D)
    bank = bank.detach()
    with torch.enable_grad(): dae = train_dae(bank)
    Pt = sim(n, H + 2, rng); Z = E(torch.from_numpy(render(Pt))); Y = torch.from_numpy(Pt).reshape(n, H + 2, -1)
    ref = float(knn(Z[:, 5:].reshape(-1, D), bank)[0].mean())  # real held-out latents: reference distance (same trajectories distribution)
    out = {"ref_knn_real": ref, "seed": seed, "mode": mode}
    for name in ("none", "knn_snap", "dae", "dae_half"):
        a, b = Z[:, 0], Z[:, 1]; err = {}; dist = {}
        for k in range(1, H + 1):
            nz = sample(P, torch.cat([a, b], -1), mode)
            if name == "knn_snap": nz = bank[knn(nz, bank, 5)[1]].mean(1)
            elif name == "dae": nz = dae(nz)
            elif name == "dae_half": nz = 0.5 * nz + 0.5 * dae(nz)
            a, b = b, nz
            if k in (1, 4, 8, 16, 24, 32):
                err[k] = float(((probe(nz) - Y[:, k + 1]) ** 2).mean().sqrt()); dist[k] = float(knn(nz, bank)[0].mean())
        out[name] = {"err": err, "knn_dist": dist}
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="det"); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); torch.set_num_threads(2); print(json.dumps(run(a.mode, a.seed)))
