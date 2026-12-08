"""R3 (docs/11): intervention test of the state-relevant-subspace lead. Arms (all init = official predictor weights, K=5 recursion, same seed/steps/lr):
 a: latent MSE ; b: latent MSE + ||probeA_blockxy(p) - probeA_blockxy(z_true)||^2 (match true latent in probe-relevant directions) ; c: latent MSE + || J_A(z_true)(p - z_true) ||^2 (first-order version of b).
usage: venv_gpu/bin/python -I -B -u src/r3_train.py {a|b|c} [--updates 10000]   -> ~/ext_repos/lewm_cache/heads/r3{arm}_last.pt ; probe A is cached at heads/r3_probeA.pt"""
import sys, glob, json, time, importlib.util
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
I = load("idm_check"); HD = I.HD; T = I.T; dev = torch.device("cuda"); S = 5; LAM = 10.0; K = 5; Tw = 8
CK = HD.CK; PA = CK / "r3_probeA.pt"

def official_det():
    off, _ = T.load("codex_gate20").load_model(); off.to(dev).eval(); d = HD.Det().to(dev); m = {}
    for k, v in off.state_dict().items():
        for a, b in (("predictor.", "pred."), ("action_encoder.", "act."), ("pred_proj.", "proj.")):
            if k.startswith(a): m[b + k[len(a):]] = v
    d.load_state_dict(m, strict=True); return d

def halves():
    """train-split episodes split by rank parity: half 0 -> probe A (used in arms b,c); half 1 (+ pool val) -> independent readout E (r3_score)."""
    X, Y, es = T.pool_arrays("train"); ue = np.unique(es); h0 = set(ue[0::2]); m = np.array([e in h0 for e in es]); return (X[m], Y[m]), (X[~m], Y[~m], es[~m])

def probe_A():
    """frozen probe A on block xy (/100), same architecture/recipe as idm_check.probe but trained on train-half 0 only. cached."""
    net = torch.nn.Sequential(torch.nn.Linear(192, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 6)).to(dev)
    if PA.exists():
        ck = torch.load(PA, map_location=dev); net.load_state_dict(ck["net"]); return net.eval(), ck["mu"].to(dev), ck["sd"].to(dev)
    (Xtr, Ytr), _ = halves(); Xv, Yv, _ = T.pool_arrays("val"); torch.manual_seed(0)
    targ = lambda s: np.concatenate([s[:, :4] / 100.0, np.sin(s[:, 4:5]), np.cos(s[:, 4:5])], 1).astype(np.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; f = lambda x: torch.as_tensor((x - mu) / sd, device=dev, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); X, Y, XV, YV = f(Xtr), torch.as_tensor(targ(Ytr), device=dev), f(Xv), torch.as_tensor(targ(Yv), device=dev); best, bs = 1e9, None
    for ep in range(60):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]; l = ((net(X[j]) - Y[j]) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad(): v = ((net(XV) - YV) ** 2).mean().item()
        if v < best: best, bs = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(bs); mu_t, sd_t = torch.as_tensor(mu, dtype=torch.float32), torch.as_tensor(sd, dtype=torch.float32)
    torch.save({"net": net.state_dict(), "mu": mu_t, "sd": sd_t}, PA); return net.eval(), mu_t.to(dev), sd_t.to(dev)

def states(split):
    man = json.loads((HD.POOL / "manifest.json").read_text()); sp = {e["id"]: e["split"] for e in man["episodes"]}; ss = []
    for f in sorted(glob.glob(str(HD.POOL / "chunk_*.npz"))):
        with np.load(f) as d:
            ep = d["episode"]; b = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1, len(ep)]
            for i in range(len(b) - 1):
                if sp[int(ep[b[i]])] == split: ss.append(d["state"][b[i]:b[i + 1], :5])
    return torch.as_tensor(np.concatenate(ss).astype(np.float32), device=dev)

def train(arm, updates=10000, seed=0, lr=5e-5):
    torch.manual_seed(seed); g = torch.Generator(device=dev).manual_seed(seed + 1)
    tr, va = HD.Data("train"), HD.Data("val"); St = states("train"); assert len(St) == len(tr.Z), (len(St), len(tr.Z))
    model = official_det(); model.train(); net, mu, sd = probe_A()
    for p in net.parameters(): p.requires_grad_(False)
    blk = lambda z: net((z - mu) / sd)[:, 2:4]            # block xy / 100
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3); t0 = time.time(); best = 1e9
    def val():
        model.eval(); L = []; gv = torch.Generator(device=dev).manual_seed(123)
        with torch.no_grad():
            for _ in range(20):
                z, a = va.batch_long(256, gv, T=Tw); cur = z[:, :3]; t = []
                for k in range(K):
                    p = model(cur, a[:, k:k + 3])[:, -1]; t.append(((p - z[:, 3 + k]) ** 2).mean().item()); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
                L.append(np.mean(t))
        model.train(); return float(np.mean(L))
    rows = tr.rows_long
    for it in range(updates):
        for gp in opt.param_groups: gp["lr"] = lr * 0.5 * (1 + np.cos(np.pi * it / updates))
        r = rows[torch.randint(len(rows), (128,), device=dev, generator=g)]
        z = tr.Z[r[:, None] + S * torch.arange(Tw, device=dev)]
        a = tr.A[(r[:, None, None] + S * torch.arange(Tw - 1, device=dev)[None, :, None] + torch.arange(S, device=dev)).reshape(128, Tw - 1, S)].reshape(128, Tw - 1, 2 * S)
        sb = St[r[:, None] + S * torch.arange(Tw, device=dev), 2:4] / 100.0
        cur = z[:, :3]; lat, aux = [], []
        for k in range(K):
            p = model(cur, a[:, k:k + 3])[:, -1]; zt_ = z[:, 3 + k]; lat.append(((p - zt_) ** 2).mean())
            if arm == "b": aux.append(((blk(p) - blk(zt_).detach()) ** 2).sum(1).mean())   # amendment 1: target = probe A on the TRUE LATENT (not the true state)
            if arm == "c":
                zz = zt_.detach().clone().requires_grad_(True); o = blk(zz); Jr = torch.stack([torch.autograd.grad(o[:, j].sum(), zz, retain_graph=True)[0] for j in range(2)], 1)
                aux.append((torch.einsum("bkd,bd->bk", Jr, p - zt_) ** 2).sum(1).mean())
            cur = torch.cat((cur[:, 1:], p[:, None]), 1)
        loss = torch.stack(lat).mean() + (LAM * torch.stack(aux).mean() if aux else 0.0)
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 1000 == 0 or it + 1 == updates:
            v = val(); print(f"r3{arm} it {it+1} loss {loss.item():.4f} lat_val {v:.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "it": updates, "kind": "det", "arm": arm, "last": True}, CK / f"r3{arm}_last.pt")
if __name__ == "__main__":
    arm = sys.argv[1]; u = int(sys.argv[sys.argv.index("--updates") + 1]) if "--updates" in sys.argv else 10000; train(arm, u)
