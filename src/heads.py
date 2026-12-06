"""Matched heads on frozen official-LeWM PushT latents (docs/codex/BRIEF23.md). usage:
  heads.py train {det|flow|detr|detc} --updates N [--init CKPT] --out NAME
  heads.py eval  --det A --flow B ...   (see main)"""
import argparse, glob, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]; POOL = Path.home() / "ext_repos/lewm_cache/pool"; CK = Path.home() / "ext_repos/lewm_cache/heads"; GATE = Path.home() / "ext_repos/lewm_cache/gate21"
sys.path.insert(0, str(Path.home() / "ext_repos/LeWorldModel"))
from module import ARPredictor, Embedder, MLP   # read-only external code, imported only for the architecture
dev = torch.device("cuda"); S = 5; D = 192
def load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / f"src/{name}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
class Data:
    """concatenated frames; window = rows r, r+5, r+10, r+15 in one episode; action blocks rows r+5k .. r+5k+4."""
    def __init__(self, split, _retry=False):
        man = json.loads((POOL / "manifest.json").read_text()); sp = {e["id"]: e["split"] for e in man["episodes"]}
        zs, acts, starts = [], [], []; off = 0
        for f in sorted(glob.glob(str(POOL / "chunk_*.npz"))):
            with np.load(f) as d:
                ep = d["episode"]; b = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1, len(ep)]
                for i in range(len(b) - 1):
                    if sp[int(ep[b[i]])] != split: continue
                    L = b[i + 1] - b[i]; zs.append(d["z"][b[i]:b[i + 1]]); acts.append(d["action_scaled"][b[i]:b[i + 1]]); starts.append((off, L)); off += L
        if not zs:
            assert split == "val" and not _retry, "empty split"
            print("WARNING: pool val episodes not encoded yet; SMOKE ONLY: val := train", flush=True); self.__init__("train", True); return
        self.Z = torch.as_tensor(np.concatenate(zs).astype(np.float32), device=dev); self.A = torch.as_tensor(np.concatenate(acts), device=dev)
        rows = [np.arange(o, o + L - 3 * S - 4) for o, L in starts if L - 3 * S - 4 > 0]   # need r+15 and actions up to r+14 -> L-15 > r; conservative
        self.rows = torch.as_tensor(np.concatenate(rows), device=dev)
        self.rows_long = torch.as_tensor(np.concatenate([np.arange(o, o + L - 8 * S - 4) for o, L in starts if L - 8 * S - 4 > 0]), device=dev)
    def batch(self, B, g=None):
        r = self.rows[torch.randint(len(self.rows), (B,), device=dev, generator=g)]
        fr = r[:, None] + S * torch.arange(4, device=dev); z = self.Z[fr]                          # (B,4,192)
        a = self.A[(r[:, None, None] + S * torch.arange(3, device=dev)[None, :, None] + torch.arange(S, device=dev)).reshape(B, 3, S)].reshape(B, 3, 2 * S)
        return z, a
def batch_long(self, B, g=None, T=8):
    r = self.rows_long[torch.randint(len(self.rows_long), (B,), device=dev, generator=g)]
    z = self.Z[r[:, None] + S * torch.arange(T, device=dev)]
    a = self.A[(r[:, None, None] + S * torch.arange(T - 1, device=dev)[None, :, None] + torch.arange(S, device=dev)).reshape(B, T - 1, S)].reshape(B, T - 1, 2 * S)
    return z, a
Data.batch_long = batch_long
class Det(nn.Module):
    def __init__(self):
        super().__init__()
        self.pred = ARPredictor(num_frames=3, input_dim=D, hidden_dim=D, output_dim=D, depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1)
        self.act = Embedder(input_dim=10, emb_dim=D); self.proj = MLP(input_dim=D, output_dim=D, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
    def forward(self, z, a):                       # z (B,T,192) T<=3 ; a (B,T,10) -> next-latent predictions (B,T,192)
        o = self.pred(z, self.act(a)); B, T, _ = o.shape
        return self.proj(o.reshape(B * T, D)).reshape(B, T, D)
class Flow(nn.Module):
    """x-prediction flow head on the residual of the NEXT latent; backbone = official predictor. Token p = z_p + W r~_p ; r~_p clean for p<2, noisy at p=2; cond = action_emb + tau_emb."""
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", scale)
        self.pred = ARPredictor(num_frames=3, input_dim=D, hidden_dim=D, output_dim=D, depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1)
        self.act = Embedder(input_dim=10, emb_dim=D); self.rin = nn.Linear(D, D); self.tau = nn.Sequential(nn.Linear(16, D), nn.SiLU(), nn.Linear(D, D))
        self.out = MLP(input_dim=D, output_dim=D, hidden_dim=2048, norm_fn=nn.LayerNorm)
    def temb(self, t):                              # t (B,3) in [0,1]
        f = torch.arange(8, device=t.device) ; ang = t[..., None] * (2 ** f) * np.pi
        return self.tau(torch.cat((ang.sin(), ang.cos()), -1))
    def forward(self, zc, a, rnoisy, tau):         # zc (B,3,192) context ; rnoisy (B,192) normalized noisy residual for position 2 ; tau (B,)
        r_clean = (zc[:, 1:] - zc[:, :-1]) / self.scale  # (B,2,192) residuals of positions 0,1
        rin = torch.cat((r_clean, rnoisy[:, None]), 1)
        t = torch.cat((torch.ones(len(tau), 2, device=tau.device), tau[:, None]), 1)
        o = self.pred(zc + self.rin(rin), self.act(a) + self.temb(t))
        return self.out(o[:, -1])                   # x-prediction of normalized residual at the last position
    @torch.no_grad()
    def sample(self, zc, a, K, noise):
        x = noise
        for i in range(K):
            tau = torch.full((len(x),), i / K, device=x.device); xh = self(zc, a, x, tau); x = x + (xh - x) / (K - i)
        return zc[:, -1] + x * self.scale
def residual_scale(data):
    z = data.Z; return (z[S:] - z[:-S]).std(0).clamp_min(1e-3)       # crude global per-dim std (cross-episode pairs rare)
def train(kind, updates, out, init=None, seed=0, lr=5e-5, K=5):
    torch.manual_seed(seed); g = torch.Generator(device=dev).manual_seed(seed + 1)
    tr, va = Data("train"), Data("val"); print("train rows", len(tr.rows), "val rows", len(va.rows), flush=True)
    if kind == "flow": scale = residual_scale(tr); model = Flow(scale).to(dev)
    else: model = Det().to(dev)
    if init: model.load_state_dict(torch.load(CK / init)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3); t0 = time.time(); best = 1e9
    def val_loss():
        model.eval(); L = []
        gv = torch.Generator(device=dev).manual_seed(123)
        with torch.no_grad():
            for _ in range(20):
                z, a = va.batch(256, gv)
                if kind == "flow":
                    r = (z[:, 3] - z[:, 2]) / model.scale; tau = torch.rand(256, device=dev, generator=gv); x = (1 - tau[:, None]) * torch.randn(256, D, device=dev, generator=gv) + tau[:, None] * r
                    L.append(((model(z[:, :3], a, x, tau) - r) ** 2).mean().item())
                else: L.append(((model(z[:, :3], a) - z[:, 1:]) ** 2).mean().item())
        model.train(); return float(np.mean(L))
    for it in range(updates):
        for gp in opt.param_groups: gp["lr"] = lr * 0.5 * (1 + np.cos(np.pi * it / updates))
        z, a = tr.batch(128, g)
        if kind == "flow":
            r = (z[:, 3] - z[:, 2]) / model.scale; tau = torch.rand(128, device=dev, generator=g); tau[:64] = tau[:64] ** 2
            x = (1 - tau[:, None]) * torch.randn(128, D, device=dev, generator=g) + tau[:, None] * r; loss = ((model(z[:, :3], a, x, tau) - r) ** 2).mean()
        elif kind in ("det", "detc"): loss = ((model(z[:, :3], a) - z[:, 1:]) ** 2).mean()
        elif kind == "detr":          # K-step recursive BPTT from the true 3-frame context; frames available: z0..z3 only -> need longer windows
            z, a = tr.batch_long(128, g, T=8); cur = z[:, :3]; terms = []
            for k in range(K):
                p = model(cur, a[:, k:k + 3])[:, -1]; terms.append(((p - z[:, 3 + k]) ** 2).mean()); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            loss = torch.stack(terms).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 1000 == 0 or it + 1 == updates:
            v = val_loss(); print(f"{kind} it {it+1} loss {loss.item():.4f} val {v:.4f} {time.time()-t0:.0f}s", flush=True)
            if v < best: best = v; torch.save({"model": model.state_dict(), "it": it + 1, "val": v, "kind": kind}, CK / f"{out}.pt")
    torch.save({"model": model.state_dict(), "it": updates, "val": best, "kind": kind, "last": True}, CK / f"{out}_last.pt")
if __name__ == "__main__" and sys.argv[1] == "train":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("kind"); ap.add_argument("--updates", type=int, default=30000); ap.add_argument("--out", default="det"); ap.add_argument("--init"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train": train(a.kind, a.updates, a.out, a.init, a.seed)

# ---------------------------------------------------------------- evaluation
HZ = (1, 2, 5, 8, 10, 15)
def load_model(name):
    ck = torch.load(CK / f"{name}.pt"); 
    if ck["kind"] == "flow":
        m = Flow(torch.ones(D)); m.load_state_dict(ck["model"])
    else:
        m = Det(); m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck
def test_set(all_windows=False):
    g21 = load("codex_gate21"); man = json.loads((GATE / "manifest.json").read_text()); ent = []
    for ep in man["episodes"]:
        if ep["split"] != "test": continue
        with np.load(GATE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as d: ent.append((ep, dict(d.items())))
    z, a, st, epi, _ = g21.contexts(ent, all_windows=all_windows); return torch.as_tensor(z, device=dev), torch.as_tensor(a, device=dev), epi
@torch.no_grad()
def rollout(m, z, a, K=None, M=1, key=0):
    """free-run 15 transitions. returns (N,M,15,192)."""
    N = len(z); H = 15; g = torch.Generator(device=dev).manual_seed(1000 + key)
    cur = z[:, None, :3].expand(N, M, 3, D).reshape(N * M, 3, D).clone(); out = []
    for t in range(H):
        ac = a[:, None, t:t + 3].expand(N, M, 3, 10).reshape(N * M, 3, 10)
        if isinstance(m, Flow): nxt = m.sample(cur, ac, K, torch.randn(N * M, D, device=dev, generator=g))
        else: nxt = m(cur, ac)[:, -1]
        out.append(nxt.reshape(N, M, D)); cur = torch.cat((cur[:, 1:], nxt[:, None]), 1)
    return torch.stack(out, 2)
def boot_skill(err_model, err_ref, epi, n=2000, seed=0):
    r = np.random.default_rng(seed); ids = np.unique(epi); mm = np.array([[err_model[epi == i].mean(), err_ref[epi == i].mean()] for i in ids]); out = []
    for _ in range(n):
        s = mm[r.integers(0, len(ids), len(ids))].mean(0); out.append(100 * (1 - s[0] / s[1]))
    return float(100 * (1 - mm[:, 0].mean() / mm[:, 1].mean())), [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
@torch.no_grad()
def evaluate(det_names, flow_name, Ks=(1, 2, 4, 8, 32), M=16, tag="eval"):
    z, a, epi = test_set(); N = len(z); tr = Data("train"); mu, var = tr.Z.mean(0), tr.Z.var(0)
    res = {"n_anchors": N}; truth = {h: z[:, 2 + h] for h in HZ}
    pers = {h: ((z[:, 2] - truth[h]) ** 2).mean(-1).cpu().numpy() for h in HZ}
    clim = {h: (((truth[h] - mu) ** 2 + var).mean(-1)).cpu().numpy() for h in HZ}
    def summarize(name, fc):                         # fc: (N,M,15,192)
        mean = fc.mean(1); r = {}
        for h in HZ:
            mse = ((mean[:, h - 1] - truth[h]) ** 2).mean(-1).cpu().numpy()
            r[h] = {"mse": float(mse.mean()), "skill_vs_persistence": boot_skill(mse, pers[h], epi), "skill_vs_climatology": boot_skill(mse, clim[h], epi)}
            if fc.shape[1] > 1:
                es = ((fc[:, :, h - 1] - truth[h][:, None]).norm(dim=-1).mean(1) - torch.cdist(fc[:, :, h - 1], fc[:, :, h - 1]).sum((1, 2)) / (2 * fc.shape[1] * (fc.shape[1] - 1))).cpu().numpy()
                r[h]["energy_score"] = float(es.mean()); r[h]["spread_rms"] = float(((fc[:, :, h - 1] - mean[:, h - 1][:, None]) ** 2).sum(-1).mean(1).sqrt().mean())
        res[name] = r; print(name, {h: (round(v["mse"], 4), round(v["skill_vs_persistence"][0], 1)) for h, v in r.items()}, flush=True)
    refs = {h: {"persistence_mse": float(pers[h].mean()), "climatology_mse": float(clim[h].mean())} for h in HZ}; res["refs"] = refs
    for nm in det_names:
        m, ck = load_model(nm); fc = rollout(m, z, a); summarize(nm, fc)
        tfm = torch.stack([m(z[:, t:t + 3], a[:, t:t + 3])[:, -1] for t in range(15)], 1); res[nm]["teacher_forced_mse"] = {h: float(((tfm[:, h - 1] - z[:, 2 + h]) ** 2).mean()) for h in HZ}
    if flow_name:
        m, ck = load_model(flow_name); sc = torch.load(CK / f"{flow_name}.pt")["model"]["scale"]; m.scale.copy_(sc)
        for K in Ks: summarize(f"{flow_name}_K{K}", rollout(m, z, a, K=K, M=M, key=7))
    (ROOT / f"results/heads_{tag}.json").write_text(json.dumps(res, indent=1)); return res
@torch.no_grad()
def aleatoric(det_name, flow_name, K=32, M=16):
    z, a, epi = test_set(all_windows=True); z = z[:, :4]; a = a[:, :3]; n = len(z)
    d, _ = load_model(det_name); f, ck = load_model(flow_name); f.scale.copy_(torch.load(CK / f"{flow_name}.pt")["model"]["scale"])
    ed = (d(z[:, :3], a)[:, -1] - z[:, 3]); det_rmse = float(ed.pow(2).sum(-1).mean().sqrt())
    def ens(acts, key):
        g = torch.Generator(device=dev).manual_seed(key); zc = z[:, None, :3].expand(n, M, 3, D).reshape(n * M, 3, D); ac = acts[:, None].expand(n, M, 3, 10).reshape(n * M, 3, 10)
        return f.sample(zc, ac, K, torch.randn(n * M, D, device=dev, generator=g)).reshape(n, M, D)
    x = ens(a, 5); mean = x.mean(1); spread = ((x - mean[:, None]) ** 2).sum(-1).sum(1).div(M - 1).sqrt(); em = (mean - z[:, 3]).norm(dim=-1)
    sh = ens(a[torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev)], 5); sh_spread = ((sh - sh.mean(1)[:, None]) ** 2).sum(-1).sum(1).div(M - 1).sqrt()
    r = {"n_windows": n, "det_rmse": det_rmse, "flow_mean_rmse": float(em.pow(2).mean().sqrt()), "flow_spread_rms": float(spread.pow(2).mean().sqrt()), "R_spread_over_det_rmse": float(spread.pow(2).mean().sqrt() / det_rmse),
         "spread_error_ratio": float(spread.pow(2).mean().sqrt() / em.pow(2).mean().sqrt()), "shuffled_action_spread_rms": float(sh_spread.pow(2).mean().sqrt())}
    a_, b_ = np.argsort(np.argsort(spread.cpu().numpy())), np.argsort(np.argsort(em.cpu().numpy())); r["spearman_spread_error"] = float(np.corrcoef(a_, b_)[0, 1])
    print("ALEATORIC", r); (ROOT / "results/heads_aleatoric.json").write_text(json.dumps(r, indent=1)); return r
if __name__ == "__main__" and sys.argv[1] in ("eval", "aleatoric"):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--det", nargs="*", default=[]); ap.add_argument("--flow"); ap.add_argument("--tag", default="eval")
    a = ap.parse_args()
    if a.cmd == "eval": evaluate(a.det, a.flow, tag=a.tag)
    else: aleatoric(a.det[0], a.flow)
