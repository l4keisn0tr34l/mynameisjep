"""Matched heads on frozen official-LeWM PushT latents (docs/codex/BRIEF23.md). usage:
  heads.py train {det|flow|detr|detc} --updates N [--init CKPT] --out NAME
  heads.py eval  --det A --flow B ...   (see main)"""
import argparse, glob, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]; POOL = Path.home() / "ext_repos/lewm_cache/pool"; CK = Path.home() / "ext_repos/lewm_cache/heads"; GATE = Path.home() / "ext_repos/lewm_cache/gate21"
sys.path.insert(0, str(Path.home() / "ext_repos/LeWorldModel"))
from module import ARPredictor, Embedder, MLP   # read-only external code, imported only for the architecture
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); S = 5; D = 192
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
        self.spans = starts; self.Z = torch.as_tensor(np.concatenate(zs).astype(np.float32), device=dev); self.A = torch.as_tensor(np.concatenate(acts), device=dev)
        rows = [np.arange(o, o + L - 3 * S) for o, L in starts if L - 3 * S > 0]   # need r+15 and actions up to r+14 -> L-15 > r; conservative
        self.rows = torch.as_tensor(np.concatenate(rows), device=dev)
        self.rows_long = torch.as_tensor(np.concatenate([np.arange(o, o + L - 7 * S) for o, L in starts if L - 7 * S > 0]), device=dev)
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
def batch_longT(self, B, g=None, T=18):
    cache = self.__dict__.setdefault("_rows_T", {})
    if T not in cache:
        cache[T] = torch.as_tensor(np.concatenate([np.arange(o, o + L - (T - 1) * S - (S - 1)) for o, L in self.spans if L - (T - 1) * S - (S - 1) > 0]), device=dev)
    rows = cache[T]; r = rows[torch.randint(len(rows), (B,), device=dev, generator=g)]
    z = self.Z[r[:, None] + S * torch.arange(T, device=dev)]
    a = self.A[(r[:, None, None] + S * torch.arange(T - 1, device=dev)[None, :, None] + torch.arange(S, device=dev)).reshape(B, T - 1, S)].reshape(B, T - 1, 2 * S)
    return z, a
Data.batch_longT = batch_longT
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
        self.out = MLP(input_dim=D, output_dim=D, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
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
class DetRes(Flow):
    """deterministic control with the Flow architecture: noisy-residual input zeroed, tau=0, MSE on normalized residual."""
    def forward(self, zc, a, rnoisy=None, tau=None):
        B = len(zc); return super().forward(zc, a, torch.zeros(B, D, device=zc.device), torch.zeros(B, device=zc.device))
    @torch.no_grad()
    def sample(self, zc, ac, K=None, noise=None):
        return zc[:, -1] + self(zc, ac) * self.scale
def residual_scale(data):
    z = data.Z; d = torch.cat([z[o + S:o + L] - z[o:o + L - S] for o, L in data.spans]); return d.std(0).clamp_min(1e-3)   # within-episode 5-step differences only (audit fix #1)
def train(kind, updates, out, init=None, seed=0, lr=5e-5, K=5):
    torch.manual_seed(seed); g = torch.Generator(device=dev).manual_seed(seed + 1)
    tr, va = Data("train"), Data("val"); print("train rows", len(tr.rows), "val rows", len(va.rows), flush=True)
    if kind in ("flow", "detres"): scale = residual_scale(tr); model = (Flow if kind == "flow" else DetRes)(scale).to(dev)
    else: model = Det().to(dev)
    if init: model.load_state_dict(torch.load(CK / init)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3); t0 = time.time(); best = 1e9
    def val_loss():
        model.eval(); L = []
        gv = torch.Generator(device=dev).manual_seed(123)
        with torch.no_grad():
            for _ in range(20):
                z, a = va.batch(256, gv)
                if kind == "detres":
                    r = (z[:, 3] - z[:, 2]) / model.scale; L.append(((model(z[:, :3], a) - r) ** 2).mean().item())
                elif kind == "flow":
                    r = (z[:, 3] - z[:, 2]) / model.scale; tau = torch.rand(256, device=dev, generator=gv); x = (1 - tau[:, None]) * torch.randn(256, D, device=dev, generator=gv) + tau[:, None] * r
                    L.append(((model(z[:, :3], a, x, tau) - r) ** 2).mean().item())
                else: L.append(((model(z[:, :3], a) - z[:, 1:]) ** 2).mean().item())
        model.train(); return float(np.mean(L))
    for it in range(updates):
        for gp in opt.param_groups: gp["lr"] = lr * 0.5 * (1 + np.cos(np.pi * it / updates))
        z, a = tr.batch(128, g)
        if kind == "detres":
            r = (z[:, 3] - z[:, 2]) / model.scale; loss = ((model(z[:, :3], a) - r) ** 2).mean()
        elif kind == "flow":
            r = (z[:, 3] - z[:, 2]) / model.scale; tau = torch.rand(128, device=dev, generator=g); tau[:64] = tau[:64] ** 2
            x = (1 - tau[:, None]) * torch.randn(128, D, device=dev, generator=g) + tau[:, None] * r; loss = ((model(z[:, :3], a, x, tau) - r) ** 2).mean()
        elif kind in ("det", "detc"): loss = ((model(z[:, :3], a) - z[:, 1:]) ** 2).mean()
        elif kind == "detr":          # K-step recursive BPTT from the true 3-frame context; frames available: z0..z3 only -> need longer windows
            z, a = tr.batch_long(128, g, T=8); cur = z[:, :3]; terms = []
            for k in range(K):
                p = model(cur, a[:, k:k + 3])[:, -1]; terms.append(((p - z[:, 3 + k]) ** 2).mean()); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            loss = torch.stack(terms).mean()
        elif kind == "detr15":        # R2 (docs/11): 15-step recursive BPTT from the true 3-frame context, true targets at every step
            z, a = tr.batch_longT(128, g, T=18); cur = z[:, :3]; terms = []
            if it == 0: print("detr15 windows", len(tr._rows_T[18]), "episodes-spans", len(tr.spans), flush=True)
            for k in range(15):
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

# ---------------------------------------------------------------- evaluation (rewritten after docs/codex/audit_heads.md)
HZ = (1, 2, 5, 8, 10, 15); NB = 2000
def load_model(name):
    ck = torch.load(CK / f"{name}.pt", map_location=dev)
    if ck["kind"] in ("flow", "detres"):
        m = (Flow if ck["kind"] == "flow" else DetRes)(ck["model"]["scale"].cpu())
    else:
        m = Det()
    m.load_state_dict(ck["model"]); return m.to(dev).eval(), ck
def test_set(all_windows=False):
    g21 = load("codex_gate21"); man = json.loads((GATE / "manifest.json").read_text()); ent = []
    for ep in man["episodes"]:
        if ep["split"] != "test": continue
        with np.load(GATE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as d: ent.append((ep, dict(d.items())))
    z, a, st, epi, _ = g21.contexts(ent, all_windows=all_windows); return torch.as_tensor(z, device=dev), torch.as_tensor(a, device=dev), epi
def ranks(x):
    x = np.asarray(x); u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True); cs = np.cumsum(cnt) - (cnt - 1) / 2; return cs[inv]
def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0: return None
    return float(np.corrcoef(ra, rb)[0, 1])
def climatology_refs():
    r = json.loads((ROOT / "results/gate21.json").read_text())["climatology"]; out = {}
    for h in HZ:
        out[h] = torch.stack([torch.as_tensor(np.load(GATE / "episodes" / f"{i}.npz")["z"][t].astype(np.float32)) for i, t in r[str(h)]]).to(dev)   # (16,192): Brief 21's fixed endpoints
    return out
class Boot:
    """paired episode bootstrap with shared resamples"""
    def __init__(self, epi, seed=0):
        self.ids = np.unique(epi); self.members = [np.flatnonzero(epi == i) for i in self.ids]; self.idx = np.random.default_rng(seed).integers(0, len(self.ids), (NB, len(self.ids)))
    def means(self, x): return np.array([x[m].mean() for m in self.members])
    def stat(self, f, *arrs):
        em = [self.means(a) for a in arrs]; point = f(*[e.mean() for e in em]); bs = np.array([f(*[e[ix].mean() for e in em]) for ix in self.idx])
        return {"est": float(point), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
def test_state(all_windows=False):
    g21 = load("codex_gate21"); man = json.loads((GATE / "manifest.json").read_text()); ent = []
    for ep in man["episodes"]:
        if ep["split"] != "test": continue
        with np.load(GATE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as d: ent.append((ep, dict(d.items())))
    return g21.contexts(ent, all_windows=all_windows)[2]            # (n, slots, 5)
def free_space_mask(st):                                              # slots 2 (t) and 3 (t+5): agent-block dist > 100 px, agent wall clearance > 25 px at both
    ok = np.ones(len(st), bool)
    for k in (2, 3):
        ag, bl = st[:, k, 0:2], st[:, k, 2:4]
        ok &= (np.linalg.norm(ag - bl, axis=1) > 100) & (np.minimum(ag, 512 - ag).min(1) > 25)
    return ok
def sample_noise(N, M, seed=11): return torch.randn(N, M, 15, D, device=dev, generator=torch.Generator(device=dev).manual_seed(seed))
@torch.no_grad()
def rollout(m, z, a, K=None, M=1, noise=None):
    N = len(z); noise = torch.zeros(N, M, 15, D, device=dev) if noise is None else noise; cur = z[:, None, :3].expand(N, M, 3, D).reshape(N * M, 3, D).clone(); out = []
    for t in range(15):
        ac = a[:, None, t:t + 3].expand(N, M, 3, 10).reshape(N * M, 3, 10)
        nxt = m.sample(cur, ac, K, noise[:, :, t].reshape(N * M, D)) if isinstance(m, Flow) else m(cur, ac)[:, -1]
        out.append(nxt.reshape(N, M, D)); cur = torch.cat((cur[:, 1:], nxt[:, None]), 1)
    return torch.stack(out, 2)                                  # (N,M,15,192)
@torch.no_grad()
def teacher(m, z, a, K=None, M=1, noise=None):
    N = len(z); noise = torch.zeros(N, M, 15, D, device=dev) if noise is None else noise; out = []
    for t in range(15):
        zc = z[:, None, t:t + 3].expand(N, M, 3, D).reshape(N * M, 3, D); ac = a[:, None, t:t + 3].expand(N, M, 3, 10).reshape(N * M, 3, 10)
        nxt = m.sample(zc, ac, K, noise[:, :, t].reshape(N * M, D)) if isinstance(m, Flow) else m(zc, ac)[:, -1]
        out.append(nxt.reshape(N, M, D))
    return torch.stack(out, 2)
def es_of(fc, y):            # fc (N,M,D) y (N,D) -> per-anchor ES (fair); M=1 -> distance
    M = fc.shape[1]; d = (fc - y[:, None]).norm(dim=-1).mean(1)
    if M == 1: return d
    return d - torch.cdist(fc, fc).sum((1, 2)) / (2 * M * (M - 1))
@torch.no_grad()
def evaluate(det_names, flow_name, Ks=(1, 2, 4, 8, 32), M=16, tag="eval"):
    z, a, epi = test_set(); N = len(z); B = Boot(epi); trn = Data("train"); bank = trn.Z
    refs = climatology_refs(); truth = {h: z[:, 2 + h] for h in HZ}
    pers_mse = {h: ((z[:, 2] - truth[h]) ** 2).mean(-1).cpu().numpy() for h in HZ}; pers_es = {h: (z[:, 2] - truth[h]).norm(dim=-1).cpu().numpy() for h in HZ}
    clim_mse = {h: ((truth[h][:, None] - refs[h][None]) ** 2).mean((1, 2)).cpu().numpy() for h in HZ}
    cd = {h: torch.cdist(refs[h], refs[h]).sum().item() / (2 * 16 * 15) for h in HZ}; clim_es = {h: ((truth[h][:, None] - refs[h][None]).norm(dim=-1).mean(1) - cd[h]).cpu().numpy() for h in HZ}
    res = {"n_anchors": N, "bootstrap": NB, "refs": {h: {"persistence_mse": float(pers_mse[h].mean()), "climatology_mse": float(clim_mse[h].mean())} for h in HZ}}
    store = {}      # name -> {"mse":{h:arr}, "es":{h:arr}}
    def nn_ratio(x, h):
        f = torch.cat([torch.cdist(x[i:i + 512], bank).min(1).values for i in range(0, len(x), 512)]); t = torch.cat([torch.cdist(truth[h][i:i + 512], bank).min(1).values for i in range(0, N, 512)])
        return float(f.median() / t.median())
    def summarize(name, fc, tfc):
        mean = fc.mean(1); st = {"mse": {}, "es": {}}; r = {}
        for h in HZ:
            mse = ((mean[:, h - 1] - truth[h]) ** 2).mean(-1).cpu().numpy(); es = es_of(fc[:, :, h - 1], truth[h]).cpu().numpy(); st["mse"][h] = mse; st["es"][h] = es
            tm = ((tfc.mean(1)[:, h - 1] - truth[h]) ** 2).mean(-1).cpu().numpy()
            mem = ((fc[:, :, h - 1] - truth[h][:, None]) ** 2).mean(-1).mean(1).cpu().numpy(); st.setdefault("mse_member", {})[h] = mem
            norms = fc[:, 0, h - 1].norm(dim=-1)
            r[h] = {"mse": float(mse.mean()), "mse_member_mean": float(mem.mean()), "teacher_forced_mse": float(tm.mean()), "es": float(es.mean()),
                    "mse_skill_vs_persistence": B.stat(lambda a, b: 100 * (1 - a / b), mse, pers_mse[h]), "mse_skill_vs_climatology": B.stat(lambda a, b: 100 * (1 - a / b), mse, clim_mse[h]),
                    "es_skill_vs_persistence": B.stat(lambda a, b: 100 * (1 - a / b), es, pers_es[h]), "es_skill_vs_climatology": B.stat(lambda a, b: 100 * (1 - a / b), es, clim_es[h]),
                    "norm_q05_50_95": [float(norms.quantile(q)) for q in (0.05, 0.5, 0.95)], "true_norm_q05_50_95": [float(truth[h].norm(dim=-1).quantile(q)) for q in (0.05, 0.5, 0.95)]}
            if fc.shape[1] > 1: r[h]["spread_rms"] = float(((fc[:, :, h - 1] - mean[:, h - 1][:, None]) ** 2).sum(-1).sum(1).div(fc.shape[1] - 1).mean().sqrt())
            if h in (5, 10, 15): r[h]["nn_drift_ratio"] = nn_ratio(fc[:, 0, h - 1], h)
        res[name] = r; store[name] = st; print(name, {h: (round(v["mse"], 4), round(v["mse_skill_vs_persistence"]["est"], 1)) for h, v in r.items()}, flush=True)
    g21 = load("codex_gate21"); tA0, fA0 = g21.forecasts(z.cpu().numpy(), a.cpu().numpy())      # A0 official predictor (Brief 21 code path)
    summarize("A0_official", torch.as_tensor(fA0, device=dev)[:, None], torch.as_tensor(tA0, device=dev)[:, None])
    noise16 = sample_noise(N, M)
    for nm in det_names:
        m, _ = load_model(nm); summarize(nm, rollout(m, z, a), teacher(m, z, a))
        for mod in m.modules():                        # equal-size ensemble control: dropout ON (BatchNorm stays in eval mode)
            if isinstance(mod, nn.Dropout): mod.train()
        torch.manual_seed(77); summarize(nm + "_mcd", rollout(m, z, a, M=M, noise=noise16), teacher(m, z, a, M=M, noise=noise16))
    if flow_name:
        m, _ = load_model(flow_name); noise = sample_noise(N, M)
        for K in Ks: summarize(f"{flow_name}_K{K}", rollout(m, z, a, K=K, M=M, noise=noise), teacher(m, z, a, K=K, M=M, noise=noise))
    # paired contrasts (G3, G4)
    res["contrasts"] = {}
    for h in (10, 15):
        if "detr_last" in store and "detc_last" in store: res["contrasts"][f"G3_detr_over_detc_mse_h{h}"] = B.stat(lambda a, b: a / b, store["detr_last"]["mse"][h], store["detc_last"]["mse"][h])
        if flow_name:
            for K in Ks[:-1]:
                n1, n2 = f"{flow_name}_K{K}", f"{flow_name}_K{Ks[-1]}"
                res["contrasts"][f"G4_{n1}_over_K{Ks[-1]}_mse_h{h}"] = B.stat(lambda a, b: a / b, store[n1]["mse"][h], store[n2]["mse"][h])
                res["contrasts"][f"G4_{n1}_minus_K{Ks[-1]}_es_h{h}"] = B.stat(lambda a, b: a - b, store[n1]["es"][h], store[n2]["es"][h])
    for h in (10, 15):
        fk = f"{flow_name}_K1" if flow_name else None
        if fk in store:
            for ref in ("detres_last", "det"):
                if ref + "_mcd" in store:
                    res["contrasts"][f"G5b_flowK1_ensmean_over_{ref}_mcd_ensmean_mse_h{h}"] = B.stat(lambda a, b: a / b, store[fk]["mse"][h], store[ref + "_mcd"]["mse"][h])
                    res["contrasts"][f"G5b_flowK1_member_over_{ref}_mcd_member_mse_h{h}"] = B.stat(lambda a, b: a / b, store[fk]["mse_member"][h], store[ref + "_mcd"]["mse_member"][h])
                if ref in store: res["contrasts"][f"G5b_flowK1_member_over_{ref}_single_mse_h{h}"] = B.stat(lambda a, b: a / b, store[fk]["mse_member"][h], store[ref]["mse"][h])
            for K in Ks:
                res["contrasts"][f"G4b_member_K{K}_over_ensmean_K{K}_h{h}"] = B.stat(lambda a, b: a / b, store[f"{flow_name}_K{K}"]["mse_member"][h], store[f"{flow_name}_K{K}"]["mse"][h])
        for ref in ("detres_last", "det", "detc_last"):
            if ref in store and flow_name and f"{flow_name}_K1" in store:
                res["contrasts"][f"G5_flowK1_over_{ref}_mse_h{h}"] = B.stat(lambda a, b: a / b, store[f"{flow_name}_K1"]["mse"][h], store[ref]["mse"][h])
    (ROOT / f"results/heads_{tag}.json").write_text(json.dumps(res, indent=1)); print({k: (round(v["est"],3), [round(x,3) for x in v["ci"]]) for k, v in res["contrasts"].items() if k.startswith(("G5","G4b"))}); return res
@torch.no_grad()
def aleatoric(det_name, flow_name, K=32, M=16):
    zA, aA, epiA = test_set(all_windows=True); zA, aA = zA[:, :4], aA[:, :3]
    z0, a0, ep0 = test_set(); out = {}
    d, _ = load_model(det_name); f, _ = load_model(flow_name)
    for label, (z, a, ep) in {"all_crop_windows": (zA, aA, epiA), "registered_anchors": (z0[:, 2:6] if False else None, None, None)}.items():
        pass
    sets = {"all_crop_windows": (zA, aA)}
    # registered anchors: one-step windows ending at each anchor: context z[:,0:3] -> target z[:,3]; actions a[:,0:3]
    sets["registered_anchors"] = (z0[:, :4], a0[:, :3])
    g = torch.Generator().manual_seed(0)
    for label, (z, a) in sets.items():
        n = len(z); noise = torch.randn(n, M, D, device=dev, generator=torch.Generator(device=dev).manual_seed(5))
        ed = (d(z[:, :3], a)[:, -1] - z[:, 3]); det_rmse = float(ed.pow(2).sum(-1).mean().sqrt())
        def ens(acts):
            zc = z[:, None, :3].expand(n, M, 3, D).reshape(n * M, 3, D); ac = acts[:, None].expand(n, M, 3, 10).reshape(n * M, 3, 10)
            nz = noise.reshape(n * M, D); return torch.cat([f.sample(zc[i:i + 8192], ac[i:i + 8192], K, nz[i:i + 8192]) for i in range(0, n * M, 8192)]).reshape(n, M, D)   # chunked (OOM fix)
        x = ens(a); mean = x.mean(1); spread = ((x - mean[:, None]) ** 2).sum(-1).sum(1).div(M - 1).sqrt(); em = (mean - z[:, 3]).norm(dim=-1)
        perm = torch.randperm(n, generator=g).to(dev); a_sh = a.clone(); a_sh[:, 2] = a[perm, 2]            # replace ONLY the final action block (audit fix #8)
        sh = ens(a_sh); sh_spread = ((sh - sh.mean(1)[:, None]) ** 2).sum(-1).sum(1).div(M - 1).sqrt()
        r = {"n_windows": n, "det_rmse": det_rmse, "flow_mean_rmse": float(em.pow(2).mean().sqrt()), "flow_spread_rms": float(spread.pow(2).mean().sqrt()),
             "R_spread_over_det_rmse": float(spread.pow(2).mean().sqrt() / det_rmse), "spread_error_ratio": float(spread.pow(2).mean().sqrt() / em.pow(2).mean().sqrt()),
             "shuffled_final_block_spread_rms": float(sh_spread.pow(2).mean().sqrt()), "spearman_spread_error": spearman(spread.cpu().numpy(), em.cpu().numpy())}
        st = test_state(label == "all_crop_windows"); fm = free_space_mask(st)[:n]; ep = (epiA if label == "all_crop_windows" else ep0)
        sp2, em2, dd2 = spread.pow(2).cpu().numpy(), em.pow(2).cpu().numpy(), ed.pow(2).sum(-1).cpu().numpy()
        strata = {}
        for nm, mk in (("free_space", fm), ("contact_or_near", ~fm)):
            strata[nm] = {"n": int(mk.sum()), "episodes": int(len(np.unique(ep[mk]))), "det_rmse": float(np.sqrt(dd2[mk].mean())) if mk.any() else None, "flow_mean_rmse": float(np.sqrt(em2[mk].mean())) if mk.any() else None, "flow_spread_rms": float(np.sqrt(sp2[mk].mean())) if mk.any() else None}
        ids = np.unique(ep); rng_ = np.random.default_rng(0); pair = []
        for i in ids:
            a_, b_ = (ep == i) & ~fm, (ep == i) & fm
            if a_.any() and b_.any(): pair.append((sp2[a_].mean(), sp2[b_].mean()))
        pair = np.array(pair)
        if len(pair) > 3:
            bs = [np.sqrt(pair[ix, 0].mean() / pair[ix, 1].mean()) for ix in rng_.integers(0, len(pair), (NB, len(pair)))]
            strata["contact_over_free_spread_ratio"] = {"est": float(np.sqrt(pair[:, 0].mean() / pair[:, 1].mean())), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "episodes_with_both": int(len(pair))}
        r["strata"] = strata
        out[label] = r; print("ALEATORIC", label, r, flush=True)
    (ROOT / "results/heads_aleatoric.json").write_text(json.dumps(out, indent=1)); return out
if __name__ == "__main__" and sys.argv[1] in ("eval", "aleatoric"):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--det", nargs="*", default=[]); ap.add_argument("--flow"); ap.add_argument("--tag", default="eval")
    a = ap.parse_args()
    if a.cmd == "eval": evaluate(a.det, a.flow, tag=a.tag)
    else: aleatoric(a.det[0], a.flow)
