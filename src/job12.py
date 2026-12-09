"""JOB_12 (pre-registered in docs/pc_jobs/JOB_12.md). Frozen LeWM encoder, official predictor. Mechanism tests for docs/22.
Part A (inference): per-step noise shaped by the rollout's sensitivity directions vs isotropic per-step noise; + combination with SVUT.
Part B (short training pilot): plain one-step loss (P1) vs rollout loss (RO) vs per-term telescoping loss (TT: each one-step residual penalised by its actual 15-step effect), same updates.
usage: python -I -B -u src/job12.py A|B|smoke  -> results/pc/job12/{A,B}.json"""
import json, sys, time, copy
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import heads as HD
from det_arms import load_official
from torch.func import functional_call, jvp, vjp
from torch.nn.attention import sdpa_kernel, SDPBackend
dev = HD.dev; H = 15; D = 192; DATA = ROOT / "docs/pc_jobs/job12_data"; OUT = ROOT / "results/pc/job12"; OUT.mkdir(parents=True, exist_ok=True)
SMOKE = sys.argv[1] == "smoke"
# ---------- readout E (block xy, px) ----------
ck = torch.load(DATA / "readoutE.pt", map_location=dev)
net = torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.LayerNorm(512), torch.nn.SiLU(), torch.nn.Dropout(0.1), torch.nn.Linear(512, 512), torch.nn.LayerNorm(512), torch.nn.SiLU(), torch.nn.Dropout(0.1), torch.nn.Linear(512, 512), torch.nn.SiLU(), torch.nn.Linear(512, 6)).to(dev)
net.load_state_dict(ck["net"]); net.eval(); MU, SD = ck["mu"].to(dev), ck["sd"].to(dev)
for p in net.parameters(): p.requires_grad_(False)
def dec_t(zz): return net((zz - MU) / SD)[..., 2:4] * 100.0
def dec(x):
    with torch.no_grad(): return dec_t(torch.as_tensor(x, device=dev, dtype=torch.float32).reshape(-1, D)).reshape(*np.shape(x)[:-1], 2).cpu().numpy()
def loadset(name):
    d = np.load(DATA / f"{name}.npz"); n = 64 if SMOKE else len(d["z"])
    return torch.as_tensor(d["z"][:n].astype(np.float32), device=dev), torch.as_tensor(d["a"][:n], device=dev, dtype=torch.float32), d["st"][:n], d["ep"][:n]
def official():
    m = load_official(HD.Det()).to(dev).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
def es(X, y):   # X (N,M,2) y (N,2) fair energy score
    M = X.shape[1]; t1 = np.linalg.norm(X - y[:, None], axis=-1).mean(1)
    return t1 - np.linalg.norm(X[:, :, None] - X[:, None], axis=-1).sum((1, 2)) / (2 * M * (M - 1))
def boot(a, b, ep, n=1000):   # improvement of a over b (1 - mean a / mean b), episode bootstrap
    ue = np.unique(ep); idx = {u: np.flatnonzero(ep == u) for u in ue}; rg = np.random.default_rng(0); v = []
    for _ in range(n):
        r = np.concatenate([idx[u] for u in rg.choice(ue, len(ue))]); v.append(1 - a[r].mean() / b[r].mean())
    return {"improvement": float(1 - a.mean() / b.mean()), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
# ---------- Part A ----------
def roll_grad(m, ctx, a_):   # deterministic rollout keeping intermediate predictions in the graph
    cur, ps = ctx, []
    for t in range(H):
        p = m(cur, a_[:, t:t + 3])[:, -1]; ps.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
    return ps
def directions(m, z, a, bs=32):
    """V0: (N,2,3,192) top-2 right singular dirs of d dec(z_H)/d context (SVUT); Vs: (N,H-1,2,192) orthonormal basis of the row space of d dec(z_H)/d p_t, t=1..H-1."""
    V0, Vs = [], []
    for s in range(0, len(z), bs):
        c = z[s:s + bs, :3].clone().requires_grad_(True); a_ = a[s:s + bs]
        with torch.enable_grad():
            ps = roll_grad(m, c, a_); y = dec_t(ps[-1]); J0, Js = [], []
            for k in range(2):
                g = torch.autograd.grad(y[:, k].sum(), [c] + ps[:-1], retain_graph=True); J0.append(g[0].reshape(len(c), -1)); Js.append(torch.stack(g[1:], 1))
        J0 = torch.stack(J0, 1); _, _, Vh = torch.linalg.svd(J0, full_matrices=False); V0.append(Vh.reshape(len(c), 2, 3, D))
        Js = torch.stack(Js, 2)   # (B,H-1,2,192)
        _, _, Vh = torch.linalg.svd(Js, full_matrices=False); Vs.append(Vh)
    return torch.cat(V0).detach(), torch.cat(Vs).detach()
def run(m, z, a, d0=None, step=None, M=4, seed=0):
    """d0: (N,M,3,192) context perturbations; step(t, B, gen) -> (N*M,192) noise added to the prediction at step t (t<H). Returns (N,M,H,192)."""
    g = torch.Generator(device=dev).manual_seed(seed); out = []
    with torch.no_grad():
        for s in range(0, len(z), 32):
            B = len(z[s:s + 32]); cur = z[s:s + 32, :3].repeat_interleave(M, 0); a_ = a[s:s + 32].repeat_interleave(M, 0); o = []
            if d0 is not None: cur = cur + d0[s:s + 32].reshape(B * M, 3, D)
            for t in range(H):
                p = m(cur, a_[:, t:t + 3])[:, -1]
                if step is not None and t < H - 1: p = p + step(t, s, B, M, g)
                o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            out.append(torch.stack(o, 1).reshape(B, M, H, D).cpu())
    return torch.cat(out).numpy()
def sv0(V0, eps):
    r2 = np.sqrt(2) * eps; return torch.stack([r2 * V0[:, 0], -r2 * V0[:, 0], r2 * V0[:, 1], -r2 * V0[:, 1]], 1)
def iso_step(sig):
    return lambda t, s, B, M, g: sig * torch.randn(B * M, D, device=dev, generator=g)
def sv_step(Vs, sig):
    def f(t, s, B, M, g):
        c = torch.randn(B * M, 2, device=dev, generator=g); V = Vs[s:s + B, t].repeat_interleave(M, 0)   # (BM,2,192)
        return sig * (c[:, :, None] * V).sum(1)
    return f
def es15(fr, st, h=15): return es(dec(fr[:, :, h - 1]), st[:, 2 + h, 2:4])
def partA():
    m = official(); res = {"fit": {}}; zf, af, sf, _ = loadset("fit_pool_half0"); V0f, Vsf = directions(m, zf, af)
    grids = {"SVUT": (0.25, 0.5, 1, 2), "STEP_ISO": (0.02, 0.05, 0.1, 0.2, 0.3), "STEP_SV": (0.1, 0.25, 0.5, 1, 2)}
    mk = {"SVUT": lambda v, V0, Vs: dict(d0=sv0(V0, v)), "STEP_ISO": lambda v, V0, Vs: dict(step=iso_step(v)), "STEP_SV": lambda v, V0, Vs: dict(step=sv_step(Vs, v))}
    best = {}
    for arm, grid in grids.items():
        res["fit"][arm] = {str(v): float(es15(run(m, zf, af, **mk[arm](v, V0f, Vsf)), sf).mean()) for v in grid}; best[arm] = float(min(res["fit"][arm], key=res["fit"][arm].get)); print("fit", arm, res["fit"][arm], flush=True)
    res["fit"]["COMBO"] = {str(v): float(es15(run(m, zf, af, d0=sv0(V0f, best["SVUT"]), step=sv_step(Vsf, v)), sf).mean()) for v in grids["STEP_SV"]}
    best["COMBO_step"] = float(min(res["fit"]["COMBO"], key=res["fit"]["COMBO"].get)); res["selected"] = best; print("selected", best, flush=True)
    for arm in ("SVUT", "STEP_ISO", "STEP_SV"):
        edge = list(grids[arm]);
        if best[arm] in (edge[0], edge[-1]): res.setdefault("grid_edge_warnings", []).append(arm)
    z, a, st, ep = loadset("test4"); V0, Vs = directions(m, z, a)
    arms = {"O": run(m, z, a, M=1), "SVUT": run(m, z, a, d0=sv0(V0, best["SVUT"])), "STEP_ISO": run(m, z, a, step=iso_step(best["STEP_ISO"])),
            "STEP_SV": run(m, z, a, step=sv_step(Vs, best["STEP_SV"])), "COMBO": run(m, z, a, d0=sv0(V0, best["SVUT"]), step=sv_step(Vs, best["COMBO_step"]))}
    res["test4"] = {}; E = {}
    for k, fr in arms.items():
        res["test4"][k] = {}
        for h in (5, 10, 15):
            X = dec(fr[:, :, h - 1]); y = st[:, 2 + h, 2:4]; e = es(X, y) if X.shape[1] > 1 else np.linalg.norm(X[:, 0] - y, axis=1); E[(k, h)] = e
            res["test4"][k][f"h{h}"] = {"ES": float(e.mean()), "mean_err": float(np.linalg.norm(X.mean(1) - y, axis=1).mean())}
    res["contrasts_h15"] = {f"{x}_vs_{y}": boot(E[(x, 15)], E[(y, 15)], ep) for x, y in (("STEP_SV", "STEP_ISO"), ("COMBO", "SVUT"), ("STEP_SV", "SVUT"), ("SVUT", "STEP_ISO"))}
    c1, c2 = res["contrasts_h15"]["STEP_SV_vs_STEP_ISO"], res["contrasts_h15"]["COMBO_vs_SVUT"]
    res["verdict"] = {"A1_shaped_step_noise_beats_isotropic": bool(c1["improvement"] >= 0.10 and c1["ci95"][0] > 0), "A2_step_noise_adds_to_SVUT": bool(c2["ci95"][0] > 0)}
    (OUT / ("A_smoke.json" if SMOKE else "A.json")).write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("selected", "test4", "contrasts_h15", "verdict")}, indent=1))
# ---------- Part B ----------
def set_train(m):   # dropout on, BatchNorm running statistics FROZEN (re-estimating them in train mode wrecks the official rollout: h15 9.96 -> 31.2 px after 60 forward passes, measured)
    m.train()
    for mod in m.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm): mod.eval()
    return m
def train(kind, seed, U, B=64, lr=5e-5, nk=3):
    torch.manual_seed(seed); g = torch.Generator(device=dev).manual_seed(seed + 1); tr = TR
    m = set_train(load_official(HD.Det()).to(dev)); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3); t0 = time.time(); lam = None; ema = None
    def plain(z, a): return ((m(z[:, :3], a[:, :3]) - z[:, 1:4]) ** 2).mean()
    def ro(z, a):
        cur, L = z[:, :3], 0
        for t in range(H):
            p = m(cur, a[:, t:t + 3])[:, -1]; L = L + ((p - z[:, 3 + t]) ** 2).mean(); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
        return L / H
    def tt(z, a):
        # exact telescoping term (docs/22): the long-horizon effect of the k-th one-step residual, F(z_true + r_k) - F(z_true), F = rest of the rollout with
        # FROZEN (detached) parameters, differentiable w.r.t. its input; gradient reaches the parameters only through r_k. Nonlinear (the linearised
        # version was rejected in the smoke test: tangent-linear impact of a real residual off by 276% at k=0).
        params = {k: v.detach() for k, v in m.named_parameters()}; bufs = {k: v for k, v in m.named_buffers()}
        L = 0; ks = torch.randint(0, H, (nk,), device=dev, generator=g).tolist()
        for k in ks:
            r = m(z[:, k:k + 3], a[:, k:k + 3])[:, -1] - z[:, k + 3]
            if k == H - 1: L = L + (r ** 2).mean(); continue
            def F(x):
                cur = torch.cat((z[:, k + 1:k + 3], x[:, None]), 1)
                for t in range(k + 1, H):
                    p = functional_call(m, (params, bufs), (cur, a[:, t:t + 3]))[:, -1]; cur = torch.cat((cur[:, 1:], p[:, None]), 1)
                return cur[:, -1]
            m.eval()
            with torch.no_grad(): base = F(z[:, k + 3])
            L = L + ((F(z[:, k + 3] + r) - base) ** 2).mean(); set_train(m)
        return L / nk
    extra = {"P1": None, "RO": ro, "TT": tt}[kind]; log = []
    for it in range(U):
        for gp in opt.param_groups: gp["lr"] = lr * 0.5 * (1 + np.cos(np.pi * it / U))
        z, a = tr.batch_longT(B, g, T=18); loss = plain(z, a)
        if extra is not None:
            e = extra(z, a)
            pe, ee = float(loss.detach()), abs(float(e.detach())); ema = [pe, ee] if lam is None else [0.98 * ema[0] + 0.02 * pe, 0.98 * ema[1] + 0.02 * ee]
            lam = ema[0] / max(ema[1], 1e-8)   # running normaliser: the extra term keeps the plain loss's average size (reweights, does not inflate)
            loss = loss + lam * e
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if (it + 1) % max(1, U // 5) == 0: log.append([it + 1, float(loss.item()), time.time() - t0]); print(kind, seed, log[-1], flush=True)
    m.eval(); return m, {"lambda": lam, "log": log, "seconds": time.time() - t0}
def det_err(m, z, a, st):
    fr = run(m, z, a, M=1); return {h: np.linalg.norm(dec(fr[:, 0, h - 1]) - st[:, 2 + h, 2:4], axis=1) for h in (5, 10, 15)}
def partB():
    global TR; TR = HD.Data("train"); z, a, st, ep = loadset("test4"); U = 60 if SMOKE else 3000; seeds = (0,) if SMOKE else (0, 1)
    res = {"U": U, "B": 64, "seeds": list(seeds), "arms": {}}; err = {}
    base = det_err(official(), z, a, st); res["official"] = {f"h{h}": float(base[h].mean()) for h in base}
    for kind in ("P1", "RO", "TT"):
        for s in seeds:
            m, info = train(kind, s, U); e = det_err(m, z, a, st); err[(kind, s)] = e
            res["arms"][f"{kind}_s{s}"] = {**info, **{f"h{h}_mean_block_err": float(e[h].mean()) for h in e}}; print(kind, s, res["arms"][f"{kind}_s{s}"], flush=True)
    avg = {k: np.mean([err[(k, s)][15] for s in seeds], 0) for k in ("P1", "RO", "TT")}
    res["contrasts_h15_seedavg"] = {f"{x}_vs_{y}": boot(avg[x], avg[y], ep) for x, y in (("TT", "P1"), ("TT", "RO"), ("RO", "P1"))}
    c1, c2 = res["contrasts_h15_seedavg"]["TT_vs_P1"], res["contrasts_h15_seedavg"]["TT_vs_RO"]
    res["verdict"] = {"B1_TT_beats_P1_by_5pct": bool(c1["improvement"] >= 0.05 and c1["ci95"][0] > 0), "B2_TT_beats_RO": bool(c2["ci95"][0] > 0)}
    (OUT / ("B_smoke.json" if SMOKE else "B.json")).write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("official", "contrasts_h15_seedavg", "verdict")}, indent=1))
if __name__ == "__main__":
    if sys.argv[1] in ("A", "smoke"): partA()
    if sys.argv[1] in ("B", "smoke"): partB()
