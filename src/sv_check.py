"""Check 1 of docs/19 (linear-regime test). Fit on pool half-0, score on test4. Arms: PP (sigma 0.3 iso), PPanti (antithetic iso, sigma refit), SVUT (sigma points along the top-2 right singular vectors of d(decoded block xy at h=15)/d(context)).
usage: venv_gpu/bin/python -I -B -u src/sv_check.py -> results/sv_check.json"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R
dev = R.dev; H = 15; POOL = Path.home() / "ext_repos/lewm_cache/pool"
decE, _ = R.load("r3_score").readout_E(); dec = lambda zz: decE(zz.reshape(-1, 192)).reshape(*zz.shape[:-1], 5); dec_t = decE.torch
_, fo = R.load_arm("O"); f = fo[0]
def roll(ctx, a_):
    cur = ctx; o = []
    for t in range(H):
        p = f(cur, a_[:, t:t + 3]); o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
    return torch.stack(o, 1)
def sv_dirs(zt, at, bs=16):
    V = []; S = []
    for st in range(0, len(zt), bs):
        c = zt[st:st + bs, :3].clone().requires_grad_(True); a_ = at[st:st + bs]
        with torch.enable_grad():
            y = dec_t(roll(c, a_)[:, -1]); rows = [torch.autograd.grad(y[:, k].sum(), c, retain_graph=True)[0].reshape(len(c), -1) for k in range(2)]
        J = torch.stack(rows, 1).detach(); U, Sg, Vh = torch.linalg.svd(J, full_matrices=False); V.append(Vh.cpu()); S.append(Sg.cpu())   # Vh (B,2,576)
    return torch.cat(V), torch.cat(S)
def run_members(zt, at, deltas, bs=32):   # deltas (N,4,3,192) added to context; returns (N,4,H,192)
    out = []
    with torch.inference_mode():
        for st in range(0, len(zt), bs):
            c = zt[st:st + bs, :3]; B = len(c); d = deltas[st:st + bs].to(dev); cur = (c[:, None] + d).reshape(B * 4, 3, 192); a_ = at[st:st + bs].repeat_interleave(4, 0)
            out.append(roll(cur, a_).reshape(B, 4, H, 192).cpu())
    return torch.cat(out).numpy()
def es_h(fr, st, h): return R.energy_score(dec(fr[:, :, h - 1])[..., 2:4], st[:, 2 + h, 2:4])
def make_iso(N, sigma, anti, seed):
    g = torch.Generator().manual_seed(seed); e = torch.randn(N, 2 if anti else 4, 3, 192, generator=g) * sigma
    return torch.cat([e, -e], 1) if anti else e
def make_sv(V, eps):
    v = V.reshape(len(V), 2, 3, 192); return torch.stack([np.sqrt(2) * eps * v[:, 0], -np.sqrt(2) * eps * v[:, 0], np.sqrt(2) * eps * v[:, 1], -np.sqrt(2) * eps * v[:, 1]], 1)
def prep(z, aa): return torch.as_tensor(z, device=dev, dtype=torch.float32), torch.as_tensor(aa, device=dev, dtype=torch.float32)
if __name__ == "__main__":
    man = json.loads((POOL / "manifest.json").read_text()); tr = sorted(e["id"] for e in man["episodes"] if e["split"] == "train"); keep = set(sorted(set(tr[0::2]))[:150])
    zp, ap, sp_, ep_ = R.build_test2(POOL, keep=keep, seed=4401)[:4]; zpt, apt = prep(zp, ap); V, S = sv_dirs(zpt, apt); res = {"fit": {}, "sv_singular_values_median": S.median(0).values.tolist()}
    grid_iso = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5); grid_eps = (0.25, 0.5, 1, 2, 3, 4, 6, 8)
    for name, grid, mk in (("PPanti", grid_iso, lambda s: make_iso(len(zp), s, True, 11)), ("SVUT", grid_eps, lambda e: make_sv(V, e))):
        res["fit"][name] = {}
        for g in grid: res["fit"][name][str(g)] = float(es_h(run_members(zpt, apt, mk(g)), sp_, 15).mean()); print("fit", name, g, res["fit"][name][str(g)], flush=True)
    res["fit"]["PP(0.3)"] = float(es_h(run_members(zpt, apt, make_iso(len(zp), 0.3, False, 12)), sp_, 15).mean())
    best = {k: min(res["fit"][k], key=lambda g: res["fit"][k][g]) for k in ("PPanti", "SVUT")}; res["selected"] = best; print("selected", best, flush=True)
    s_anti, eps = float(best["PPanti"]), float(best["SVUT"]); res["svut_perturbation_norm"] = float(np.sqrt(2) * eps)
    z4, a4, s4, e4 = R.get_set("test4"); z4t, a4t = prep(z4, a4); V4, S4 = sv_dirs(z4t, a4t)
    arms = {"PP": run_members(z4t, a4t, make_iso(len(z4), 0.3, False, 21)), "PPanti": run_members(z4t, a4t, make_iso(len(z4), s_anti, True, 22)), "SVUT": run_members(z4t, a4t, make_sv(V4, eps))}
    O = R.rollout(fo, z4t, a4t, 1); es = {}; res["test4"] = {}
    for k, fr in arms.items():
        res["test4"][k] = {}
        for h in (5, 10, 15):
            es[(k, h)] = es_h(fr, s4, h); y = s4[:, 2 + h, 2:4]; mx = dec(fr[:, :, h - 1])[..., 2:4]; floor = np.linalg.norm(dec(np.asarray(z4)[:, 2 + h])[:, 2:4] - y, axis=1)
            res["test4"][k][f"h{h}"] = {"ES": float(es[(k, h)].mean()), "mean_excess": float((np.linalg.norm(mx.mean(1) - y, axis=1) - floor).mean())}
    for h in (5, 10, 15):
        y = s4[:, 2 + h, 2:4]; floor = np.linalg.norm(dec(np.asarray(z4)[:, 2 + h])[:, 2:4] - y, axis=1); res["test4"].setdefault("O", {})[f"h{h}"] = {"mean_excess": float((np.linalg.norm(dec(O[:, 0, h - 1])[:, 2:4] - y, axis=1) - floor).mean()), "ES": float(R.energy_score(dec(O[:, :, h - 1])[..., 2:4], y).mean())}
    ue = np.unique(e4); idx = {u: np.flatnonzero(e4 == u) for u in ue}; rg = np.random.default_rng(0); boots = [np.concatenate([idx[u] for u in rg.choice(ue, len(ue))]) for _ in range(1000)]; res["contrasts_h15"] = {}
    for a, b in (("SVUT", "PP"), ("PPanti", "PP"), ("SVUT", "PPanti")):
        v = [1 - es[(a, 15)][r].mean() / es[(b, 15)][r].mean() for r in boots]; res["contrasts_h15"][f"{a}_vs_{b}"] = {"improvement_of_first": float(1 - es[(a, 15)].mean() / es[(b, 15)].mean()), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
    c = res["contrasts_h15"]["SVUT_vs_PP"]; res["verdict"] = {"small_perturbation_regime": bool(res["svut_perturbation_norm"] <= 3.6), "not_worse_than_PP": bool(c["ci95"][0] > -0.05)}; res["verdict"]["MECHANISM_HOLDS"] = res["verdict"]["small_perturbation_regime"] and res["verdict"]["not_worse_than_PP"]
    (ROOT / "results/sv_check.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("selected", "svut_perturbation_norm", "test4", "contrasts_h15", "verdict")}, indent=1))
