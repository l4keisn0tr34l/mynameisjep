"""PP = perturbed-context ensemble of the OFFICIAL predictor (inference-only). M paths; each path's 3 context latents are perturbed, then rolled out deterministically.
 PPiso : z + sigma * N(0, I)            PPres : z + lam * (one-step residual r), r bootstrapped from O's own one-step residuals on pool train anchors (data-shaped noise).
Dev only on POOL half-0 anchors (the same 1173 as fit_osigma; selection of variant and scale by ES at h=15, M=4 fair estimator). Never gate-21/test2 for fitting. -> results/pp_dev.json"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R
dev = R.dev; H = 15; POOL = Path.home() / "ext_repos/lewm_cache/pool"
man = json.loads((POOL / "manifest.json").read_text()); tr = sorted(e["id"] for e in man["episodes"] if e["split"] == "train"); h0 = set(tr[0::2]); half1 = sorted(set(tr) - h0)
decE, _ = R.load("r3_score").readout_E(); dec = lambda zz: decE(zz.reshape(-1, 192)).reshape(*zz.shape[:-1], 5); _, fo = R.load_arm("O"); f = fo[0]
def residual_bank(n_ep=300):
    z, aa, st, ep = R.build_test2(POOL, keep=set(half1[:n_ep]), seed=5501); zt = torch.as_tensor(z, device=dev, dtype=torch.float32); at = torch.as_tensor(aa, device=dev, dtype=torch.float32); res = []
    with torch.inference_mode():
        for k in range(15):
            for i in range(0, len(zt), 256): res.append((f(zt[i:i + 256, k:k + 3], at[i:i + 256, k:k + 3]) - zt[i:i + 256, k + 3]).cpu())
    return torch.cat(res)
def rollout_pp(zt, at, M, noise_fn, bs=32):
    out = []
    with torch.inference_mode():
        for st in range(0, len(zt), bs):
            z0 = zt[st:st + bs, :3]; a0 = at[st:st + bs]; B = len(z0); cur = z0.repeat_interleave(M, 0); cur = cur + noise_fn(cur.shape); a_ = a0.repeat_interleave(M, 0); o = []
            for t in range(H):
                p = f(cur, a_[:, t:t + 3]); o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            out.append(torch.stack(o, 1).reshape(B, M, H, -1).cpu())
    return torch.cat(out).numpy()
def es_all(fr, st):
    return {h: float(R.energy_score(dec(fr[:, :, h - 1])[..., 2:4], st[:, 2 + h, 2:4]).mean()) for h in (5, 10, 15)}
if __name__ == "__main__":
    bank = residual_bank(); print("residual bank", tuple(bank.shape), "rms per-dim", float(bank.pow(2).mean().sqrt()))
    keep = set(sorted(h0)[:150]); z, aa, st, ep = R.build_test2(POOL, keep=keep, seed=4401); zt = torch.as_tensor(z, device=dev, dtype=torch.float32); at = torch.as_tensor(aa, device=dev, dtype=torch.float32); out = {"bank_rms": float(bank.pow(2).mean().sqrt()), "iso": {}, "res": {}}
    g = torch.Generator(device=dev).manual_seed(0); bk = bank.to(dev)
    import os; ext = os.environ.get('PPEXT') == '1'; SG = (0.4, 0.5, 0.7, 1.0, 1.5) if ext else (0.02, 0.05, 0.1, 0.15, 0.2, 0.3); LM = (4.0, 6.0, 8.0, 12.0) if ext else (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
    for sg in SG:
        out["iso"][str(sg)] = es_all(rollout_pp(zt, at, 4, lambda s, sg=sg: sg * torch.randn(s, device=dev, generator=g)), st); print("iso", sg, out["iso"][str(sg)], flush=True)
    for lam in LM:
        out["res"][str(lam)] = es_all(rollout_pp(zt, at, 4, lambda s, lam=lam: lam * bk[torch.randint(len(bk), (s[0] * s[1],), device=dev, generator=g)].reshape(s)), st); print("res", lam, out["res"][str(lam)], flush=True)
    out["OS_pool_M64_fit"] = json.loads((ROOT / "results/r4_osigma.json").read_text())["ES_at_sigma"]
    json.dump(out, open(ROOT / ("results/pp_dev_ext.json" if ext else "results/pp_dev.json"), "w"), indent=1)
