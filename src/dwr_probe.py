"""Inference-only. Exact telescoping of the official model's h=15 rollout error into contributions of each teacher-forced one-step residual:
g_k = roll the model from TRUE context ending at step k to step H; e = g_0 - g_H = sum_k (g_k - g_{k+1}); term k = long-horizon impact of the one-step residual r_{k+1}.
Questions: (1) how well does one-step residual size (what training minimises) predict long-horizon impact; (2) is impact concentrated; (3) are actual residuals more or less harmful than random residuals of the same size (alignment with amplifying directions)."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R
dev = R.dev; H = 15; SET = sys.argv[1] if len(sys.argv) > 1 else "test4"
decE, _ = R.load("r3_score").readout_E(); dec = lambda zz: decE(np.asarray(zz).reshape(-1, 192)).reshape(*np.shape(zz)[:-1], 5)[..., 2:4]
_, fo = R.load_arm("O"); f = fo[0]
z, aa, st, ep = R.get_set(SET); zt = torch.as_tensor(z, device=dev, dtype=torch.float32); at = torch.as_tensor(aa, device=dev, dtype=torch.float32); N = len(z)
def roll_from(k, first=None):   # true context z[k:k+3]; optionally replace first predicted latent; return final latent (prediction of z[:, 2+H])
    out = []
    with torch.inference_mode():
        for s in range(0, N, 64):
            cur = zt[s:s + 64, k:k + 3]; a_ = at[s:s + 64]
            for t in range(k, H):
                p = f(cur, a_[:, t:t + 3])
                if t == k and first is not None: p = first[s:s + 64]
                cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            out.append(cur[:, -1].cpu())
    return torch.cat(out).numpy()
g = [roll_from(k) for k in range(H)] + [z[:, 2 + H]]
with torch.inference_mode(): onestep = [torch.cat([f(zt[s:s + 64, k:k + 3], at[s:s + 64, k:k + 3]) for s in range(0, N, 64)]).cpu().numpy() for k in range(H)]
r = np.stack([onestep[k] - z[:, 3 + k] for k in range(H)], 1)                       # (N,H,192) one-step residuals
dg = np.stack([dec(g[k]) - dec(g[k + 1]) for k in range(H)], 1)                     # (N,H,2) impact in block px
imp = np.linalg.norm(dg, axis=-1); rl = np.linalg.norm(r, axis=-1); r1px = np.linalg.norm(np.stack([dec(onestep[k]) - dec(z[:, 3 + k]) for k in range(H)], 1), axis=-1)
tot = np.linalg.norm(dec(g[0]) - dec(g[H]), axis=-1)
# random-direction control: same-norm random residual at step k+1
rg = np.random.default_rng(0); imp_rand = []
for k in range(H):
    u = rg.standard_normal((N, 192)).astype(np.float32); u *= (rl[:, k] / np.linalg.norm(u, axis=1))[:, None]
    gr = roll_from(k, first=torch.as_tensor(z[:, 3 + k] + u, device=dev)); imp_rand.append(np.linalg.norm(dec(gr) - dec(g[k + 1]), axis=-1))
imp_rand = np.stack(imp_rand, 1)
rank = lambda x: np.argsort(np.argsort(x.ravel())).astype(float)
sp = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
flat = np.sort(imp.ravel())[::-1]; sum_vec_norm = np.linalg.norm(dg.sum(1), axis=-1)
res = {"set": SET, "N": int(N), "total_err_h15_px_mean": float(tot.mean()), "telescoping_check_max_abs": float(np.abs(dg.sum(1) - (dec(g[0]) - dec(g[H]))).max()),
 "spearman_impact_vs_onestep_latent_residual": sp(imp, rl), "spearman_impact_vs_onestep_readout_residual": sp(imp, r1px),
 "impact_share_top10pct_terms": float(flat[:len(flat) // 10].sum() / flat.sum()), "onestep_latent_sq_share_of_those_terms": float((rl.ravel()[np.argsort(-imp.ravel())[:len(flat) // 10]] ** 2).sum() / (rl ** 2).sum()),
 "impact_mean_by_k": imp.mean(0).tolist(), "onestep_latent_res_mean_by_k": rl.mean(0).tolist(),
 "actual_over_random_impact_median": float(np.median(imp / np.maximum(imp_rand, 1e-6))), "actual_over_random_impact_mean_ratio": float(imp.mean() / imp_rand.mean()),
 "cancellation_ratio_sum_of_norms_over_norm_of_sum": float(imp.sum(1).mean() / sum_vec_norm.mean())}
json.dump(res, open(ROOT / f"results/dwr_probe_{SET}.json", "w"), indent=1); print(json.dumps(res, indent=1))
np.savez_compressed(ROOT / f"results/dwr_probe_{SET}.npz", imp=imp, rl=rl, r1px=r1px, imp_rand=imp_rand, ep=ep)
