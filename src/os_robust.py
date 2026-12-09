"""Robustness of the headline (advisor): (1) oracle-sigma O+sigma on test2 (best constant sigma per horizon, descriptive upper bound for the trivial control);
(2) EM+sigma = E4 ensemble-MEAN decoded xy + constant isotropic noise (sigma fitted on pool half-0 as for OS, and oracle on test2) to decompose E4's gain into mean vs state-dependent spread.
Also paired bootstrap of ES(E4) vs these controls at M=4 (fair estimator)."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R
decE, _ = R.load("r3_score").readout_E(); dec = lambda zz: decE(zz.reshape(-1, 192)).reshape(*zz.shape[:-1], 5)
_, fo = R.load_arm("O"); _, f4 = R.load_arm("E4")
man = json.loads((Path.home() / "ext_repos/lewm_cache/pool/manifest.json").read_text()); tr = sorted(e["id"] for e in man["episodes"] if e["split"] == "train"); keep = set(sorted(set(tr[0::2]))[:150])
def xy(z, aa):
    zt = torch.as_tensor(z, device=R.dev, dtype=torch.float32); at = torch.as_tensor(aa, device=R.dev, dtype=torch.float32)
    O = R.rollout(fo, zt, at, 1); E = R.rollout(f4, zt, at, 4); return {h: (dec(O[:, 0, h - 1])[:, 2:4], dec(E[:, :, h - 1])[..., 2:4].mean(1)) for h in (5, 10, 15)}
grid = np.arange(0, 40.01, 0.5); rng = np.random.default_rng(1)
def best(mu, y):
    es = [R.energy_score(mu[:, None] + s * rng.standard_normal((len(mu), 64, 2)), y).mean() for s in grid]; k = int(np.argmin(es)); return float(grid[k]), float(es[k])
zp, ap, sp_, ep_ = R.build_test2(Path.home() / "ext_repos/lewm_cache/pool", keep=keep, seed=4401)[:4]; P = xy(zp, ap)
z2, a2, s2, e2 = R.get_set("test2"); T2 = xy(z2, a2); res = {}
E4 = {h: np.load(ROOT / f"results/r4_test2_E4_h{h}.npz")["ES"] for h in (5, 10, 15)}
ue = np.unique(e2); idx = {u: np.flatnonzero(e2 == u) for u in ue}; bg = np.random.default_rng(0); boots = [np.concatenate([idx[u] for u in bg.choice(ue, len(ue))]) for _ in range(500)]
for h in (5, 10, 15):
    y = s2[:, 2 + h, 2:4]; yp = sp_[:, 2 + h, 2:4]; res[f"h{h}"] = {}
    for name, k in (("OS", 0), ("EMS", 1)):
        sfit, _ = best(P[h][k], yp); sor, esor = best(T2[h][k], y)
        X = T2[h][k][:, None] + sfit * np.random.default_rng(7).standard_normal((len(y), 4, 2)); es_fit = R.energy_score(X, y)
        Xo = T2[h][k][:, None] + sor * np.random.default_rng(8).standard_normal((len(y), 4, 2)); es_or = R.energy_score(Xo, y)
        res[f"h{h}"][name] = {"sigma_fit_pool": sfit, "ES_M4_poolsigma": float(es_fit.mean()), "sigma_oracle_test2": sor, "ES_M4_oracle": float(es_or.mean()), "ES_M64_oracle": esor,
            "E4_improvement_vs_poolsigma": float(1 - E4[h].mean() / es_fit.mean()), "E4_vs_poolsigma_ci": [float(np.percentile([1 - E4[h][b].mean() / es_fit[b].mean() for b in boots], q)) for q in (2.5, 97.5)],
            "E4_improvement_vs_oracle": float(1 - E4[h].mean() / es_or.mean()), "E4_vs_oracle_ci": [float(np.percentile([1 - E4[h][b].mean() / es_or[b].mean() for b in boots], q)) for q in (2.5, 97.5)]}
    res[f"h{h}"]["E4_ES"] = float(E4[h].mean())
json.dump(res, open(ROOT / "results/os_robust.json", "w"), indent=1); print(json.dumps(res, indent=1))
