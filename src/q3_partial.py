"""Q3 refinements (advisor): partial Spearman(spread, D15 | contact stratum, block speed); decoded spread/error split by early-contact vs static anchors per arm. Descriptive."""
import json, numpy as np
R = "results/"; d = np.load("docs/pc_jobs/job11_data/test2_episodes.npz"); an = d["anchors"]
sp = np.array([np.linalg.norm(d[f"state_{int(e)}"][t, 2:4] - d[f"state_{int(e)}"][t - 1, 2:4]) for e, t in an]); ref = np.load(R + "pc/job11/ref_ensemble_sigma1.0.npz"); early = ref["early"].astype(float); D15 = ref["D"][:, :, 2].mean(1)
rank = lambda x: np.argsort(np.argsort(x)).astype(float)
def resid(y, X): X = np.c_[np.ones(len(y)), X]; return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
def partial(a, b, C): return float(np.corrcoef(resid(rank(a), C), resid(rank(b), C))[0, 1])
epi = np.load(R + "r4_test2_O_h15.npz")["epi"]; ue = np.unique(epi); idx = {u: np.flatnonzero(epi == u) for u in ue}; rg = np.random.default_rng(0); boots = [np.concatenate([idx[u] for u in rg.choice(ue, len(ue))]) for _ in range(300)]
C = np.c_[early, rank(sp), (sp < 0.05).astype(float)]; out = {}
E15 = np.load(R + "r4_test2_O_h15.npz")["err_mean"] - np.load(R + "r4_test2_O_h15.npz")["floor"]
out["error_vs_D15_partial"] = {"point": partial(E15, D15, C), "ci95": np.percentile([partial(E15[b], D15[b], C[b]) for b in boots], [2.5, 97.5]).tolist()}
for arm in ("E4", "HG", "FM4", "SF1", "SF4", "PP"):
    z = np.load(R + f"r4_test2_{arm}_h15.npz"); s = z["spread_block"]; e = z["err_mean"]
    out[arm] = {"partial_spearman_spread_D15": partial(s, D15, C), "ci95": np.percentile([partial(s[b], D15[b], C[b]) for b in boots], [2.5, 97.5]).tolist(),
                "spread_over_err_block_early": float(s[early == 1].mean() / e[early == 1].mean()), "spread_over_err_block_static": float(s[early == 0].mean() / e[early == 0].mean()), "spread_over_err_block_all": float(s.mean() / e.mean())}
json.dump(out, open(R + "q3_partial.json", "w"), indent=1)
for k, v in out.items(): print(k, {a: (round(b, 3) if isinstance(b, float) else [round(x, 3) for x in b]) for a, b in v.items()})
