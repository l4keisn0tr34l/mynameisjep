"""Inference-only test of the 'predictability bias' hypothesis (descriptive): is the official LeWM latent a less precise description of the PRESENT state exactly where the simulator says the future is most sensitive?
Per test2 anchor: present-state readout error (readout E on the true latent at anchor time t vs simulator state) vs simulator divergence D (sigma x1) at h=5/10/15; partial Spearman controlling for agent-block distance (occlusion/visual-difficulty proxy), block speed, agent speed."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R
z, aa, st, ep = R.get_set("test2"); decE, _ = R.load("r3_score").readout_E()
an = np.load(ROOT / "docs/pc_jobs/job11_data/test2_episodes.npz")["anchors"]; assert (an[:, 0] == ep).all()
d = decE(np.asarray(z[:, 2], dtype=np.float32)); blk_err = np.linalg.norm(d[:, 2:4] - st[:, 2, 2:4], axis=1); ag_err = np.linalg.norm(d[:, 0:2] - st[:, 2, 0:2], axis=1)
ref = np.load(ROOT / "results/pc/job11/ref_ensemble_sigma1.0.npz"); D = ref["D"].mean(1)   # (N,3)
dist = np.linalg.norm(st[:, 2, 0:2] - st[:, 2, 2:4], axis=1); bsp = np.linalg.norm(st[:, 2, 2:4] - st[:, 1, 2:4], axis=1); asp = np.linalg.norm(st[:, 2, 0:2] - st[:, 1, 0:2], axis=1)
rank = lambda x: np.argsort(np.argsort(x)).astype(float)
def resid(y, C): X = np.c_[np.ones(len(y)), C]; return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
def ps(a, b, C): return float(np.corrcoef(resid(rank(a), C), resid(rank(b), C))[0, 1])
C = np.c_[rank(dist), rank(bsp), rank(asp)]; ue = np.unique(ep); idx = {u: np.flatnonzero(ep == u) for u in ue}; rg = np.random.default_rng(0); boots = [np.concatenate([idx[u] for u in rg.choice(ue, len(ue))]) for _ in range(500)]
out = {"present_block_readout_err_mean": float(blk_err.mean())}
for hi, h in enumerate((5, 10, 15)):
    Dh = D[:, hi]; out[f"h{h}"] = {"spearman_blockerr_D": float(np.corrcoef(rank(blk_err), rank(Dh))[0, 1]), "partial": ps(blk_err, Dh, C), "partial_ci": np.percentile([ps(blk_err[b], Dh[b], C[b]) for b in boots], [2.5, 97.5]).tolist(),
                         "partial_agenterr_D": ps(ag_err, Dh, C)}
q = np.quantile(D[:, 2], [0.25, 0.75]); out["block_err_by_D15_quartile"] = {"low": float(blk_err[D[:, 2] <= q[0]].mean()), "high": float(blk_err[D[:, 2] >= q[1]].mean())}
json.dump(out, open(ROOT / "results/bias_probe.json", "w"), indent=1); print(json.dumps(out, indent=1))
