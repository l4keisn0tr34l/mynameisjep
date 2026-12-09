"""Q1b (docs/16): does official block excess concentrate where the world is chaotic (replay error)? Descriptive (replay gate failed)."""
import json, numpy as np
from scipy.stats import spearmanr
R = np.load("results/r4_test2_O_h15.npz"); rp = np.load("results/pc/job11/step1_replay.npz"); an = np.load("docs/pc_jobs/job11_data/test2_episodes.npz")["anchors"]
assert (an[:, 0] == R["epi"]).all(), "anchor order mismatch"
ex = R["err_mean"] - R["floor"]; rr = rp["err"][:, 2]; epi = R["epi"]; ue = np.unique(epi); idx = {u: np.flatnonzero(epi == u) for u in ue}
def stat(rows):
    e, r = ex[rows], rr[rows]; k = max(1, int(round(0.05 * len(r)))); top = np.argsort(-r)[:k]; pos = np.maximum(e, 0)
    return spearmanr(e, r)[0], pos[top].sum() / pos.sum(), e[top].mean(), e.mean()
pt = stat(np.arange(len(ex))); rng = np.random.default_rng(0); bs = np.array([stat(np.concatenate([idx[u] for u in rng.choice(ue, len(ue))])) for _ in range(1000)])
ci = np.percentile(bs, [2.5, 97.5], axis=0)
out = {"N": int(len(ex)), "spearman_excess_vs_replayerr": [float(pt[0]), ci[:, 0].tolist()], "share_of_positive_excess_in_top5pct_replay_err": [float(pt[1]), ci[:, 1].tolist(), "expected under no relation: 0.05"],
       "mean_excess_top5pct_replay": float(pt[2]), "mean_excess_all": float(pt[3]), "frac_excess_gt0": float((ex > 0).mean())}
# replay-faithful subset (replay err <= 8px, registered p90 bound)
m = rr <= 8; out["faithful_subset"] = {"n": int(m.sum()), "spearman": float(spearmanr(ex[m], rr[m])[0])}
# static vs moving at anchor
d = np.load("docs/pc_jobs/job11_data/test2_episodes.npz"); sp = np.array([np.linalg.norm(d[f"state_{int(e)}"][t, 2:4] - d[f"state_{int(e)}"][t - 1, 2:4]) for e, t in an]); st = sp < 0.05
out["static_block_at_anchor"] = {"frac": float(st.mean()), "mean_excess_static": float(ex[st].mean()), "mean_excess_moving": float(ex[~st].mean()), "share_positive_excess_static": float(np.maximum(ex[st], 0).sum() / np.maximum(ex, 0).sum())}
json.dump(out, open("results/q1b.json", "w"), indent=1); print(json.dumps(out, indent=1))
