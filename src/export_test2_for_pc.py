"""Export test2 episodes (state, raw action) and the anchor list (same selection as r4_score.build_test2) for the PC simulator jobs (JOB_7 format)."""
import glob, json
from pathlib import Path
import numpy as np
root = Path.home() / "ext_repos/lewm_cache/test2"; rng = np.random.default_rng(3302); out = {}; anchors = []
for f in sorted(glob.glob(str(root / "chunk_*.npz"))):
    with np.load(f) as d:
        ep = d["episode"]; b = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1, len(ep)]
        for i in range(len(b) - 1):
            sl = slice(b[i], b[i + 1]); L = b[i + 1] - b[i]; eid = int(ep[b[i]]); valid = np.arange(10, L - 75)
            if len(valid) == 0: continue
            pick = rng.choice(valid, min(8, len(valid)), replace=False)
            out[f"state_{eid}"] = d["state"][sl].astype(np.float32); out[f"action_{eid}"] = d["action"][sl].astype(np.float32); out[f"step_{eid}"] = d["step"][sl]
            anchors += [(eid, int(t)) for t in pick]
out["anchors"] = np.array(anchors, dtype=np.int64); Path("docs/pc_jobs/job11_data").mkdir(exist_ok=True); np.savez_compressed("docs/pc_jobs/job11_data/test2_episodes.npz", **out)
print(len(anchors), "anchors", len([k for k in out if k.startswith("state_")]), "episodes")
