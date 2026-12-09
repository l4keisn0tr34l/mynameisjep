import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R
man = json.loads((Path.home() / "ext_repos/lewm_cache/pool/manifest.json").read_text()); tr = sorted(e["id"] for e in man["episodes"] if e["split"] == "train"); keep = set(sorted(set(tr[0::2]))[:150])
sets = {"pool_half0 (build_test2 on pool)": R.build_test2(Path.home() / "ext_repos/lewm_cache/pool", keep=keep, seed=4401)[:4], "test2": R.get_set("test2"), "gate21": R.get_set("gate21")}
_, fo = R.load_arm("O"); decE, _ = R.load("r3_score").readout_E()
for n, (z, aa, st, ep) in sets.items():
    zt = torch.as_tensor(z, device=R.dev, dtype=torch.float32); at = torch.as_tensor(aa, device=R.dev, dtype=torch.float32); fr = R.rollout(fo, zt, at, 1)
    one = [((fr[:, 0, h - 1] - z[:, 2 + h]) ** 2).mean() for h in (1, 2, 5, 10, 15)]
    d = lambda zz: decE(zz.reshape(-1, 192)).reshape(*zz.shape[:-1], 5)
    fl = np.linalg.norm(d(z[:, 17])[:, 2:4] - st[:, 17, 2:4], axis=1).mean(); e15 = np.linalg.norm(d(fr[:, 0, 14])[:, 2:4] - st[:, 17, 2:4], axis=1).mean()
    mv = np.linalg.norm(st[:, 17, 2:4] - st[:, 2, 2:4], axis=1).mean()
    print(f"{n}: N={len(z)} latent MSE at h=1,2,5,10,15 = {[round(float(x),4) for x in one]}; block floor15 {fl:.2f}; block err15 {e15:.2f}; mean block displacement 2->17 {mv:.1f}")
