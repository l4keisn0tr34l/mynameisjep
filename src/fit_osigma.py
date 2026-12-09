"""O+sigma control arm (advisor, pre-freeze): fit constant isotropic-2D-Gaussian sigma_h on decoded block xy of the OFFICIAL rollout by minimising the energy score on POOL TRAIN half-0 anchors (episodes unseen by readout E: E trained on half-1 + val). Never fits on gate-21 or test2.
usage: venv_gpu/bin/python -I -B src/fit_osigma.py -> results/r4_osigma.json"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import r4_score as R
man = json.loads((Path.home() / "ext_repos/lewm_cache/pool/manifest.json").read_text()); tr = sorted(e["id"] for e in man["episodes"] if e["split"] == "train"); h0 = set(tr[0::2]); keep = set(list(sorted(h0))[:150])
z, aa, st, ep = R.build_test2(Path.home() / "ext_repos/lewm_cache/pool", keep=keep, seed=4401); print("pool half-0 anchors", len(z), "episodes", len(np.unique(ep)))
decE, hv = R.load("r3_score").readout_E(); dec = lambda zz: decE(zz.reshape(-1, 192)).reshape(*zz.shape[:-1], 5)
zt = torch.as_tensor(z, device=R.dev, dtype=torch.float32); at = torch.as_tensor(aa, device=R.dev, dtype=torch.float32); _, fo = R.load_arm("O"); fr = R.rollout(fo, zt, at, 1)
res = {"n_anchors": int(len(z)), "episodes": int(len(np.unique(ep))), "sigma": {}, "ES_at_sigma": {}, "ES_sigma0": {}}; grid = np.arange(0, 40.01, 0.5); rng = np.random.default_rng(0)
for h in (5, 10, 15):
    mu = dec(fr[:, 0, h - 1])[:, 2:4]; y = st[:, 2 + h, 2:4]; es = []
    for sg in grid:
        X = mu[:, None] + sg * rng.standard_normal((len(mu), 64, 2)); es.append(R.energy_score(X, y).mean())
    k = int(np.argmin(es)); res["sigma"][str(h)] = float(grid[k]); res["ES_at_sigma"][str(h)] = float(es[k]); res["ES_sigma0"][str(h)] = float(es[0]); print(h, "sigma*", grid[k], "ES", es[k], "ES(sigma=0)", es[0])
(ROOT / "results/r4_osigma.json").write_text(json.dumps(res, indent=1))
