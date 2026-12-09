"""Laptop-side export for JOB_12: test4 arrays, pool half-0 fit arrays, readout E weights (so the PC needs only heads.py + official_init.pt + pool)."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R
POOL = Path.home() / "ext_repos/lewm_cache/pool"; out = ROOT / "docs/pc_jobs/job12_data"
z, a, st, ep = R.get_set("test4"); np.savez_compressed(out / "test4.npz", z=z.astype(np.float16), a=a, st=st, ep=ep)
man = json.loads((POOL / "manifest.json").read_text()); tr = sorted(e["id"] for e in man["episodes"] if e["split"] == "train"); keep = set(sorted(set(tr[0::2]))[:150])
zp, ap, sp, epp = R.build_test2(POOL, keep=keep, seed=4401)[:4]; np.savez_compressed(out / "fit_pool_half0.npz", z=zp.astype(np.float16), a=ap.astype(np.float32), st=sp, ep=epp)
dec, hv = R.load("r3_score").readout_E(); net = dec.torch.__closure__
cl = {n: c.cell_contents for n, c in zip(dec.torch.__code__.co_freevars, dec.torch.__closure__)}
torch.save({"net": cl["net"].state_dict(), "mu": cl["mu_t"].cpu(), "sd": cl["sd_t"].cpu(), "holdout_mse": hv}, out / "readoutE.pt")
print("exported", z.shape, zp.shape, hv)
