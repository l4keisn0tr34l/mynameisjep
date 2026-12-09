"""Follow-up to Check 1 (descriptive, after the verdict): are the SVUT gains an artefact of choosing directions with the same readout E used for scoring?
Directions from an INDEPENDENT readout (probe A: different architecture, trained on pool train-half-0) ; eps refit on pool half-0 ; scored on test4 with readout E. -> results/sv_probeA.json"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import sv_check as C
R3 = C.R.load("r3_train"); netA, muA, sdA = R3.probe_A(); muA_t, sdA_t = [torch.as_tensor(x, device=C.dev, dtype=torch.float32) for x in (muA, sdA)]
C.dec_t = lambda zz: netA((zz - muA_t) / sdA_t)[:, 2:4] * 100.0
man = json.loads((C.POOL / "manifest.json").read_text()); tr = sorted(e["id"] for e in man["episodes"] if e["split"] == "train"); keep = set(sorted(set(tr[0::2]))[:150])
zp, ap, sp_, ep_ = C.R.build_test2(C.POOL, keep=keep, seed=4401)[:4]; zpt, apt = C.prep(zp, ap); V, S = C.sv_dirs(zpt, apt); res = {"fit": {}}
for e in (0.25, 0.5, 1, 2): res["fit"][str(e)] = float(C.es_h(C.run_members(zpt, apt, C.make_sv(V, e)), sp_, 15).mean())
eps = float(min(res["fit"], key=lambda g: res["fit"][g])); res["eps"] = eps
z4, a4, s4, e4 = C.R.get_set("test4"); z4t, a4t = C.prep(z4, a4); V4, _ = C.sv_dirs(z4t, a4t); fr = C.run_members(z4t, a4t, C.make_sv(V4, eps))
res["test4"] = {f"h{h}": float(C.es_h(fr, s4, h).mean()) for h in (5, 10, 15)}; np.save(ROOT / "results/sv_probeA_es15.npy", C.es_h(fr, s4, 15))
(ROOT / "results/sv_probeA.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
