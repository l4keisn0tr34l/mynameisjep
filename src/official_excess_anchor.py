"""Per-anchor block excess of the OFFICIAL model (probe = idm_check.probe seed 0, as in R2/R3-subspace), h=5,10,15 -> results/official_excess_anchor.npz. Frozen BEFORE JOB_7 results exist (docs/pc_jobs/JOB_7.md)."""
import sys, importlib.util
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
I = load("idm_check"); T = I.T; dev = torch.device("cuda")
g21, entries, z, a, state, epi, test = T.setup(); zt = torch.as_tensor(z[test], device=dev, dtype=torch.float32); at = torch.as_tensor(a[test], device=dev, dtype=torch.float32); s_t = state[test]
torch.manual_seed(0); dec, _ = I.probe(); off, _ = T.load("codex_gate20").load_model(); off.to(dev); out = []
with torch.inference_mode():
    for st in range(0, len(zt), 64):
        cur = zt[st:st + 64, :3]; o = []
        for t in range(15):
            p = off.predict(cur, off.action_encoder(at[st:st + 64, t:t + 3]))[:, -1]; o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
        out.append(torch.stack(o, 1))
fr = torch.cat(out).cpu().numpy(); ex = {}
be = lambda zz, ss: np.linalg.norm(dec(zz)[:, 2:4] - ss[:, 2:4], axis=1)
for h in (5, 10, 15): ex[f"h{h}"] = be(fr[:, h - 1], s_t[:, 2 + h, :5]) - be(z[test][:, 2 + h], s_t[:, 2 + h, :5])
early = np.linalg.norm(s_t[:, 4, 2:4] - s_t[:, 2, 2:4], axis=1) > 5.0
np.savez(ROOT / "results/official_excess_anchor.npz", epi=epi[test], early=early, **ex); print({k: float(v.mean()) for k, v in ex.items()}, "early frac", early.mean())
