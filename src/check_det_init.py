"""advisor check: Det / HGDet built from official_init.pt (zero updates) must reproduce the official predictor's 15-step rollout on gate-21 anchors."""
import sys, importlib.util, torch, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import r4_score as R
z, aa, st, ep = R.get_set("gate21"); zt = torch.as_tensor(z, device=R.dev, dtype=torch.float32); at = torch.as_tensor(aa, device=R.dev, dtype=torch.float32)
_, fo = R.load_arm("O"); d = R.DA.load_official(R.HD.Det().to(R.dev)).eval(); h = R.DA.load_official(R.DA.HGDet().to(R.dev)).eval()
ro = R.rollout(fo, zt, at, 1); rd = R.rollout([lambda c, a_: d(c, a_)[:, -1]], zt, at, 1); rh = R.rollout([lambda c, a_: h(c, a_)[:, -1]], zt, at, 1)
print("max|Det-O| over 15-step rollout:", float(np.abs(ro - rd).max()), " max|HGDet-O|:", float(np.abs(ro - rh).max()), " scale of latents:", float(np.abs(ro).mean()))
