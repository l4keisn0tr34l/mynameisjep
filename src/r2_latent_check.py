"""R2 defect check: held-out latent MSE (one-step teacher-forced and free-run h=1..15) per head. -> results/r2_latent_check.json"""
import json, sys, importlib.util
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
I = load("idm_check"); HD = I.HD; T = I.T; dev = torch.device("cuda"); H = 15
g21, entries, z, a, state, epi, test = T.setup(); zt = torch.as_tensor(z[test], device=dev, dtype=torch.float32); at = torch.as_tensor(a[test], device=dev, dtype=torch.float32); N = len(zt); res = {}
for name in ["det_last", "detc_last", "detr_last", "detr15_last"]:
    m, _ = HD.load_model(name); mse = np.zeros(H)
    with torch.inference_mode():
        for st in range(0, N, 64):
            cur = zt[st:st + 64, :3]
            for t in range(H):
                p = m(cur, at[st:st + 64, t:t + 3])[:, -1]; mse[t] += ((p - zt[st:st + 64, 3 + t]) ** 2).mean(1).sum().item(); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
    res[name] = (mse / N).round(4).tolist()
(ROOT / "results/r2_latent_check.json").write_text(json.dumps(res, indent=1))
for k, v in res.items(): print(k, "h1", v[0], "h5", v[4], "h10", v[9], "h15", v[14])
