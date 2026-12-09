"""Laptop side of JOB_13 (shadowing decomposition): decoded block trajectories (x, y, angle) at model steps h=1..15 for 400 test2 anchors.
Rows: O | E4 m0, m1 | SF1 s0, s1 | FM4 s0, s1 | PP s0, s1 | SVUT +v1, -v1 | TRUE_LATENT (readout of the true future latents) | TRUE_RW (true states + random walk, raw h15 error matched to O)"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R, sv_check as SV
z, aa, st, ep = R.get_set("test2"); an = np.load(ROOT / "docs/pc_jobs/job11_data/test2_episodes.npz")["anchors"]; assert len(an) == len(z) and (an[:, 0] == ep).all()
sel = np.sort(np.random.default_rng(1313).choice(len(z), 400, replace=False)); z, aa, st = z[sel], aa[sel], st[sel]
zt, at = torch.as_tensor(z, device=R.dev), torch.as_tensor(aa, device=R.dev)
decE, _ = R.load("r3_score").readout_E()
def dec3(x): o = decE(np.asarray(x, np.float32).reshape(-1, 192)); return o[:, 2:5].reshape(*np.shape(x)[:-1], 3)   # block x, y, angle
rows, names = [], []
def add(fr, k, name): rows.append(dec3(fr[:, k])); names.append(name)
fr = R.rollout(R.load_arm("O")[1], zt, at, 1); add(fr, 0, "O")
fr = R.rollout(R.load_arm("E4")[1], zt, at, 4); add(fr, 0, "E4_m0"); add(fr, 1, "E4_m1")
for arm in ("SF1", "FM4"):
    fr = R.rollout(R.load_arm(arm)[1], zt, at, 4); add(fr, 0, f"{arm}_s0"); add(fr, 1, f"{arm}_s1")
fr = R.rollout(R.load_arm("O")[1], zt, at, 4, ctx_sigma=0.3); add(fr, 0, "PP_s0"); add(fr, 1, "PP_s1")
V, _ = SV.sv_dirs(zt, at); eps = json.loads((ROOT / "results/sv_check.json").read_text())["selected"]["SVUT"]
fr = SV.run_members(zt, at, SV.make_sv(V, float(eps))); add(fr, 0, "SVUT_p1"); add(fr, 1, "SVUT_m1")
rows.append(dec3(z[:, 3:18])); names.append("TRUE_LATENT")
truth = st[:, 3:18, 2:5].astype(np.float64); errO = np.linalg.norm(rows[0][:, 14, :2] - truth[:, 14, :2], axis=1).mean()
rg = np.random.default_rng(7); steps = rg.standard_normal((len(z), 15, 2)); rw = np.cumsum(steps, 1)
scale = errO / np.linalg.norm(rw[:, 14], axis=1).mean(); trw = truth.copy(); trw[:, :, :2] += scale * rw; rows.append(trw); names.append("TRUE_RW")
T = np.stack(rows, 1).astype(np.float32)
np.savez_compressed(ROOT / "docs/pc_jobs/job13_data/trajs.npz", anchor_index=sel, names=np.array(names), traj=T, truth=truth.astype(np.float32))
print(names, T.shape, "O raw h15", errO, "rw step scale", scale)
for i, n in enumerate(names): print(n, "raw h15 block err", np.linalg.norm(T[:, i, 14, :2] - truth[:, 14, :2], axis=1).mean().round(2))
