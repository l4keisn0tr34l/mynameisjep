"""R2 (docs/11_prereg_lewm_jacobian.md): decoded block/agent/angle excess over the true-latent floor for det/detc/detr/detr15 heads.
usage: venv_gpu/bin/python -I -B -u src/r2_score.py -> results/r2_score.json"""
import json, sys
from math import pi
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import importlib.util
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
I = load("idm_check"); HD = I.HD; T = I.T; dev = torch.device("cuda"); H = 15
ARMS = ["det_last", "detc_last", "detr_last", "detr15_last"]

def main():
    g21, entries, z, a, state, epi, test = T.setup(); zt = torch.as_tensor(z[test], device=dev, dtype=torch.float32); at = torch.as_tensor(a[test], device=dev, dtype=torch.float32)
    s_t = state[test]; epi_t = epi[test]; N = len(zt); decode, _ = I.probe(); res = {"n_anchors": int(N)}
    def errs(zz, ss):
        d = decode(zz) - ss; d[:, 4] = (d[:, 4] + pi) % (2 * pi) - pi
        return np.linalg.norm(d[:, 0:2], axis=1), np.linalg.norm(d[:, 2:4], axis=1), np.abs(np.degrees(d[:, 4]))
    floor = {h: errs(z[test][:, 2 + h], s_t[:, 2 + h, :5]) for h in (5, 10, 15)}
    runs = {}
    model_off, _ = T.load("codex_gate20").load_model(); model_off.to(dev)
    def run(step_fn):
        out = []
        with torch.inference_mode():
            for st in range(0, N, 64):
                cur = zt[st:st + 64, :3]; o = []
                for t in range(H):
                    p = step_fn(cur, at[st:st + 64, t:t + 3]); o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
                out.append(torch.stack(o, 1))
        return torch.cat(out).cpu().numpy()
    runs["official"] = run(lambda c, a_: model_off.predict(c, model_off.action_encoder(a_))[:, -1])
    for name in ARMS:
        try: m, ck = HD.load_model(name)
        except FileNotFoundError: res[name] = "missing"; continue
        runs[name] = run(lambda c, a_, m=m: m(c, a_)[:, -1])
    ex = {}
    for name, fr in runs.items():
        ex[name] = {}; res[name] = {}
        for h in (5, 10, 15):
            e = errs(fr[:, h - 1], s_t[:, 2 + h, :5]); f = floor[h]; ex[name][h] = e[1] - f[1]
            res[name][f"h{h}"] = {"agent_excess": float((e[0] - f[0]).mean()), "block_excess": float((e[1] - f[1]).mean()), "angle_excess": float((e[2] - f[2]).mean()),
                                  "block_excess_quadrature": float(np.sqrt(max((e[1] ** 2).mean() - (f[1] ** 2).mean(), 0))), "block_err": float(e[1].mean()), "block_floor": float(f[1].mean())}
    if "detr15_last" in ex and "detc_last" in ex:
        rng = np.random.default_rng(0); eps = np.unique(epi_t); idx = {e: np.flatnonzero(epi_t == e) for e in eps}
        for ref, arm in (("detc_last", "detr15_last"), ("detc_last", "detr_last")):
            for h in (5, 10, 15):
                red = []
                for _ in range(1000):
                    rows = np.concatenate([idx[e] for e in rng.choice(eps, len(eps))]); red.append(1 - ex[arm][h][rows].mean() / ex[ref][h][rows].mean())
                pt = 1 - ex[arm][h].mean() / ex[ref][h].mean(); ci = [float(np.percentile(red, 2.5)), float(np.percentile(red, 97.5))]
                res.setdefault("reduction_vs_detc", {})[f"{arm}/h{h}"] = {"point": float(pt), "ci95": ci}
        r = res["reduction_vs_detc"]["detr15_last/h15"]
        res["R2_verdict"] = "correctable" if (r["point"] >= 0.20 and r["ci95"][0] > 0) else ("not correctable" if r["ci95"][1] < 0.10 else "inconclusive")
    (ROOT / "results/r2_score.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
if __name__ == "__main__": main()
