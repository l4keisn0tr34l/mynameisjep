"""R3 scoring (docs/11): independent readout E (different architecture, trained on train-half-1 + pool val (disjoint from probe A's train-half-0)) ; official vs arms a/b/c block/agent/angle excess over E's true-latent floor.
usage: venv_gpu/bin/python -I -B -u src/r3_score.py -> results/r3_score.json"""
import json, sys, importlib.util
from math import pi
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
R3 = load("r3_train"); I = load("idm_check"); HD = I.HD; T = I.T; dev = torch.device("cuda"); H = 15
def readout_E():
    _, (X1, Y1, e1) = R3.halves(); Xv, Yv, ev = T.pool_arrays("val"); X = np.concatenate([X1, Xv]); Y = np.concatenate([Y1, Yv]); es = np.concatenate([e1, ev]); targ = np.concatenate([Y[:, :4] / 100.0, np.sin(Y[:, 4:5]), np.cos(Y[:, 4:5])], 1).astype(np.float32)
    ue = np.unique(es); rng = np.random.default_rng(0); ho = set(rng.choice(ue, max(1, len(ue) // 6), replace=False)); m = np.array([e in ho for e in es])
    mu, sd = X[~m].mean(0), X[~m].std(0) + 1e-6; f = lambda x: torch.as_tensor((x - mu) / sd, device=dev, dtype=torch.float32)
    torch.manual_seed(7); net = torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.LayerNorm(512), torch.nn.SiLU(), torch.nn.Dropout(0.1), torch.nn.Linear(512, 512), torch.nn.LayerNorm(512), torch.nn.SiLU(), torch.nn.Dropout(0.1), torch.nn.Linear(512, 512), torch.nn.SiLU(), torch.nn.Linear(512, 6)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); Xt, Yt, Xh, Yh = f(X[~m]), torch.as_tensor(targ[~m], device=dev), f(X[m]), torch.as_tensor(targ[m], device=dev); best, bs = 1e9, None
    for ep in range(80):
        net.train(); perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 512):
            j = perm[i:i + 512]; l = ((net(Xt[j]) - Yt[j]) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = ((net(Xh) - Yh) ** 2).mean().item()
        if v < best: best, bs = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(bs); net.eval()
    def decode(zz):
        with torch.no_grad(): o = net(f(zz)).cpu().numpy()
        return np.concatenate([o[:, :4] * 100.0, np.arctan2(o[:, 4:5], o[:, 5:6])], 1)
    mu_t, sd_t = torch.as_tensor(mu, device=dev, dtype=torch.float32), torch.as_tensor(sd, device=dev, dtype=torch.float32)
    def decode_t(zz):   # differentiable block-xy readout (px) for tangent-linear analysis (docs/19)
        return net((zz - mu_t) / sd_t)[:, 2:4] * 100.0
    decode.torch = decode_t
    return decode, best
def main():
    g21, entries, z, a, state, epi, test = T.setup(); zt = torch.as_tensor(z[test], device=dev, dtype=torch.float32); at = torch.as_tensor(a[test], device=dev, dtype=torch.float32); N = len(zt); s_t = state[test]; epi_t = epi[test]
    decE, hv = readout_E(); netA, muA, sdA = R3.probe_A()
    def decA(zz):
        with torch.no_grad(): o = netA((torch.as_tensor(zz, device=dev, dtype=torch.float32) - muA) / sdA).cpu().numpy()
        return np.concatenate([o[:, :4] * 100.0, np.arctan2(o[:, 4:5], o[:, 5:6])], 1)
    decF, _ = I.probe(); res = {"readoutE_holdout_mse": hv, "n_anchors": int(N)}
    def errs(dec, zz, ss):
        d = dec(zz) - ss; d[:, 4] = (d[:, 4] + pi) % (2 * pi) - pi; return np.linalg.norm(d[:, 0:2], axis=1), np.linalg.norm(d[:, 2:4], axis=1), np.abs(np.degrees(d[:, 4]))
    floor = {h: errs(decE, z[test][:, 2 + h], s_t[:, 2 + h, :5]) for h in (5, 10, 15)}; floorA = {h: errs(decF, z[test][:, 2 + h], s_t[:, 2 + h, :5]) for h in (5, 10, 15)}
    res["floor_block_E_vs_A"] = {f"h{h}": [float(floor[h][1].mean()), float(floorA[h][1].mean())] for h in floor}
    res["E_competent"] = bool(all(floor[h][1].mean() <= 4.0 for h in floor))
    off, _ = T.load("codex_gate20").load_model(); off.to(dev); runs = {}
    def run(fn):
        out = []
        with torch.inference_mode():
            for st in range(0, N, 64):
                cur = zt[st:st + 64, :3]; o = []
                for t in range(H):
                    p = fn(cur, at[st:st + 64, t:t + 3]); o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
                out.append(torch.stack(o, 1))
        return torch.cat(out).cpu().numpy()
    runs["official"] = run(lambda c, a_: off.predict(c, off.action_encoder(a_))[:, -1])
    for arm in "abc":
        p = HD.CK / f"r3{arm}_last.pt"
        if not p.exists(): continue
        m = HD.Det().to(dev); m.load_state_dict(torch.load(p, map_location=dev)["model"]); m.eval(); runs[f"r3{arm}"] = run(lambda c, a_, m=m: m(c, a_)[:, -1])
    ex = {}
    for name, fr in runs.items():
        ex[name] = {}; res[name] = {}
        for h in (5, 10, 15):
            e = errs(decE, fr[:, h - 1], s_t[:, 2 + h, :5]); f = floor[h]; eA = errs(decA, fr[:, h - 1], s_t[:, 2 + h, :5]); fA = errs(decA, z[test][:, 2 + h], s_t[:, 2 + h, :5]); ex[name][h] = {"block": e[1] - f[1], "agent": e[0] - f[0], "angle": e[2] - f[2]}
            res[name][f"h{h}"] = {"block_excess_E": float(ex[name][h]["block"].mean()), "agent_excess_E": float(ex[name][h]["agent"].mean()), "angle_excess_E": float(ex[name][h]["angle"].mean()), "block_excess_probeA": float((eA[1] - fA[1]).mean())}
    rng = np.random.default_rng(0); eps = np.unique(epi_t); idx = {e: np.flatnonzero(epi_t == e) for e in eps}; ci = {}
    for arm in ("r3b", "r3c"):
        for ref in ("r3a", "official"):
            if arm not in ex or ref not in ex: continue
            for h in (5, 10, 15):
                red = []
                for _ in range(1000):
                    rows = np.concatenate([idx[e] for e in rng.choice(eps, len(eps))]); red.append(1 - ex[arm][h]["block"][rows].mean() / ex[ref][h]["block"][rows].mean())
                pt = 1 - ex[arm][h]["block"].mean() / ex[ref][h]["block"].mean(); ci[f"{arm}_vs_{ref}/h{h}"] = {"point": float(pt), "ci95": [float(np.percentile(red, 2.5)), float(np.percentile(red, 97.5))]}
    res["reduction"] = ci
    for arm in ("r3b", "r3c"):
        r = ci.get(f"{arm}_vs_r3a/h15")
        if r: res[f"verdict_{arm}"] = ("helps" if (r["point"] >= 0.15 and r["ci95"][0] > 0) else ("does not help" if r["ci95"][1] < 0.08 else "inconclusive")) if res["E_competent"] else "readout E not competent: unassessed"
    (ROOT / "results/r3_score.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
if __name__ == "__main__": main()
