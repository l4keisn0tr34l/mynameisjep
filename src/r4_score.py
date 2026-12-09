"""Scorer for docs/16: energy score of decoded block xy, spread/error, mean excess, non-degeneracy gate. Arms: O (official), E4, HG, FM(K=4,16), SF(K=1,4).
usage: venv_gpu/bin/python -I -B -u src/r4_score.py --set {gate21|test2} --arms O,E4,HG,FM4,SF1 [--M 4] -> results/r4_{set}.json
Fair energy-score estimator: ES = mean_i||X_i-y|| - sum_{i!=j}||X_i-X_j|| / (2 M (M-1)).  Anchors: test2 = 8 per episode, PCG64 seed 3302, t in [10, L-76]."""
import argparse, glob, json, sys, importlib.util
from math import pi
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
R3 = load("r3_train"); I = R3.I; HD = I.HD; T = I.T; dev = torch.device("cuda"); H = 15; S = 5
SF = load("sf_train"); DA = load("det_arms")
def build_test2(root=Path.home() / "ext_repos/lewm_cache/test2", keep=None, seed=3302):
    man = json.loads((root / "manifest.json").read_text()); eps = {e["id"]: e for e in man["episodes"]}; Z, A, ST, EP = [], [], [], []; rng = np.random.default_rng(seed)
    for f in sorted(glob.glob(str(root / "chunk_*.npz"))):
        with np.load(f) as d:
            ep = d["episode"]; b = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1, len(ep)]
            for i in range(len(b) - 1):
                sl = slice(b[i], b[i + 1]); L = b[i + 1] - b[i]; eid = int(ep[b[i]]); valid = np.arange(10, L - 75)
                if len(valid) == 0 or (keep is not None and eid not in keep): continue
                pick = rng.choice(valid, min(8, len(valid)), replace=False); z, a, s = d["z"][sl].astype(np.float32), d["action_scaled"][sl], d["state"][sl]
                for t in pick:
                    Z.append(z[t - 10:t + 76:5]); ST.append(s[t - 10:t + 76:5]); EP.append(eid)
                    A.append(np.stack([a[t - 10 + 5 * m:t - 10 + 5 * m + 5].reshape(-1) for m in range(17)]))
    return np.array(Z), np.array(A), np.array(ST), np.array(EP)
def get_set(name):
    if name == "test2": z, a, st, ep = build_test2(); return z, a.astype(np.float32), st, ep
    if name == "test4": z, a, st, ep = build_test2(Path.home() / "ext_repos/lewm_cache/test4", seed=3502); return z, a.astype(np.float32), st, ep
    if name == "test3": z, a, st, ep = build_test2(Path.home() / "ext_repos/lewm_cache/test3", seed=3402); return z, a.astype(np.float32), st, ep
    g21, entries, z, a, state, epi, test = T.setup(); return z[test], a[test], state[test], epi[test]
def load_arm(arm):
    CK = HD.CK
    if arm == "O":
        off, _ = T.load("codex_gate20").load_model(); off.to(dev).eval(); return ("det", [lambda c, a_: off.predict(c, off.action_encoder(a_))[:, -1]])
    if arm in ("OS", "PP"): return load_arm("O")
    if arm == "E4":
        fs = []; import os; base = int(os.environ.get("E4BASE", "0"))
        for s in range(base, base + 4):
            m = HD.Det().to(dev); m.load_state_dict(torch.load(CK / f"e4_s{s}_last.pt", map_location=dev)["model"]); m.eval(); fs.append(lambda c, a_, m=m: m(c, a_)[:, -1])
        return ("det", fs)
    if arm == "HG":
        m = DA.HGDet().to(dev); m.load_state_dict(torch.load(CK / "hg_last.pt", map_location=dev)["model"]); m.eval()
        def f(c, a_): mu, lv = m(c, a_, with_lv=True); return mu[:, -1] + torch.randn_like(mu[:, -1]) * (0.5 * lv[:, -1]).exp()
        return ("samp", [f])
    kind, K = arm[:2], int(arm[2:]); name = {"FM": "fm_matched", "SF": "sf_matched"}[kind]; ck = torch.load(CK / f"{name}_last.pt", map_location=dev)
    m = SF.FlowSF(ck["scale"].to(dev)).to(dev); m.load_state_dict(ck["model"]); m.eval()
    return ("samp", [lambda c, a_, m=m, K=K: m.sample(c, a_, K, torch.randn(len(c), 192, device=dev))])
def rollout(fns, zt, at, M, ctx_sigma=0.0):
    """returns (N, P, H, 192): P = number of paths (members for det ensembles; M samples otherwise)"""
    out = []; torch.manual_seed(0)
    with torch.inference_mode():
        for st in range(0, len(zt), 32):
            z0 = zt[st:st + 32, :3]; a0 = at[st:st + 32]; B = len(z0); paths = []
            reps = [(f, 1) for f in fns] if len(fns) > 1 else [(fns[0], M)]
            for f, r in reps:
                cur = z0.repeat_interleave(r, 0); a_ = a0.repeat_interleave(r, 0); o = []
                if ctx_sigma > 0: cur = cur + ctx_sigma * torch.randn_like(cur)
                for t in range(H):
                    p = f(cur, a_[:, t:t + 3]); o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
                paths.append(torch.stack(o, 1).reshape(B, r, H, -1))
            out.append(torch.cat(paths, 1).cpu())
    return torch.cat(out).numpy()
def energy_score(X, y):   # X (N,M,2) y (N,2)
    M = X.shape[1]; t1 = np.linalg.norm(X - y[:, None], axis=-1).mean(1)
    if M == 1: return t1
    pw = np.linalg.norm(X[:, :, None] - X[:, None], axis=-1).sum((1, 2)); return t1 - pw / (2 * M * (M - 1))
def tf_mse(arm, n=2560):
    """one-step teacher-forced latent MSE of one sample/member-mean vs the true next latent on pool-val windows (symmetric gate: within 10% of O)."""
    va = HD.Data("val"); gv = torch.Generator(device=dev).manual_seed(123); kind, fns = load_arm(arm); L = []
    with torch.no_grad():
        for _ in range(n // 256):
            zb, ab = va.batch(256, gv); ps = [f(zb[:, :3], ab[:, :3]) for f in fns] if len(fns) > 1 else [fns[0](zb[:, :3], ab[:, :3]) for _ in range(4)]; p = torch.stack(ps).mean(0) if kind == 'samp' or len(fns) > 1 else ps[0]; L.append(((p - zb[:, 3]) ** 2).mean().item())
    return float(np.mean(L))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="gate21"); ap.add_argument("--arms", default="O,FM4"); ap.add_argument("--M", type=int, default=4); a = ap.parse_args()
    z, aa, st, ep = get_set(a.set); N = len(z); zt = torch.as_tensor(z, device=dev, dtype=torch.float32); at = torch.as_tensor(aa, device=dev, dtype=torch.float32)
    decE, hv = R3.__dict__.get("readout_E", None) or load("r3_score").readout_E(); res = {"set": a.set, "N": int(N), "episodes": int(len(np.unique(ep))), "M": a.M, "readoutE_holdout_mse": hv}
    def dec(zz): return decE(zz.reshape(-1, 192)).reshape(*zz.shape[:-1], 5)
    floor = {h: np.linalg.norm(dec(z[:, 2 + h])[:, 2:4] - st[:, 2 + h, 2:4], axis=1) for h in (5, 10, 15)}
    res["floor_block"] = {f"h{h}": float(floor[h].mean()) for h in floor}; res["E_competent"] = bool(all(floor[h].mean() <= 4.0 for h in floor))
    bank = torch.as_tensor(T.pool_arrays("train")[0][::5], device=dev); res["arms"] = {}; per = {}
    def nn_dist(x): return torch.cat([torch.cdist(torch.as_tensor(x[i:i + 2048], device=dev), bank).min(1).values for i in range(0, len(x), 2048)]).cpu().numpy()
    real_nn = np.median(nn_dist(z[:, 17].astype(np.float32)))
    for arm in a.arms.split(","):
        kind, fns = load_arm(arm); fr = rollout(fns, zt, at, a.M, ctx_sigma=(0.3 if arm == "PP" else 0.0))
        if arm == "OS": SIG = {int(k): v for k, v in json.loads((ROOT / "results/r4_osigma.json").read_text())["sigma"].items()}
        P = fr.shape[1]; r = {"paths": int(P)}; per[arm] = {}
        for h in (5, 10, 15):
            Xl = fr[:, :, h - 1]; Xd = dec(Xl)[..., 2:4]
            if arm == "OS": Xd = Xd + SIG[h] * np.random.default_rng(h).standard_normal(Xd.shape)
            y = st[:, 2 + h, 2:4]; es = energy_score(Xd, y); mean_err = np.linalg.norm(Xd.mean(1) - y, axis=1)
            spread_z = np.sqrt(((Xl - Xl.mean(1, keepdims=True)) ** 2).sum(-1).mean(1)) if P > 1 else np.zeros(N); err_z = np.linalg.norm(Xl.mean(1) - z[:, 2 + h], axis=-1)
            r.setdefault("member_excess", {})[f"h{h}"] = float((np.linalg.norm(Xd - y[:, None], axis=-1) - floor[h][:, None]).mean()) if arm != "OS" else None
            r[f"h{h}"] = {"ES": float(es.mean()), "block_excess_of_mean": float((mean_err - floor[h]).mean()), "spread_over_err_latent": float(spread_z.mean() / err_z.mean()) if P > 1 else 0.0}
            per[arm][h] = es; np.savez_compressed(ROOT / f"results/r4_{a.set}_{arm}_h{h}.npz", ES=es, spread_block=(np.sqrt(((Xd - Xd.mean(1, keepdims=True)) ** 2).sum(-1).mean(1)) if P > 1 else np.zeros(N)), err_mean=mean_err, floor=floor[h], epi=ep)
        r["nn_dist_h15_over_real"] = float(np.median(nn_dist(fr[:, 0, 14].astype(np.float32))) / real_nn)
        r["h1_spread_over_err_latent"] = float((np.sqrt(((fr[:, :, 0] - fr[:, :, 0].mean(1, keepdims=True)) ** 2).sum(-1).mean(1)).mean()) / np.linalg.norm(fr[:, :, 0].mean(1) - z[:, 3], axis=-1).mean()) if P > 1 else 0.0
        r["onestep_tf_latent_mse"] = tf_mse(arm)
        res["arms"][arm] = r; print(arm, json.dumps(r)[:400], flush=True)
    rng = np.random.default_rng(0); ue = np.unique(ep); idx = {u: np.flatnonzero(ep == u) for u in ue}; res["contrasts"] = {}
    names = list(per)
    for i, A_ in enumerate(names):
        for B_ in names[i + 1:]:
            for h in (5, 10, 15):
                bs = []
                for _ in range(1000):
                    rows = np.concatenate([idx[u] for u in rng.choice(ue, len(ue))]); bs.append(1 - per[A_][h][rows].mean() / per[B_][h][rows].mean())
                res["contrasts"][f"{A_}_vs_{B_}/h{h}"] = {"improvement_of_first": float(1 - per[A_][h].mean() / per[B_][h].mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    (ROOT / f"results/r4_{a.set}.json").write_text(json.dumps(res, indent=1)); print("done")
if __name__ == "__main__": main()
