"""D4-D7 (docs/11_prereg_lewm_jacobian.md). usage: diag_lewm_tests.py d4 d5 d6 d7"""
import importlib.util, json, sys, glob
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; CACHE = Path.home() / "ext_repos/lewm_cache/gate21"; POOL = Path.home() / "ext_repos/lewm_cache/pool"; H = 15
OUT = ROOT / "results/diag_lewm_tests.json"
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def save(key, val):
    d = json.loads(OUT.read_text()) if OUT.exists() else {}; d[key] = val; OUT.write_text(json.dumps(d, indent=1))
def setup():
    g21 = load("codex_gate21"); man = json.loads((CACHE / "manifest.json").read_text()); entries = []
    for ep in man["episodes"]:
        with np.load(CACHE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as d: entries.append((ep, dict(d.items())))
    z, a, state, epi, _ = g21.contexts(entries)
    split = {e["id"]: e["split"] for e, _ in entries}; test = np.array([split[i] == "test" for i in epi])
    return g21, entries, z, a, state, epi, test
def spear(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
def d4(z, epi):
    d = np.load(Path.home() / "ext_repos/lewm_cache/diag_jac.npz"); free, tf = d["free"], d["tf"]
    e10 = (np.linalg.norm(free[:, 9], axis=-1)) ** 2; top = np.argsort(-e10)[: len(e10) // 10]; rest = np.setdiff1d(np.arange(len(e10)), top)
    eps2 = (np.linalg.norm(tf[:, :10], axis=-1)) ** 2          # (N,10)
    share = eps2.max(1) / eps2.sum(1)
    from math import erf, sqrt
    rho = spear(e10, np.sqrt(eps2.max(1)))
    eps_top = epi[top]; ids, counts = np.unique(eps_top, return_counts=True); order = np.argsort(-counts)
    res = {"top_anchors": int(len(top)), "median_max_share_top": float(np.median(share[top])), "median_max_share_rest": float(np.median(share[rest])),
           "spearman_err10_vs_max_eps": rho, "distinct_episodes_in_top": int(len(ids)), "episodes_total": int(len(np.unique(epi))),
           "share_top5_episodes": float(counts[order][:5].sum() / counts.sum()), "top_energy_share": float(e10[top].sum() / e10.sum())}
    print("D4", res); save("d4", res)
def d5(z, a, epi):
    dev = torch.device("cuda"); model, _ = load("codex_gate20").load_model(); model.to(dev); torch.set_float32_matmul_precision("highest")
    zt = torch.as_tensor(z, device=dev); at = torch.as_tensor(a, device=dev); N = len(z); g = torch.Generator(device=dev).manual_seed(4001)
    def roll(cur, idx):
        out = []
        for t in range(H):
            p = model.predict(cur, model.action_encoder(at[idx][:, t:t + 3]))[:, -1]; out.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
        return torch.stack(out, 1)
    res = {}
    with torch.inference_mode():
        for r in (0.186, 1.0):
            acc = {k: [] for k in ("isotropic", "tangent", "eps1")}
            for st in range(0, N, 64):
                idx = torch.arange(st, min(N, st + 64), device=dev); seed = zt[idx][:, :3]; base = roll(seed, idx)
                disp = torch.stack([zt[idx][:, k + 1] - zt[idx][:, k] for k in range(3)], 1)
                eps1 = model.predict(seed, model.action_encoder(at[idx][:, 0:3]))[:, -1] - zt[idx][:, 3]
                dirs = {"isotropic": torch.randn(len(idx), 3, 192, device=dev, generator=g), "tangent": disp, "eps1": eps1[:, None].expand(-1, 3, -1)}
                for k, v in dirs.items():
                    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9) * r
                    acc[k].append((roll(seed + v, idx) - base).norm(dim=-1).cpu() / r)
            res[str(r)] = {}
            for k, lst in acc.items():
                A = torch.cat(lst).numpy(); res[str(r)][k] = {h: {"median": float(np.median(A[:, h - 1])), "rms": float(np.sqrt((A[:, h - 1] ** 2).mean()))} for h in (1, 2, 5, 10, 15)}
            print("D5 r", r)
            for k in res[str(r)]: print("  ", k, {h: round(v["median"], 3) for h, v in res[str(r)][k].items()})
    save("d5", res)
def pool_arrays(split):
    man = json.loads((POOL / "manifest.json").read_text()); sp = {e["id"]: e["split"] for e in man["episodes"]}; zs, ss, es = [], [], []
    for f in sorted(glob.glob(str(POOL / "chunk_*.npz"))):
        with np.load(f) as d:
            m = np.array([sp[i] == split for i in d["episode"]])
            if m.any(): zs.append(d["z"][m].astype(np.float32)); ss.append(d["state"][m][:, :5]); es.append(d["episode"][m])
    return np.concatenate(zs), np.concatenate(ss), np.concatenate(es)
def d6(z, a, test, epi):
    dev = torch.device("cuda"); model, _ = load("codex_gate20").load_model(); model.to(dev)
    zt = torch.as_tensor(z, device=dev); at = torch.as_tensor(a, device=dev); N = len(z)
    bank, _, be = pool_arrays("train"); B = torch.as_tensor(bank, device=dev)
    free = []
    with torch.inference_mode():
        for st in range(0, N, 64):
            idx = torch.arange(st, min(N, st + 64), device=dev); cur = zt[idx][:, :3]; out = []
            for t in range(H):
                p = model.predict(cur, model.action_encoder(at[idx][:, t:t + 3]))[:, -1]; out.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            free.append(torch.stack(out, 1))
        free = torch.cat(free)
        def nn(x): return torch.cat([torch.cdist(x[i:i + 2048], B).min(1).values for i in range(0, len(x), 2048)]).cpu().numpy()
        res = {"bank_frames": int(len(bank)), "bank_episodes": int(len(np.unique(be)))}
        for h in (5, 10, 15):
            f = nn(free[:, h - 1]); t = nn(zt[:, 2 + h]); err = (free[:, h - 1] - zt[:, 2 + h]).norm(dim=-1).cpu().numpy()
            res[h] = {"ratio_median_all": float(np.median(f) / np.median(t)), "ratio_median_test": float(np.median(f[test]) / np.median(t[test])), "nn_free_median": float(np.median(f)), "nn_true_median": float(np.median(t)),
                      "spearman_nnratio_vs_err": spear(f / np.maximum(t, 1e-6), err)}
    print("D6", res); save("d6", res)
def d7(entries, g21):
    from math import pi
    dev = torch.device("cuda"); Xtr, Ytr, _ = pool_arrays("train"); Xv, Yv, _ = pool_arrays("val")
    def targ(s): return np.concatenate([s[:, :4] / 100.0, np.sin(s[:, 4:5]), np.cos(s[:, 4:5])], 1).astype(np.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; f = lambda x: torch.as_tensor((x - mu) / sd, device=dev)
    net = torch.nn.Sequential(torch.nn.Linear(192, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 6)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); X, Y = f(Xtr), torch.as_tensor(targ(Ytr), device=dev); XV, YV = f(Xv), torch.as_tensor(targ(Yv), device=dev)
    best, state_best = 1e9, None
    for ep in range(60):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]; loss = ((net(X[j]) - Y[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): v = ((net(XV) - YV) ** 2).mean().item()
        if v < best: best, state_best = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state_best)
    def decode(zz):
        with torch.no_grad(): o = net(f(zz.astype(np.float32) if isinstance(zz, np.ndarray) else zz)).cpu().numpy()
        return np.concatenate([o[:, :4] * 100.0, np.arctan2(o[:, 4:5], o[:, 5:6])], 1)
    def err(pred, s):
        d = pred - s; d[:, 4] = (d[:, 4] + pi) % (2 * pi) - pi
        return {"agent_xy": float(np.sqrt((d[:, 0:2] ** 2).sum(1).mean() / 2)), "block_xy": float(np.sqrt((d[:, 2:4] ** 2).sum(1).mean() / 2)), "angle_deg": float(np.degrees(np.sqrt((d[:, 4] ** 2).mean())))}
    tz, ts = [], []
    for ep, item in entries:
        if ep["split"] != "test": continue
        a0, a1 = ep["crop"]; tz.append(item["z"][a0:a1].astype(np.float32)); ts.append(item["state"][a0:a1, :5])
    tz, ts = np.concatenate(tz), np.concatenate(ts)
    res = {"pool_train_frames": int(len(Xtr)), "pool_val_frames": int(len(Xv)), "mlp_test_floor": err(decode(tz), ts), "mean_baseline": err(np.tile(Ytr.mean(0), (len(ts), 1)), ts)}
    # ridge on all pool frames
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]; W = np.linalg.solve(A.T @ A + 1.0 * np.eye(193), A.T @ targ(Ytr)); o = np.c_[(tz - mu) / sd, np.ones(len(tz))] @ W
    res["ridge_poolfit_test"] = err(np.concatenate([o[:, :4] * 100, np.arctan2(o[:, 4:5], o[:, 5:6])], 1), ts)
    # same-render NN control
    B = torch.as_tensor(Xtr, device=dev); idx = torch.cat([torch.cdist(torch.as_tensor(tz[i:i + 2048], device=dev), B).argmin(1) for i in range(0, len(tz), 2048)]).cpu().numpy()
    res["nn_to_pool_state"] = err(Ytr[idx], ts)
    # attribution on rollouts
    g21m, entries2, z, a, state, epi, test = setup(); modl, _ = load("codex_gate20").load_model(); modl.to(dev)
    zt = torch.as_tensor(z, device=dev); at = torch.as_tensor(a, device=dev); free = []
    with torch.inference_mode():
        for st in range(0, len(z), 64):
            idx2 = torch.arange(st, min(len(z), st + 64), device=dev); cur = zt[idx2][:, :3]; out = []
            for t in range(H):
                p = modl.predict(cur, modl.action_encoder(at[idx2][:, t:t + 3]))[:, -1]; out.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            free.append(torch.stack(out, 1).cpu().numpy())
    free = np.concatenate(free); res["attribution_test_anchors"] = {}
    for h in (1, 5, 10, 15):
        s = state[test][:, 2 + h, :5].astype(np.float64)
        res["attribution_test_anchors"][h] = {"free_run_decoded": err(decode(free[test][:, h - 1]), s), "true_latent_decoded_floor": err(decode(z[test][:, 2 + h]), s), "persistence_state": err(state[test][:, 2, :5].astype(np.float64), s)}
    print("D7", json.dumps(res, indent=1)); save("d7", res)
def d8(z, epi):
    dev = torch.device("cuda"); man = json.loads((POOL / "manifest.json").read_text()); sp = {e["id"]: e["split"] for e in man["episodes"]}
    bx, bv = [], []
    for f in sorted(glob.glob(str(POOL / "chunk_*.npz"))):
        with np.load(f) as d:
            zz, ee, ss = d["z"].astype(np.float32), d["episode"], d["step"]
            ok = np.flatnonzero((ee[:-5] == ee[5:]) & (np.array([sp[i] == "train" for i in ee[:-5]])))
            bx.append(zz[ok]); bv.append(zz[ok + 5] - zz[ok])
    bx, bv = np.concatenate(bx), np.concatenate(bv); B = torch.as_tensor(bx, device=dev); V = torch.as_tensor(bv, device=dev)
    d = np.load(Path.home() / "ext_repos/lewm_cache/diag_jac.npz"); tf = torch.as_tensor(d["tf"], device=dev); free = d["free"]
    N = len(z); zt = torch.as_tensor(z, device=dev); res = {"bank_transitions": int(len(bx))}
    for dd in (4, 8, 16):
        et, en = np.zeros((N, 10)), np.zeros((N, 10))
        for k in range(10):
            c = zt[:, 2 + k]; nn = torch.cat([torch.cdist(c[i:i + 256], B).topk(64, largest=False).indices for i in range(0, N, 256)])
            for i in range(0, N, 256):
                v = V[nn[i:i + 256]]; U = torch.linalg.svd(v, full_matrices=False).Vh[:, :dd]     # (b,dd,192)
                e = tf[i:i + 256, k]; proj = (U @ e[:, :, None])[..., 0]; tan2 = (proj ** 2).sum(-1); tot = (e ** 2).sum(-1)
                et[i:i + 256, k] = tan2.cpu().numpy(); en[i:i + 256, k] = (tot - tan2).cpu().numpy()
        E10 = (np.linalg.norm(free[:, 9], axis=-1)) ** 2; F = et.sum() / (et.sum() + en.sum())
        st, sn = spear(E10, et.sum(1)), spear(E10, en.sum(1))
        res[f"d{dd}"] = {"tangent_energy_fraction": float(F), "null": dd / 192, "spearman_tan": st, "spearman_norm": sn, "diff": st - sn}
        print("D8 d", dd, res[f"d{dd}"])
    save("d8", res)
def main():
    g21, entries, z, a, state, epi, test = setup(); w = sys.argv[1:]
    if "d4" in w: d4(z, epi)
    if "d5" in w: d5(z, a, epi)
    if "d6" in w: d6(z, a, test, epi)
    if "d7" in w: d7(entries, g21)
    if "d8" in w: d8(z, epi)
if __name__ == "__main__": main()
