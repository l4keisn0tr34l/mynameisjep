"""R1 (docs/11_prereg_lewm_jacobian.md): velocity sufficiency of the 3-frame LeWM latent context and its link to block-error growth.
usage: venv_gpu/bin/python -I -B -u src/r1_velocity.py  -> results/r1_velocity.json"""
import glob, importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
I = load("idm_check"); T = I.T; dev = torch.device("cuda"); POOL = T.POOL; H = 15; S = 5
torch.manual_seed(0); np.random.seed(0)

def pool_ctx(split):
    man = json.loads((POOL / "manifest.json").read_text()); sp = {e["id"]: e["split"] for e in man["episodes"]}
    Z, V, SP = [], [], []   # 3-frame ctx (z_{r-10}, z_{r-5}, z_r), targets [block vel(2), agent vel(2)], block speed
    for f in sorted(glob.glob(str(POOL / "chunk_*.npz"))):
        with np.load(f) as d:
            ep, z, st = d["episode"], d["z"].astype(np.float32), d["state"]
            b = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1, len(ep)]
            for i in range(len(b) - 1):
                if sp[int(ep[b[i]])] != split: continue
                zz, ss = z[b[i]:b[i + 1]], st[b[i]:b[i + 1]]; L = len(zz)
                if L < 12: continue
                r = np.arange(10, L)
                Z.append(np.stack([zz[r - 10], zz[r - 5], zz[r]], 1)); bv = ss[r, 2:4] - ss[r - 1, 2:4]
                V.append(np.c_[bv, ss[r, 5:7]])
    Z = np.concatenate(Z); V = np.concatenate(V); return Z, V

def fit(Xtr, Ytr, Xv, Yv, epochs=40):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-6
    f = lambda x: torch.as_tensor((x - mu) / sd, device=dev, dtype=torch.float32); g = lambda y: torch.as_tensor((y - ym) / ys, device=dev, dtype=torch.float32)
    net = I.mlp(Xtr.shape[1], Ytr.shape[1]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); X, Y, XV, YV = f(Xtr), g(Ytr), f(Xv), g(Yv); best, bs = 1e9, None
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]; loss = ((net(X[j]) - Y[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): v = ((net(XV) - YV) ** 2).mean().item()
        if v < best: best, bs = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(bs); net.eval()
    def pred(x):
        with torch.no_grad(): return net(f(x)).cpu().numpy() * ys + ym
    return pred

def r2(p, y): return (1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).tolist()

def main():
    res = {}; Ztr, Vtr = pool_ctx("train"); Zv, Vv = pool_ctx("val")
    res["n_train"], res["n_val"] = int(len(Ztr)), int(len(Zv))
    p3 = fit(Ztr.reshape(len(Ztr), -1), Vtr, Zv.reshape(len(Zv), -1), Vv); p1 = fit(Ztr[:, 2], Vtr, Zv[:, 2], Vv)
    # held-out evaluation on the 32 gate21 test episodes (anchors' own all-rows contexts) -- use val-style rows from the test episodes
    g21, entries, z, a, state, epi, test = T.setup(); rows3, rowsv, rows1 = [], [], []
    for ep, item in entries:
        if ep["split"] != "test": continue
        a0, a1 = ep["crop"]; zz, ss = item["z"].astype(np.float32), item["state"]
        for r in range(max(a0 + 10, 10), a1):
            rows3.append(np.concatenate([zz[r - 10], zz[r - 5], zz[r]])); rows1.append(zz[r]); rowsv.append(np.r_[ss[r, 2:4] - ss[r - 1, 2:4], ss[r, 5:7]])
    X3, X1, V = np.array(rows3), np.array(rows1), np.array(rowsv); mov = np.linalg.norm(V[:, :2], axis=1) > 0.5
    P3, P1 = p3(X3), p1(X1)
    res["test_rows"] = int(len(V)); res["frac_block_moving"] = float(mov.mean())
    res["R2_ctx3"] = {"block_vel_all": r2(P3[:, :2], V[:, :2]), "block_vel_moving": r2(P3[mov, :2], V[mov, :2]), "agent_vel_all": r2(P3[:, 2:], V[:, 2:])}
    res["R2_single"] = {"block_vel_all": r2(P1[:, :2], V[:, :2]), "block_vel_moving": r2(P1[mov, :2], V[mov, :2]), "agent_vel_all": r2(P1[:, 2:], V[:, 2:])}
    bm3, bm1 = float(np.mean(res["R2_ctx3"]["block_vel_moving"])), float(np.mean(res["R2_single"]["block_vel_moving"]))
    res["R1b_verdict"] = "sufficient" if (bm3 >= 0.8 and bm3 - bm1 >= 0.1) else ("insufficient" if bm3 < 0.5 else "ambiguous"); res["block_vel_moving_R2_ctx3_mean"], res["block_vel_moving_R2_single_mean"] = bm3, bm1
    # free-running error + floor on test anchors
    zt = torch.as_tensor(z[test], device=dev, dtype=torch.float32); at = torch.as_tensor(a[test], device=dev, dtype=torch.float32); s_t = state[test]; epi_t = epi[test]; N = len(zt)
    model, _ = T.load("codex_gate20").load_model(); model.to(dev); free = []
    with torch.inference_mode():
        for st in range(0, N, 64):
            cur = zt[st:st + 64, :3]; out = []
            for t in range(H):
                p = model.predict(cur, model.action_encoder(at[st:st + 64, t:t + 3]))[:, -1]; out.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            free.append(torch.stack(out, 1))
    free = torch.cat(free).cpu().numpy(); decode, _ = I.probe()
    def berr(zz, ss): d = decode(zz) - ss; return np.linalg.norm(d[:, 2:4], axis=1)
    ex = {h: berr(free[:, h - 1], s_t[:, 2 + h, :5]) - berr(z[test][:, 2 + h], s_t[:, 2 + h, :5]) for h in (5, 10, 15)}   # excess over floor per anchor
    # R1a strata
    early = np.linalg.norm(s_t[:, 4, 2:4] - s_t[:, 2, 2:4], axis=1) > 5.0
    res["R1a"] = {"frac_early_contact": float(early.mean())}
    for h in (5, 10, 15):
        e = ex[h]; tot = float((np.maximum(e, 0) ** 2).sum()) + 1e-12
        res["R1a"][f"h{h}"] = {"excess_mean_early_contact": float(e[early].mean()), "excess_mean_early_static": float(e[~early].mean()),
                              "share_sq_excess_early_contact": float((np.maximum(e[early], 0) ** 2).sum() / tot)}
    # R1c: anchor-level block-velocity probe error vs excess at h=10 ; anchors = obs index 2 -> need raw rows; take from entries
    verr, bsp, asp = [], [], []
    for ep, item in entries:
        if ep["split"] != "test": continue
        zz, ss = item["z"].astype(np.float32), item["state"]
        for t in ep["anchors"]:
            x = np.concatenate([zz[t - 10], zz[t - 5], zz[t]])[None]; pv = p3(x)[0]; tv = np.r_[ss[t, 2:4] - ss[t - 1, 2:4], ss[t, 5:7]]
            verr.append(np.linalg.norm(pv[:2] - tv[:2])); bsp.append(np.linalg.norm(tv[:2])); asp.append(np.linalg.norm(tv[2:]))
    verr, bsp, asp = map(np.array, (verr, bsp, asp)); assert len(verr) == N, (len(verr), N)
    res["R1c"] = {}
    for h in (5, 10, 15):
        e = ex[h]; ps = I.partial_spearman(verr, e, [bsp, asp]); ci = I.boot_ci(lambda rows: I.partial_spearman(verr[rows], e[rows], [bsp[rows], asp[rows]]), epi_t)
        res["R1c"][f"h{h}"] = {"partial_spearman": ps, "ci95": ci, "linked": bool(ps >= 0.2 and ci[0] > 0)}
    (ROOT / "results/r1_velocity.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
if __name__ == "__main__": main()
