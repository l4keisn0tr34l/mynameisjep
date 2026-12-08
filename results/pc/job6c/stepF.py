"""JOB_6c: refit the readout on ROUND-TRIPPED real frames and re-score the cached JOB_6b set-C predictions (no new free-runs).
Cached inputs (~/ext_repos/job6/data): setA/setB (+ latA/latB), setC (+ latC), predC_model/predC_shuffled; reacher: *_reacher variants."""
import json, sys, time, runpy
from pathlib import Path
import numpy as np, torch

HOME = Path.home(); OUT = HOME / "jepresearch/results/pc/job6c"; DATA = HOME / "ext_repos/job6/data"
SC = HOME / "jepresearch/results/pc/job6/stepC.py"
sys.argv = [str(SC), "--stage", "none", "--device", "cuda"]
S = runpy.run_path(str(SC), run_name="stepc")
I, tok, ti, dev, amp, encode = S["I"], S["tok"], S["ti"], S["dev"], S["amp"], S["encode"]
H, W, C, patch, PF, T0, NS, DS = S["H"], S["W"], S["C"], S["patch"], S["PF"], S["T0"], S["ns"], S["ds"]

def roundtrip(Z):
    sh = Z.shape[:-1]; flat = Z.reshape(-1, NS, DS); out = []
    with torch.inference_mode():
        for i in range(0, len(flat), 64):
            zz = torch.from_numpy(np.ascontiguousarray(flat[i:i + 64])).to(dev)
            zb = I.unpack_spatial_to_bottleneck(zz.unsqueeze(1), k=PF, d_bottleneck=ti["d_bottleneck"])
            with torch.autocast(device_type=dev.type, enabled=amp):
                fr = I.temporal_unpatchify(tok.decoder(zb), H, W, C, patch)[:, 0].clamp(0, 1)
            out.append(encode((fr.float() * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()))
    return np.concatenate(out).reshape(*sh, -1)

def fit_mlp(RA, SA, pos):
    """Same recipe as stepC.fit_readouts MLP, but inputs are round-tripped latents. RA (n,T,D), SA (n,T,12)."""
    n, T = RA.shape[:2]; X, Y = RA.reshape(-1, RA.shape[-1]), SA.reshape(-1, SA.shape[-1])
    mu, sd = X.mean(0), X.std(0) + 1e-6; ym, ys = Y.mean(0), Y.std(0) + 1e-6
    Xn, Yn = (X - mu) / sd, (Y - ym) / ys; ntr = (n - 8) * T
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(Xn.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, Yn.shape[1])).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    Xt, Yt = torch.tensor(Xn, dtype=torch.float32, device=dev), torch.tensor(Yn, dtype=torch.float32, device=dev); bestv, bs = 1e9, None
    for ep in range(300):
        perm = torch.randperm(ntr, device=dev)
        for i in range(0, ntr, 512):
            idx = perm[i:i + 512]; loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): v = float(((net(Xt[ntr:]) - Yt[ntr:])[:, pos] ** 2).mean())
        if v < bestv: bestv, bs = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(bs)
    def f(Zrt):
        with torch.no_grad(): return net(torch.tensor((Zrt.reshape(-1, Zrt.shape[-1]) - mu) / sd, dtype=torch.float32, device=dev)).cpu().numpy() * ys + ym
    return f, bestv

def process(task, tag, pos, names, poserr_fns):
    t0 = time.time(); S["a"].tag = tag; res = {"task": task}
    LA, LB = S["latents"]("A"), S["latents"]("B"); SA, SB = S["load_set"]("A")[1], S["load_set"]("B")[1]
    RA, RB = roundtrip(LA), roundtrip(LB)
    rd, bv = fit_mlp(RA, SA, pos)
    sdB = SB.reshape(-1, SB.shape[-1]).std(0); pred = rd(RB.reshape(-1, NS * DS)); rel = np.sqrt(((pred - SB.reshape(-1, SB.shape[-1])) ** 2).mean(0)) / np.where(sdB > 1e-8, sdB, np.nan)
    res["val_mse_A_pos"] = bv; res["acceptance_RMSE_over_std_all_dims"] = dict(zip(names, [None if np.isnan(x) else float(x) for x in rel]))
    res["acceptance_positions"] = {names[i]: float(rel[i]) for i in pos}; res["ACCEPT_PASS_positions_le_0.25"] = bool(np.all(rel[pos] <= 0.25))
    res["ACCEPT_PASS_all_nonconstant_dims_le_0.25"] = bool(np.all(rel[~np.isnan(rel)] <= 0.25))
    print(task, "acceptance", json.dumps(res["acceptance_positions"]), res["ACCEPT_PASS_positions_le_0.25"], flush=True)
    if not res["ACCEPT_PASS_positions_le_0.25"]:
        res["note"] = "acceptance failed: report and stop (JOB_6c); drift remains unassessed for this task"; res["seconds"] = time.time() - t0
        json.dump(res, open(OUT / f"step_{task}.json", "w"), indent=1); return res
    z = np.load(DATA / f"setC{tag}.npz"); SC_, AC_ = z["states"], z["actions"]; LC = np.load(DATA / f"latC{tag}.npy"); n = SC_.shape[0]; h = 256
    zm, zs = np.load(DATA / f"predC{'_reacher' if tag else ''}_model.npy"), np.load(DATA / f"predC{'_reacher' if tag else ''}_shuffled.npy")
    true = SC_[:, T0 + 1:T0 + 1 + h]
    read = lambda Z: rd(roundtrip(Z).reshape(-1, NS * DS)).reshape(*Z.shape[:-1], -1)
    Pm, Ps, Pp, Pf = read(zm), read(zs), read(np.repeat(LC[:, T0:T0 + 1], h, axis=1)), read(LC[:, T0 + 1:T0 + 1 + h])
    rng = np.random.default_rng(11); bi = rng.integers(n, size=(10000, n)); ci = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
    for lbl, fn in poserr_fns:
        E = {"model": fn(Pm, true), "shuffled": fn(Ps, true), "persistence": fn(Pp, true), "floor": fn(Pf, true)}
        A_ = {k: E[k] - E["floor"] for k in ("model", "shuffled", "persistence")}; r = {}
        for hh in (8, 32):
            q = {}
            for b in ("persistence", "shuffled"):
                num, den = A_["model"][:, hh - 1], A_[b][:, hh - 1]; qq = num[bi].mean(1) / den[bi].mean(1)
                q[b] = {"ratio": float(num.mean() / den.mean()), "ci95": ci(qq), "PASS": bool(num.mean() / den.mean() <= 0.95 and np.quantile(qq, 0.975) < 1)}
            r[f"h{hh}"] = q
        r["PASS_competent_h8_h32"] = all(r[f"h{hh}"][b]["PASS"] for hh in (8, 32) for b in ("persistence", "shuffled"))
        m = A_["model"]; m8ci = ci(m[bi, 7].mean(1)); G = m[:, 255].mean() / m[:, 7].mean(); Gs = m[bi, 255].mean(1) / m[bi, 7].mean(1)
        r["h8_above_floor_mean"] = float(m[:, 7].mean()); r["h8_above_floor_ci95"] = m8ci; r["h8_ci_includes_0 (gate unassessed if true)"] = bool(m8ci[0] <= 0 <= m8ci[1])
        r["G_h256_over_h8"] = {"G": float(G), "ci95": ci(Gs)}
        gate = G >= 1.5 and np.quantile(Gs, 0.025) > 1
        r["GATE"] = "UNASSESSED (h=8 above-floor CI includes 0)" if r["h8_ci_includes_0 (gate unassessed if true)"] else ("DRIFT EXISTS" if gate else "drift NOT established")
        e2, f2 = E["model"] ** 2, E["floor"] ** 2
        q1 = lambda idx: np.sqrt(np.maximum(e2[idx].mean(0) - f2[idx].mean(0), 0)); full = np.arange(n)
        g1 = q1(full)[255] / q1(full)[7]; g1s = np.array([q1(b)[255] / q1(b)[7] for b in bi[:2000]])
        a2 = np.sqrt(np.maximum(e2 - f2, 0)); g2 = a2[:, 255].mean() / a2[:, 7].mean(); g2s = a2[bi[:, :], 255].mean(1) / a2[bi[:, :], 7].mean(1)
        r["quadrature_Q1_sqrt(mean e^2 - mean floor^2)"] = {"G": float(g1), "ci95_2000_resamples": ci(g1s[np.isfinite(g1s)])}
        r["quadrature_Q2_mean_of_per_episode_sqrt"] = {"G": float(g2), "ci95": ci(g2s)}
        r["windowed_G_h241_256_over_h5_8"] = {"G": float(m[:, 240:256].mean() / m[:, 4:8].mean())}
        r["above_floor_vs_horizon_mean"] = {k: v.mean(0).tolist() for k, v in A_.items()}; r["raw_error_vs_horizon_mean"] = {k: v.mean(0).tolist() for k, v in E.items()}
        res[lbl] = r
        if lbl.startswith("primary"):
            json.dump({"task": task, "n_episodes": int(n), "horizon": h, "per_episode_raw_error": {k: np.round(v, 5).tolist() for k, v in E.items()},
                       "per_episode_above_floor": {k: np.round(v, 5).tolist() for k, v in A_.items()}}, open(OUT / f"per_episode_curves_{task}.json", "w"))
    res["seconds"] = time.time() - t0; json.dump(res, open(OUT / f"step_{task}.json", "w"), indent=1); return res

cup_names = [f"qpos{i}" for i in range(4)] + [f"qvel{i}" for i in range(4)] + ["ball_x", "ball_z", "cup_x", "cup_z"]
rea_names = ["qpos0", "qpos1", "qvel0", "qvel1", "dummy0", "dummy1", "dummy2", "dummy3", "fingertip_x", "fingertip_y", "target_x", "target_y"]
def pe(St, true): d = lambda c: np.linalg.norm(St[..., c] - true[..., c], axis=-1); return 0.5 * (d([8, 9]) + d([10, 11]))
fe = lambda St, true: np.linalg.norm(St[..., [8, 9]] - true[..., [8, 9]], axis=-1)
r1 = process("cup_catch", "", [8, 9, 10, 11], cup_names, [("primary_mean_ball_cup", pe)])
r2 = process("reacher_easy", "_reacher", [8, 9, 10, 11], rea_names, [("primary_mean_fingertip_target", pe), ("secondary_fingertip_only", fe)])
print(json.dumps({k: {kk: vv for kk, vv in v.items() if "vs_horizon" not in kk and kk != "acceptance_RMSE_over_std_all_dims"} if isinstance(v, dict) else v for k, v in r1.items()}, indent=1)[:3500])
