"""JOB_6b second task (reacher-easy), chosen and recorded in STATUS.md before any model output on it.
Same analysis as stepD step 2-3 with its own readout trained on fresh real data and the same round-trip floor.
State layout (12 columns so the JOB_6 readout code is reused unchanged): [qpos(2), qvel(2), 4 zero dummies, fingertip xy, target xy];
position error = mean of fingertip and target Euclidean errors (cols 8-9 and 10-11); fingertip-only error reported as secondary."""
import json, sys, time, runpy
from pathlib import Path
import numpy as np, torch

HOME = Path.home(); OUT = HOME / "jepresearch/results/pc/job6b"
sys.argv = [str(OUT / "stepD.py"), "none"]
D = runpy.run_path(str(OUT / "stepD.py"), run_name="stepd")          # also refits the cup-catch MLP (needed for its descriptive acceptance)
S = D["S"]; DATA, dev, I, tok = S["DATA"], S["dev"], S["I"], S["tok"]; NS, DS, T0 = D["NS"], D["DS"], S["T0"]
suite, action_scale, H, W = S["suite"], S["action_scale"], S["H"], S["W"]
roundtrip, poserr, encode, free_run = D["roundtrip"], D["poserr"], D["encode"], D["free_run"]
POS = [8, 9, 10, 11]; TASK = "reacher-easy"
meta = json.load(open(HOME / "ext_repos/job6/repo/tasks.json"))[TASK]; assert int(meta["action_dim"]) == S["act_dim"] == 2
lang = torch.tensor(meta["text_embedding"], dtype=torch.float32, device=dev).unsqueeze(0)

def accept(rd, LB, SB, label):                                       # C3-style acceptance evaluated raw and THROUGH the round trip
    X = LB.reshape(-1, NS * DS); Y = SB.reshape(-1, SB.shape[-1]); sd = Y.std(0)
    out = {}
    for nm, Z in (("raw", X), ("round_trip", roundtrip(LB.reshape(-1, NS * DS)))):
        pred = rd(Z); rel = np.sqrt(((pred - Y) ** 2).mean(0))[POS] / sd[POS]
        out[nm] = {"rmse_over_std_pos_cols": rel.tolist(), "PASS_all_le_0.25": bool(np.all(rel <= 0.25))}
    print(label, json.dumps(out), flush=True); return out

# (descriptive) cup-catch readout acceptance through the round trip, set B, for the record
S["a"].tag = ""
cup_acc = accept(D["rd"], S["latents"]("B"), S["load_set"]("B")[1], "cup-catch")

S["a"].tag = "_reacher"
def rollout(seed, steps):
    env = action_scale.Wrapper(suite.load("reacher", "easy", task_kwargs={"random": seed}, visualize_reward=False), minimum=-1., maximum=1.)
    rng = np.random.default_rng(10_000 + seed); env.reset(); p = env.physics
    st = lambda: np.concatenate([p.data.qpos, p.data.qvel, np.zeros(4), p.named.data.geom_xpos["finger"][:2], p.named.data.geom_xpos["target"][:2]]).astype(np.float32)
    fr = [p.render(H, W, 0).copy()]; Sx = [st()]; A = []
    for _ in range(steps):
        ac = rng.uniform(-1, 1, 2).astype(np.float32); A.append(ac)
        for _ in range(2): env.step(ac)
        fr.append(p.render(H, W, 0).copy()); Sx.append(st())
    return np.stack(fr), np.stack(Sx), np.stack(A)
def make(name, base, n, steps):
    f = DATA / f"set{name}_reacher.npz"
    if f.exists(): return
    t = time.time(); o = [rollout(base + e, steps) for e in range(n)]
    np.savez_compressed(f, frames=np.stack([x[0] for x in o]), states=np.stack([x[1] for x in o]), actions=np.stack([x[2] for x in o]))
    print("set", name, f.stat().st_size / 1e9, "GB", round(time.time() - t), "s", flush=True)
make("A", 5000, 64, 128); make("B", 6000, 64, 128); make("C", 7000, 32, 260)

rds, info, _, _ = S["fit_readouts"](); rd = rds["mlp"]
LB, SB = S["latents"]("B"), S["load_set"]("B")[1]
acc = accept(rd, LB, SB, "reacher-easy")
rt_read = lambda Z: rd(roundtrip(Z).reshape(-1, NS * DS)).reshape(*Z.shape[:-1], -1)

z = np.load(DATA / "setC_reacher.npz"); FR, SC_, AC_ = z["frames"], z["states"], z["actions"]; n = FR.shape[0]; h = 256
lf = DATA / "latC_reacher.npy"
if lf.exists(): LC = np.load(lf)
else: LC = encode(FR.reshape(-1, *FR.shape[2:])).reshape(n, FR.shape[1], -1); np.save(lf, LC)
shuf = np.stack([np.random.default_rng(7).permutation(AC_[i, T0:T0 + h], axis=0) for i in range(n)])
def run(af, name):
    f = DATA / f"predC_reacher_{name}.npy"
    if f.exists(): return np.load(f)
    outl = []
    for i in range(0, n, 4):
        sl = slice(i, i + 4)
        zc = torch.from_numpy(LC[sl, 1:5].reshape(-1, 4, NS, DS)).to(dev); ac = torch.from_numpy(AC_[sl, 0:4]).to(dev)
        with torch.inference_mode(): zz = free_run(zc, ac, torch.from_numpy(af[sl]).to(dev), lang)
        outl.append(zz.float().cpu().numpy().reshape(zz.shape[0], h, -1)); print("run", name, i, flush=True)
    r = np.concatenate(outl); np.save(f, r); return r
zm, zs = run(AC_[:, T0:T0 + h], "model"), run(shuf, "shuffled")
true = SC_[:, T0 + 1:T0 + 1 + h]
fing = lambda St: np.linalg.norm(St[..., [8, 9]] - true[..., [8, 9]], axis=-1)
Pm, Ps, Pp, Pf = rt_read(zm), rt_read(zs), rt_read(np.repeat(LC[:, T0:T0 + 1], h, axis=1)), rt_read(LC[:, T0 + 1:T0 + 1 + h])
rng = np.random.default_rng(11); bi = rng.integers(n, size=(10000, n)); ci = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
res = {"task": TASK, "n_episodes": n, "horizon": h, "readout_fit": info, "readout_acceptance_reacher": acc, "readout_acceptance_cup_catch_descriptive": cup_acc,
       "BLOCKS_INTERPRETATION_if_round_trip_acceptance_fails": not acc["round_trip"]["PASS_all_le_0.25"]}
for lbl, fn in (("primary_mean_fingertip_target", lambda St: poserr(St, true)), ("secondary_fingertip_only", fing)):
    E = {"model": fn(Pm), "shuffled": fn(Ps), "persistence": fn(Pp), "floor": fn(Pf)}; A_ = {k: E[k] - E["floor"] for k in ("model", "shuffled", "persistence")}; r = {}
    for hh in (8, 32):
        q = {}
        for b in ("persistence", "shuffled"):
            num, den = A_["model"][:, hh - 1], A_[b][:, hh - 1]; qq = num[bi].mean(1) / den[bi].mean(1)
            q[b] = {"ratio": float(num.mean() / den.mean()), "ci95": ci(qq), "PASS": bool(num.mean() / den.mean() <= 0.95 and np.quantile(qq, 0.975) < 1)}
        r[f"h{hh}"] = q
    r["PASS_competent_h8_h32"] = all(r[f"h{hh}"][b]["PASS"] for hh in (8, 32) for b in ("persistence", "shuffled"))
    m = A_["model"]; G = m[:, 255].mean() / m[:, 7].mean(); Gs = m[bi, 255].mean(1) / m[bi, 7].mean(1)
    win = m[:, 240:256].mean(1); w0 = m[:, 4:8].mean(1); Gw = win[bi].mean(1) / w0[bi].mean(1)
    r["G_h256_over_h8"] = {"G": float(G), "ci95": ci(Gs), "drift_exists": bool(G >= 1.5 and np.quantile(Gs, 0.025) > 1)}
    r["G_windowed_descriptive"] = {"G": float(win.mean() / w0.mean()), "ci95": ci(Gw)}
    r["error_vs_horizon"] = {k: v.mean(0).tolist() for k, v in E.items()}; r["above_floor_vs_horizon"] = {k: v.mean(0).tolist() for k, v in A_.items()}
    res[lbl] = r
json.dump(res, open(OUT / "step_reacher.json", "w"), indent=1)
print(json.dumps({k: ({kk: vv for kk, vv in v.items() if "vs_horizon" not in kk} if isinstance(v, dict) and "G_h256_over_h8" in v else v) for k, v in res.items() if k != "readout_fit"}, indent=1))
