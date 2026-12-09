"""JOB_13 (PC, CPU, simulator): shadowing decomposition of world-model rollouts (pre-registered in docs/pc_jobs/JOB_13.md).
For each of 400 test2 anchors and each trajectory in docs/pc_jobs/job13_data/trajs.npz (decoded model rollouts + controls), find the starting-state
perturbation delta (agent xy, block xy, block angle; in units of sigma = 2.5 px / 0.04 rad) whose SIMULATOR replay best matches the trajectory's
block xy over model steps h=1..15. Residual = the part of the trajectory that no indistinguishable start can explain ('non-shadowable').
Same simulator conventions as results/pc/job11/job11b.py (offset-0, zero block velocity). usage: python job13.py PART NPARTS"""
import os; os.environ["SDL_VIDEODRIVER"] = "dummy"
import sys, time, numpy as np, gymnasium as gym, stable_worldmodel  # noqa
OUT = "results/pc/job13"; os.makedirs(OUT, exist_ok=True)
if sys.argv[1] == "summary":
    import glob, json
    P = [np.load(f) for f in sorted(glob.glob(f"{OUT}/part*.npz"))]; names = list(P[0]["names"]); cat = lambda k: np.concatenate([p[k] for p in P])
    raw, rref, rh, rb, ds = cat("raw"), cat("res_ref"), cat("res_h"), cat("res_bank"), cat("dstar"); out = {"n_anchors": int(len(raw)), "radii_sigma": P[0]["radii"].tolist(), "per_trajectory": {}}
    floor = rh[:, names.index("TRUE_STATE"), 2]
    for k, nm in enumerate(names):
        out["per_trajectory"][nm] = {"raw_err_h5_h10_h15": raw[:, k].mean(0).round(2).tolist(), "shadow_residual_h5_h10_h15": rh[:, k].mean(0).round(2).tolist(),
            "shadow_residual_h15_median": float(np.median(rh[:, k, 2])), "traj_mean_residual_by_radius": np.nanmean(rb[:, k], 0).round(2).tolist(), "traj_mean_residual_refined": float(rref[:, k].mean()),
            "fitted_delta_radius_median": float(np.median(np.linalg.norm(ds[:, k], axis=1))), "share_h15_residual_within_floor_plus_2px": float((rh[:, k, 2] <= floor + 2.0).mean())}
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1); print(json.dumps(out, indent=1)); sys.exit()
PART, NP = int(sys.argv[1]), int(sys.argv[2])
E = np.load("docs/pc_jobs/job11_data/test2_episodes.npz"); anchors = E["anchors"]
J = np.load("docs/pc_jobs/job13_data/trajs.npz"); AI, NAMES = J["anchor_index"], list(J["names"]) + ["TRUE_STATE"]; TR = np.concatenate([J["traj"].astype(np.float64), J["truth"][:, None].astype(np.float64)], 1)   # control: the recorded true states themselves
env = gym.make("swm/PushT-v1", resolution=224, relative=True, render_mode="rgb_array", render_action=False, with_target=True, disable_env_checker=True).unwrapped
SX, SA = 2.5, 0.04; ROWS = np.arange(5, 76, 5)
def replay(s0, acts):
    env.reset(seed=0, options={"state": np.asarray(s0, np.float64)}); out = np.zeros((15, 3)); j = 0
    for k, a in enumerate(acts):
        env.step(np.asarray(a, np.float64))
        if k + 1 == ROWS[j]: out[j, :2] = env.block.position; out[j, 2] = env.block.angle; j += 1
        if j == 15: break
    return out
def perturbed(s, d):
    s = s.astype(np.float64).copy(); s[0:2] += SX * d[0:2]; s[2:4] += SX * d[2:4]; s[4] += SA * d[4]; return s
rg = np.random.default_rng(1313); NB = 1024
u = rg.standard_normal((NB, 5)); u /= np.linalg.norm(u, axis=1, keepdims=True); BANK = u * (3.0 * rg.random(NB) ** (1 / 5))[:, None]; BANK[0] = 0   # uniform in the radius-3 ball, includes delta=0
RAD = np.linalg.norm(BANK, axis=1); RADII = (0.0, 0.5, 1.0, 2.0, 3.0)
def cost(sim, tr): return np.linalg.norm(sim[..., :2] - tr[..., :2], axis=-1).mean(-1)   # mean block-xy distance over h=1..15
mine = np.arange(len(AI))[PART::NP]; NT = TR.shape[1]
res_bank = np.full((len(mine), NT, len(RADII)), np.nan); res_ref = np.zeros((len(mine), NT)); res_h = np.zeros((len(mine), NT, 3)); dstar = np.zeros((len(mine), NT, 5)); raw = np.zeros((len(mine), NT, 3))
t0 = time.time()
for n, j in enumerate(mine):
    e, t = int(anchors[AI[j], 0]), int(anchors[AI[j], 1]); s0, acts = E[f"state_{e}"][t], E[f"action_{e}"][t:t + 75]
    sims = np.stack([replay(perturbed(s0, d), acts) for d in BANK]); truth = J["truth"][j].astype(np.float64)
    for k in range(NT):
        tr = TR[j, k]; c = cost(sims, tr)
        for r, R in enumerate(RADII): res_bank[n, k, r] = c[RAD <= R + 1e-9].min()
        b = int(np.argmin(c)); best_d, best_c, best_sim = BANK[b].copy(), c[b], sims[b]; scale = 0.3; lr = np.random.default_rng([j, k])
        for it in range(30):                                   # local random refinement, kept inside the radius-3 ball
            d = best_d + scale * lr.standard_normal(5)
            if np.linalg.norm(d) > 3.0: d *= 3.0 / np.linalg.norm(d)
            sm = replay(perturbed(s0, d), acts); cc = cost(sm, tr)
            if cc < best_c: best_d, best_c, best_sim = d, cc, sm
            elif it % 10 == 9: scale *= 0.5
        res_ref[n, k] = best_c; dstar[n, k] = best_d
        res_h[n, k] = np.linalg.norm(best_sim[[4, 9, 14], :2] - tr[[4, 9, 14], :2], axis=-1); raw[n, k] = np.linalg.norm(tr[[4, 9, 14], :2] - truth[[4, 9, 14], :2], axis=-1)
    if n % 10 == 0: print(PART, n, len(mine), round(time.time() - t0), "s", flush=True)
np.savez_compressed(f"{OUT}/part{PART}.npz", idx=mine, names=np.array(NAMES), res_bank=res_bank, res_ref=res_ref, res_h=res_h, dstar=dstar, raw=raw, radii=np.array(RADII))
print("DONE part", PART, round(time.time() - t0), "s", flush=True)
