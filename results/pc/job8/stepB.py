"""JOB_8 Step B: JOB_7 perturbation with ONE noise component at a time (sigma_xy 2.5 on block xy / agent xy; sigma_angle 0.04 on block angle). Same seeds, 8 draws, same replay/reference as job7.py."""
import os; os.environ["SDL_VIDEODRIVER"] = "dummy"
import json, time, numpy as np, gymnasium as gym, stable_worldmodel  # noqa
OUT = "results/pc/job8"; z = np.load("docs/pc_jobs/job7_data/test_episodes.npz"); anchors = z["anchors"]; NA = len(anchors)
env = gym.make("swm/PushT-v1", resolution=224, relative=True, render_mode="rgb_array", render_action=False, with_target=True, disable_env_checker=True).unwrapped
ROWS = [25, 50, 75]; HS = (5, 10, 15)
def replay(s0, acts):
    env.reset(seed=0, options={"state": np.asarray(s0, np.float64)}); out = np.zeros((len(acts), 2))
    for k, a in enumerate(acts): env.step(np.asarray(a, np.float64)); out[k] = env.block.position
    return out[[r - 1 for r in ROWS]]
S = {int(e): z[f"state_{int(e)}"] for e in set(anchors[:, 0])}; A = {e: z[f"action_{e}"] for e in S}
j7 = np.load("results/pc/job7/step1_replay.npz"); base = j7["replay"]; early = j7["early"]
SEEDS = list(range(70000, 70008)); summ = {}
for comp in ("block_xy", "agent_xy", "block_angle"):
    t1 = time.time(); D = np.zeros((NA, 8, 3))
    for i, (e, t) in enumerate(anchors):
        e, t = int(e), int(t)
        for d, sd in enumerate(SEEDS):
            r = np.random.default_rng([sd, i]); s = S[e][t].astype(np.float64).copy()
            na = r.normal(0, 2.5, 2); nb = r.normal(0, 2.5, 2); nth = r.normal(0, 0.04)   # same draw order as job7.py (agent xy, block xy, angle)
            if comp == "agent_xy": s[0:2] += na
            elif comp == "block_xy": s[2:4] += nb
            else: s[4] += nth
            D[i, d] = np.linalg.norm(replay(s, A[e][t:t + 75]) - base[i], axis=1)
    np.savez(f"{OUT}/stepB_D_{comp}.npz", D=D, anchors=anchors, early=early, seeds=SEEDS)
    Da = D.mean(1); summ[comp] = {nm: {f"h{h}": float(Da[m, j].mean()) for j, h in enumerate(HS)} for nm, m in (("all", np.ones(NA, bool)), ("early", early))}
    print(comp, summ[comp], round(time.time() - t1), "s", flush=True)
json.dump(summ, open(f"{OUT}/stepB_summary.json", "w"), indent=1)
