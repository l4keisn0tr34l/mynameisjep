"""JOB_11: simulator reference ensemble on test2. Same conventions as results/pc/job7/job7.py (offset-0 alignment, zero block velocity). usage: job11.py PART NPARTS"""
import os; os.environ["SDL_VIDEODRIVER"] = "dummy"
import sys, json, time, numpy as np, gymnasium as gym, stable_worldmodel  # noqa
PART, NP = int(sys.argv[1]), int(sys.argv[2]); OUT = "results/pc/job11"
z = np.load("docs/pc_jobs/job11_data/test2_episodes.npz"); anchors = z["anchors"]; NA = len(anchors)
env = gym.make("swm/PushT-v1", resolution=224, relative=True, render_mode="rgb_array", render_action=False, with_target=True, disable_env_checker=True).unwrapped
ROWS = [25, 50, 75]
def replay(s0, acts):
    env.reset(seed=0, options={"state": np.asarray(s0, np.float64)}); out = np.zeros((len(acts), 2))
    for k, a in enumerate(acts): env.step(np.asarray(a, np.float64)); out[k] = env.block.position
    return out[[r - 1 for r in ROWS]]
S = {int(e): z[f"state_{int(e)}"] for e in set(anchors[:, 0])}; A = {e: z[f"action_{e}"] for e in S}
idx = np.arange(NA)[PART::NP]
for i in idx:
    e, t = int(anchors[i, 0]), int(anchors[i, 1]); assert t + 75 < len(S[e]) and len(A[e]) >= t + 75
ref = np.zeros((len(idx), 3, 2)); true = np.zeros((len(idx), 3, 2)); early = np.zeros(len(idx), bool)
for n, i in enumerate(idx):
    e, t = int(anchors[i, 0]), int(anchors[i, 1]); ref[n] = replay(S[e][t], A[e][t:t + 75]); true[n] = S[e][t + np.array(ROWS), 2:4]
    early[n] = np.linalg.norm(S[e][t + 10, 2:4] - S[e][t, 2:4]) > 5.0
np.savez(f"{OUT}/part{PART}_step1.npz", idx=idx, ref=ref, true=true, early=early)
if PART == 0 or True:
    # gate is evaluated by the merger script after all parts finish; step 2 waits on gate file
    while not os.path.exists(f"{OUT}/step1_gate.json"): time.sleep(5)
    if not json.load(open(f"{OUT}/step1_gate.json"))["PASS"]: sys.exit(0)
SEEDS = list(range(71000, 71032)); SX, SA = 2.5, 0.04
for mult in (0.5, 1.0, 2.0):
    pert = np.zeros((len(idx), 32, 3, 2)); t1 = time.time()
    for n, i in enumerate(idx):
        e, t = int(anchors[i, 0]), int(anchors[i, 1])
        for d, sd in enumerate(SEEDS):
            r = np.random.default_rng([sd, int(i)]); s = S[e][t].astype(np.float64).copy()
            s[0:2] += r.normal(0, SX * mult, 2); s[2:4] += r.normal(0, SX * mult, 2); s[4] += r.normal(0, SA * mult)
            pert[n, d] = replay(s, A[e][t:t + 75])
    np.savez_compressed(f"{OUT}/part{PART}_sigma{mult}.npz", idx=idx, pert_xy=pert.astype(np.float32)); print("part", PART, "sigma", mult, round(time.time() - t1), "s", flush=True)
