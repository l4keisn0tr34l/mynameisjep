"""JOB_7: Step 1 replay-fidelity gate, then (only if it passes) Step 2 perturbation divergence. No model outputs are read.
Conventions found (probe_convention.py): action row t drives row t -> t+1 (offset 0: block err 0.16/0.31/0.69/0.83 px at 5/15/25/30 steps vs 1.6-13 px for offsets +-1);
env 'relative' PD controller target = agent.pos + action*100, 10 substeps of dt=0.01 per raw step; reset(options={'state': 7-vector}) sets agent pos/vel, block pos/angle, then runs ONE extra physics substep (dt=0.01);
block velocity is not settable via reset and not in the recorded state -> zero (no backward-difference estimate, per 'do not try alternative resets')."""
import os; os.environ["SDL_VIDEODRIVER"] = "dummy"
import json, sys, time, numpy as np, gymnasium as gym, stable_worldmodel  # noqa
OUT = "results/pc/job7"; z = np.load("docs/pc_jobs/job7_data/test_episodes.npz"); anchors = z["anchors"]; NA = len(anchors)
env = gym.make("swm/PushT-v1", resolution=224, relative=True, render_mode="rgb_array", render_action=False, with_target=True, disable_env_checker=True).unwrapped
HS = (5, 10, 15); ROWS = [5 * h for h in HS]
def replay(s0, acts):
    env.reset(seed=0, options={"state": np.asarray(s0, np.float64)}); out = np.zeros((len(acts), 2))
    for k, a in enumerate(acts): env.step(np.asarray(a, np.float64)); out[k] = env.block.position
    return out[[r - 1 for r in ROWS]]            # block xy after 25, 50, 75 raw steps = rows t+25, t+50, t+75
t0 = time.time(); S = {int(e): z[f"state_{int(e)}"] for e in set(anchors[:, 0])}; A = {e: z[f"action_{e}"] for e in S}
for (e, t) in anchors: assert t + 75 < len(S[int(e)]) and len(A[int(e)]) >= t + 75, (e, t)
base = np.zeros((NA, 3, 2)); true = np.zeros((NA, 3, 2)); early = np.zeros(NA, bool)
for i, (e, t) in enumerate(anchors):
    e, t = int(e), int(t); base[i] = replay(S[e][t], A[e][t:t + 75]); true[i] = S[e][t + np.array(ROWS), 2:4]
    early[i] = np.linalg.norm(S[e][t + 10, 2:4] - S[e][t, 2:4]) > 5.0
err = np.linalg.norm(base - true, axis=2)          # (NA, 3)
g = {"n_anchors": int(NA), "n_early_contact": int(early.sum()), "frac_early": float(early.mean()), "seconds_step1": time.time() - t0}
for nm, m in (("all", np.ones(NA, bool)), ("early", early), ("late", ~early)):
    g[nm] = {f"h{h}": {"mean": float(err[m, j].mean()), "median": float(np.median(err[m, j])), "p90": float(np.quantile(err[m, j], 0.9))} for j, h in enumerate(HS)}
g["PASS"] = bool(g["all"]["h15"]["mean"] <= 2.5 and g["all"]["h15"]["p90"] <= 8.0)
json.dump(g, open(f"{OUT}/step1_gate.json", "w"), indent=1); np.savez(f"{OUT}/step1_replay.npz", anchors=anchors, replay=base, recorded=true, early=early, err=err)
print(json.dumps(g, indent=1), flush=True)
if not g["PASS"]: print("GATE FAILED: stop"); sys.exit(0)
SEEDS = list(range(70000, 70008)); SX, SA = 2.5, 0.04; res = {}
for mult in (1.0, 0.5, 2.0):
    t1 = time.time(); D = np.zeros((NA, 8, 3))
    for i, (e, t) in enumerate(anchors):
        e, t = int(e), int(t)
        for d, sd in enumerate(SEEDS):
            r = np.random.default_rng([sd, i]); s = S[e][t].astype(np.float64).copy()
            s[0:2] += r.normal(0, SX * mult, 2); s[2:4] += r.normal(0, SX * mult, 2); s[4] += r.normal(0, SA * mult)
            D[i, d] = np.linalg.norm(replay(s, A[e][t:t + 75]) - base[i], axis=1)
    res[mult] = D; print("sigma x", mult, "done", round(time.time() - t1), "s", flush=True)
    np.savez(f"{OUT}/step2_D_sigma{mult}.npz", D=D, anchors=anchors, early=early, seeds=SEEDS, sigma_xy=SX * mult, sigma_angle=SA * mult)
s2 = {"seeds": SEEDS, "sigma_xy": SX, "sigma_angle": SA}
for mult, D in res.items():
    Da = D.mean(1)                                  # per-anchor mean over draws, (NA,3)
    s2[f"sigma_x{mult}"] = {nm: {f"h{h}": float(Da[m, j].mean()) for j, h in enumerate(HS)} for nm, m in (("all", np.ones(NA, bool)), ("early", early))}
json.dump(s2, open(f"{OUT}/step2_summary.json", "w"), indent=1); print(json.dumps(s2, indent=1))
