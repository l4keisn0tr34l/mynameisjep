"""JOB_7 Step 0 probe: determine action alignment / reset behaviour on a few episodes (no model outputs involved)."""
import os; os.environ["SDL_VIDEODRIVER"] = "dummy"
import numpy as np, time, gymnasium as gym, stable_worldmodel  # noqa
z = np.load("docs/pc_jobs/job7_data/test_episodes.npz")
env = gym.make("swm/PushT-v1", resolution=224, relative=True, render_mode="rgb_array", render_action=False, with_target=True, disable_env_checker=True).unwrapped
ids = sorted({int(k.split("_")[1]) for k in z if k.startswith("state_")})
def replay(S, A, t, n, off, vel_mode):
    s = S[t].astype(np.float64).copy()
    if vel_mode == "zero_agent": s[5:7] = 0
    t0 = time.time(); env.reset(seed=0, options={"state": s}); tr = time.time() - t0
    out = []
    for k in range(n):
        env.step(A[t + k + off].astype(np.float64)); out.append(np.array(env.block.position))
    return np.array(out), tr
for off in (0, 1, -1):
  for vm in ("recorded_agent_vel",):
    errs = []
    for e in ids[:6]:
        S, A = z[f"state_{e}"], z[f"action_{e}"]
        for t in (10, 30):
            if t + off < 0: continue
            o, tr = replay(S, A, t, 30, off, vm)
            errs.append(np.linalg.norm(o[[4, 14, 24, 29]] - S[t + np.array([5, 15, 25, 30])][:, 2:4], axis=1))
    errs = np.array(errs); print("offset", off, vm, "mean block err at rows t+5,15,25,30:", errs.mean(0).round(2), "reset s", round(tr, 4), flush=True)
# one step, agent check
S, A = z[f"state_{ids[0]}"], z[f"action_{ids[0]}"]
env.reset(seed=0, options={"state": S[10].astype(np.float64)}); print("state in", S[10].round(2)); print("obs after reset", env._get_obs().round(2))
env.step(A[10].astype(np.float64)); print("after step A[10]", env._get_obs().round(2), "recorded row 11", S[11].round(2))
