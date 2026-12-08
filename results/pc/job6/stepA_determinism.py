"""JOB_6 step A: dm_control ball_in_cup/catch (cup-catch) determinism and state access (CPU).
Two runs with the same seed and the same 200 random actions, plus a different seed as a control."""
import json, numpy as np
from dm_control import suite

def run(seed):
    env = suite.load("ball_in_cup", "catch", task_kwargs={"random": seed})
    spec = env.action_spec()
    actions = np.random.default_rng(12345).uniform(spec.minimum, spec.maximum, size=(200, *spec.shape))
    env.reset(); p = env.physics
    snap = lambda: np.concatenate([p.data.qpos, p.data.qvel, p.named.data.xpos["ball"], p.named.data.xpos["cup"]])
    trace = [snap()]
    for a in actions:
        env.step(a); trace.append(snap())
    meta = {"action_dim": int(spec.shape[0]), "action_min": spec.minimum.tolist(), "action_max": spec.maximum.tolist(),
            "control_timestep_s": float(env.control_timestep()), "physics_timestep_s": float(p.model.opt.timestep),
            "physics_substeps_per_control_step": int(round(env.control_timestep() / p.model.opt.timestep)),
            "qpos_dim": int(p.model.nq), "qvel_dim": int(p.model.nv), "episode_time_limit_s": float(env._time_limit) if hasattr(env, "_time_limit") else None,
            "bodies": [p.model.id2name(i, "body") for i in range(p.model.nbody)]}
    return np.stack(trace), meta

a, meta = run(7); b, _ = run(7); c, _ = run(8)
d = float(np.abs(a - b).max())
res = {"max_abs_diff_same_seed": d, "PASS_identical_1e-9": d <= 1e-9, "different_seed_trace_differs": bool(np.abs(a - c).max() > 1e-6),
       "steps": 200, "recorded_per_step": "qpos, qvel, ball xpos, cup xpos", "trace_dim": int(a.shape[1]), **meta}
print(json.dumps(res, indent=1)); json.dump(res, open("results/pc/job6/stepA_result.json", "w"), indent=1)
