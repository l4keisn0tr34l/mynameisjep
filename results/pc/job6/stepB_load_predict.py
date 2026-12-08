"""JOB_6 step B: load MMBench2 base tokenizer+dynamics and make one conditioned next-frame prediction (cup-catch).
Uses the repo's own loaders/sampler (interactive.py) and its DMControl env recipe (suite + action_scale + 2-step
action repeat, camera 0, 224x224) without importing the heavy `envs` package. Also verifies the action-slot index."""
import json, sys, time, argparse
from pathlib import Path
import numpy as np, torch

REPO = Path.home() / "ext_repos/job6/repo/src"; CK = Path.home() / "ext_repos/job6/ckpt/base"
sys.path.insert(0, str(REPO))
import interactive as I
from model import temporal_patchify
from dm_control import suite
from dm_control.suite.wrappers import action_scale

p = argparse.ArgumentParser(); p.add_argument("--device", default="cpu"); a = p.parse_args()
dev = torch.device(a.device); torch.manual_seed(0); np.random.seed(0)
t0 = time.time()
tok, ti = I.load_tokenizer_from_ckpt(str(CK / "tokenizer.pt"), dev)
PF = 2
dyn, rew, pol, di = I.load_dynamics_from_ckpt(str(CK / "dynamics.pt"), device=dev, d_bottleneck=ti["d_bottleneck"],
                                              n_latents=ti["n_latents"], packing_factor=PF)
load_s = time.time() - t0
H, W, C, patch = ti["H"], ti["W"], ti["C"], ti["patch"]; ns, ds, k_max = di["n_spatial"], di["d_spatial"], di["k_max"]
sched = I.make_tau_schedule(k_max=k_max, schedule="shortcut", d=0.125)
meta = json.load(open(REPO.parent / "tasks.json"))["cup-catch"]
lang = torch.tensor(meta["text_embedding"], dtype=torch.float32, device=dev).unsqueeze(0)
assert lang.numel() == di["lang_dim"], (lang.numel(), di["lang_dim"])
act_dim = int(meta["action_dim"])

# env recipe identical to envs/dmcontrol.make_env for 'cup-catch' (rgb)
env = action_scale.Wrapper(suite.load("ball_in_cup", "catch", task_kwargs={"random": 0}, visualize_reward=False), minimum=-1., maximum=1.)
def frame(): return torch.from_numpy(env.physics.render(H, W, 0).copy()).permute(2, 0, 1).float().div(255)
def repeat_step(act):
    for _ in range(2): env.step(act.astype(np.float32))
def enc(fr):
    pt = temporal_patchify(fr.view(1, 1, C, H, W).to(dev), patch)
    z, _ = tok.encoder(pt)
    return I.pack_bottleneck_to_spatial(z, n_spatial=ns, k=PF)[0, 0]
def dec(z):
    return I.decode_single_packed_frame(tok.decoder, z_packed=z, H=H, W=W, C=C, patch=patch, packing_factor=PF, d_bottleneck=ti["d_bottleneck"])

env.reset(); rng = np.random.default_rng(1)
frames = [frame()]; acts = [np.zeros(act_dim, np.float32)]
for _ in range(4):          # 4 real context frames; acts[k] = action that produced frame k (backward convention)
    ac = rng.uniform(-1, 1, act_dim).astype(np.float32); repeat_step(ac); frames.append(frame()); acts.append(ac)
ctx = frames[1:5]; ctx_acts = acts[1:5]       # frames 1..4 as context
with torch.inference_mode():
    past = torch.stack([enc(f) for f in ctx]).unsqueeze(0)      # (1,4,ns,ds)
    nxt = rng.uniform(-1, 1, act_dim).astype(np.float32); repeat_step(nxt); truth = frame()

    def predict(next_action16, mask16, seed=0):
        al = torch.zeros(1, 5, 16)
        for k in range(4):                       # actions_local[k] = action that produced context frame k
            al[0, k, :act_dim] = torch.from_numpy(ctx_acts[k])
        al[0, 4] = next_action16                 # current action, produces the predicted frame
        al = al.to(dev); m = mask16.view(1, 1, 16).expand(1, 5, 16).to(dev)
        torch.manual_seed(seed)
        z, inst = I.sample_one_timestep_packed(dyn, past_packed=past, k_max=k_max, sched=sched, actions=al, act_mask=m,
                                                use_amp=False, tau_ctx=0.01, lang_emb=lang, z_prev=past[:, -1], tau_init=0.125)
        return z, inst
    mask = torch.zeros(16); mask[:act_dim] = 1
    a16 = torch.zeros(16); a16[:act_dim] = torch.from_numpy(nxt)
    t1 = time.time(); z_true_act, inst = predict(a16, mask); pred_s = time.time() - t1
    pred = dec(z_true_act[0] if z_true_act.dim() == 4 else z_true_act)
    mse = lambda x, y: float((x.cpu() - y.cpu()).pow(2).mean())
    last = ctx[-1]
    # action-index check: one nonzero action in each slot vs zeros (same seed)
    z0, _ = predict(torch.zeros(16), mask)
    sens = {}
    for slot in (0, 1, act_dim, 5):
        v = torch.zeros(16); v[slot] = 1.0
        zs, _ = predict(v, mask); sens[f"slot{slot}_nonzero_vs_zero_latent_rms"] = float((zs - z0).pow(2).mean().sqrt())
    zr, _ = predict(torch.zeros(16), mask, seed=1); sens["zero_action_other_seed_rms(noise floor)"] = float((zr - z0).pow(2).mean().sqrt())
res = {"device": str(dev), "load_seconds": round(load_s, 1), "one_prediction_seconds": round(pred_s, 2),
       "tokenizer_info": ti, "dyn_info": {k: v for k, v in di.items()}, "schedule": {k: v for k, v in sched.items() if k in ("K", "dt")},
       "n_params_tokenizer_M": round(sum(p.numel() for p in tok.parameters()) / 1e6, 1), "n_params_dynamics_M": round(sum(p.numel() for p in dyn.parameters()) / 1e6, 1),
       "frame_size": [H, W], "action_dim": act_dim, "env_action_repeat": 2, "env_control_timestep_s": 0.02, "model_step_s": 0.04, "max_episode_model_steps": meta["max_episode_steps"],
       "instability": float(inst), "pred_vs_truth_mse": mse(pred, truth), "persistence_vs_truth_mse": mse(last, truth),
       "action_slot_sensitivity": sens, "PASS_prediction_ran": True}
print(json.dumps(res, indent=1)); json.dump(res, open(Path.home() / "jepresearch/results/pc/job6/stepB_result.json", "w"), indent=1)
import PIL.Image as Im
strip = torch.cat([last, truth, pred.cpu().clamp(0, 1)], dim=2).mul(255).byte().permute(1, 2, 0).numpy()
Im.fromarray(strip).save(Path.home() / "jepresearch/results/pc/job6/stepB_last_truth_pred.png")
