"""JOB_6b (docs/pc_jobs/JOB_6b.md + clarification): step 1 diagnostics on cached JOB_6 data, step 2 competence and step 3 drift gate on fresh set C.
Reuses the JOB_6 functions from results/pc/job6/stepC.py (loaded with --stage none). One process (the readout MLP is refit with seed 0, saved)."""
import json, sys, time, runpy
from pathlib import Path
import numpy as np, torch

SC = Path.home() / "jepresearch/results/pc/job6/stepC.py"; OUT = Path.home() / "jepresearch/results/pc/job6b"; OUT.mkdir(exist_ok=True, parents=True)
stage = sys.argv[1] if len(sys.argv) > 1 else "all"; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
sys.argv = [str(SC), "--stage", "none", "--device", "cuda", "--batch", "4"]
S = runpy.run_path(str(SC), run_name="stepc")
I, tok, ti, dev, amp, DATA = S["I"], S["tok"], S["ti"], S["dev"], S["amp"], S["DATA"]
H, W, C, patch, PF, T0 = S["H"], S["W"], S["C"], S["patch"], S["PF"], S["T0"]
NS, DS = S["ns"], S["ds"]; encode, free_run, lang1, act_dim = S["encode"], S["free_run"], S["lang1"], S["act_dim"]
suite, action_scale = S["suite"], S["action_scale"]

def roundtrip(Z):                                   # (...,NS*DS) latents -> latents of the decoded, uint8-quantised, re-encoded frames
    sh = Z.shape[:-1]; flat = Z.reshape(-1, NS, DS); out = []
    with torch.inference_mode():
        for i in range(0, len(flat), 64):
            zz = torch.from_numpy(flat[i:i + 64]).to(dev)
            zb = I.unpack_spatial_to_bottleneck(zz.unsqueeze(1), k=PF, d_bottleneck=ti["d_bottleneck"])
            with torch.autocast(device_type=dev.type, enabled=amp):
                fr = I.temporal_unpatchify(tok.decoder(zb), H, W, C, patch)[:, 0].clamp(0, 1)
            out.append(encode((fr.float() * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()))
    return np.concatenate(out).reshape(*sh, -1)

def poserr(St, true):                               # mean over ball and cup of Euclid (x,z) error; St,true (...,12)
    d = lambda c: np.linalg.norm(St[..., c] - true[..., c], axis=-1)
    return 0.5 * (d([8, 9]) + d([10, 11]))

rds, info, _, _ = S["fit_readouts"](); rd = rds["mlp"]
def readout_rt(Z): return rd(roundtrip(Z).reshape(-1, NS * DS)).reshape(*Z.shape[:-1], -1)
def readout_raw(Z): return rd(Z.reshape(-1, NS * DS)).reshape(*Z.shape[:-1], -1)

def step1():
    FR, SB, AB = S["load_set"]("B"); LB = S["latents"]("B"); n = 64
    pm = np.load(DATA / "pred_model.npy")                          # (64,64,4096) predicted latents from JOB_6 variant run
    res = {"readout_info": info}
    for h in (1, 8):
        p, t, last, prev = pm[:, h - 1], LB[:, T0 + h], LB[:, T0], LB[:, T0 + h - 1]
        mse = lambda x, y: float(np.mean((x - y) ** 2))
        cor = lambda x, y: np.array([np.corrcoef(x[:, d], y[:, d])[0, 1] for d in range(x.shape[1])])
        c_lvl, c_dlt = cor(p, t), cor(p - last, t - last)
        res[f"h{h}"] = {"latent_mse_pred_vs_enc_true": mse(p, t), "latent_mse_consecutive_true_frames": mse(t, prev),
                        "latent_mse_persistence_vs_enc_true": mse(last, t), "median_dim_corr_levels": float(np.nanmedian(c_lvl)),
                        "median_dim_corr_deltas_from_last": float(np.nanmedian(c_dlt)), "frac_dims_corr_gt_0.5_levels": float(np.nanmean(c_lvl > 0.5))}
    res["conventions_checked_vs_interactive.py"] = [
        "latent layout: encoder output (B,1,L=64,Db=64) packed with pack_bottleneck_to_spatial(k=2) -> (32,128), same function and order as interactive._encode_frame_to_packed; sampler output is reshaped (B,32,128) the same way (no permutation)",
        "no extra scale/normalisation is applied in interactive.py to z_hist, encoder outputs or sampler outputs; none applied here; predicted latent mean/std 0.788/0.781 vs encoder 0.781 (stepC5)",
        "context handling: backward action convention, actions_local[:,k] = action that produced past[k], last slot = current action, 16-slot padded with mask, ctx_window 24, z_prev warm start tau_init 0.125, tau_ctx 0.01, shortcut K=8: copied from interactive._build_local_window / _render_step_sync",
        "frame input to the encoder: uint8 render /255 in [0,1], bilinear NOT needed (render 224x224 = model size); autocast on CUDA as interactive (use_amp default)"]
    # round-trip floor on TRUE latents (set B), persistence through the pipeline too
    hs = (1, 8, 16, 32, 64); fl, raw, pers_rt = {}, {}, {}
    for h in hs:
        truth = SB[:, T0 + h]
        fl[h] = float(poserr(readout_rt(LB[:, T0 + h]), truth).mean()); raw[h] = float(poserr(readout_raw(LB[:, T0 + h]), truth).mean())
        pers_rt[h] = float(poserr(readout_rt(LB[:, T0]), truth).mean())
    res["round_trip_floor_true_latents"] = fl; res["raw_floor_true_latents"] = raw; res["persistence_through_pipeline"] = pers_rt
    res["floor_h1_ge_0.03"] = bool(fl[1] >= 0.03)
    json.dump(res, open(OUT / "step1.json", "w"), indent=1); print(json.dumps(res, indent=1))

def rollout_c(seed, steps):
    env = action_scale.Wrapper(suite.load("ball_in_cup", "catch", task_kwargs={"random": seed}, visualize_reward=False), minimum=-1., maximum=1.)
    rng = np.random.default_rng(10_000 + seed); ts = env.reset(); p = env.physics
    st = lambda: np.concatenate([p.data.qpos, p.data.qvel, p.named.data.xpos["ball"][[0, 2]], p.named.data.xpos["cup"][[0, 2]]]).astype(np.float32)
    fr = [p.render(H, W, 0).copy()]; Sx = [st()]; A = []; R = []
    for _ in range(steps):
        ac = rng.uniform(-1, 1, act_dim).astype(np.float32); A.append(ac); r = 0.0
        for _ in range(2): ts = env.step(ac); r += float(ts.reward or 0)
        fr.append(p.render(H, W, 0).copy()); Sx.append(st()); R.append(r)
    return np.stack(fr), np.stack(Sx), np.stack(A), np.array(R, np.float32)

def data_c(n=32, steps=260):
    f = DATA / "setC.npz"
    if f.exists(): return
    t = time.time(); out = [rollout_c(3000 + e, steps) for e in range(n)]
    np.savez_compressed(f, frames=np.stack([o[0] for o in out]), states=np.stack([o[1] for o in out]), actions=np.stack([o[2] for o in out]), rewards=np.stack([o[3] for o in out]))
    print("setC saved", f.stat().st_size / 1e9, "GB", round(time.time() - t), "s", flush=True)

def step23():
    data_c(); z = np.load(DATA / "setC.npz"); FR, SC_, AC_, RW = z["frames"], z["states"], z["actions"], z["rewards"]; n = FR.shape[0]; h = 256
    lf = DATA / "latC.npy"
    if lf.exists(): LC = np.load(lf)
    else: LC = encode(FR.reshape(-1, *FR.shape[2:])).reshape(n, FR.shape[1], -1); np.save(lf, LC)
    shuf = np.stack([np.random.default_rng(7).permutation(AC_[i, T0:T0 + h], axis=0) for i in range(n)])
    def run(af, name):
        f = DATA / f"predC_{name}.npy"
        if f.exists(): return np.load(f)
        outl = []
        for i in range(0, n, 4):
            sl = slice(i, i + 4)
            zc = torch.from_numpy(LC[sl, 1:5].reshape(-1, 4, NS, DS)).to(dev); ac = torch.from_numpy(AC_[sl, 0:4]).to(dev)
            with torch.inference_mode(): zz = free_run(zc, ac, torch.from_numpy(af[sl]).to(dev), lang1)
            outl.append(zz.float().cpu().numpy().reshape(zz.shape[0], h, -1)); print("run", name, i, flush=True)
        r = np.concatenate(outl); np.save(f, r); return r
    zm, zs = run(AC_[:, T0:T0 + h], "model"), run(shuf, "shuffled")
    true = SC_[:, T0 + 1:T0 + 1 + h]
    E = {"model": poserr(readout_rt(zm), true), "shuffled": poserr(readout_rt(zs), true),
         "persistence": poserr(readout_rt(np.repeat(LC[:, T0:T0 + 1], h, axis=1)), true),
         "floor": poserr(readout_rt(LC[:, T0 + 1:T0 + 1 + h]), true),
         "persistence_raw_state": poserr(np.repeat(SC_[:, T0:T0 + 1], h, axis=1), true)}
    A_ = {k: E[k] - E["floor"] for k in ("model", "shuffled", "persistence")}
    rng = np.random.default_rng(11); bi = rng.integers(n, size=(10000, n)); res = {"n_episodes": n, "horizon": h, "readout": "mlp (JOB_6, refit seed 0)", "readout_fit": info}
    ci = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
    for hh in (8, 32):
        r = {}
        for b in ("persistence", "shuffled"):
            num, den = A_["model"][:, hh - 1], A_[b][:, hh - 1]; q = num[bi].mean(1) / den[bi].mean(1)
            r[b] = {"ratio": float(num.mean() / den.mean()), "ci95": ci(q), "PASS": bool(num.mean() / den.mean() <= 0.95 and np.quantile(q, 0.975) < 1)}
        raw = A_["model"][:, hh - 1]; q = raw[bi].mean(1) / E["persistence_raw_state"][:, hh - 1][bi].mean(1)
        r["secondary_vs_raw_state_persistence"] = {"ratio": float(raw.mean() / E["persistence_raw_state"][:, hh - 1].mean()), "ci95": ci(q)}
        res[f"h{hh}"] = r
    res["PASS_competent_h8_h32"] = all(res[f"h{hh}"][b]["PASS"] for hh in (8, 32) for b in ("persistence", "shuffled"))
    m = A_["model"]; G = m[:, 255].mean() / m[:, 7].mean(); Gs = m[bi, 255].mean(1) / m[bi, 7].mean(1)
    win = m[:, 240:256].mean(1); w0 = m[:, 4:8].mean(1); Gw = win[bi].mean(1) / w0[bi].mean(1)
    res["step3_G_h256_over_h8"] = {"G": float(G), "ci95": ci(Gs), "drift_exists": bool(G >= 1.5 and np.quantile(Gs, 0.025) > 1)}
    res["step3_G_windowed_h241_256_over_h5_8_descriptive"] = {"G": float(win.mean() / w0.mean()), "ci95": ci(Gw)}
    caught = (RW[:, :T0 + h] > 0).any(1)
    res["strata"] = {"episodes_with_any_reward": int(caught.sum()), "episodes_without": int((~caught).sum())}
    for nm, msk in (("catch", caught), ("miss", ~caught)):
        if msk.sum() >= 3:
            mm = m[msk]; k = msk.sum(); b2 = rng.integers(k, size=(10000, k))
            res["strata"][nm] = {"n": int(k), "G": float(mm[:, 255].mean() / mm[:, 7].mean()), "ci95": ci(mm[b2, 255].mean(1) / mm[b2, 7].mean(1))}
    inc = RW[:, T0 + 255] > 0                                         # ball in cup at the h=256 step
    res["strata"]["ball_in_cup_at_h256_n"] = int(inc.sum())
    res["error_vs_horizon"] = {k: v.mean(0).tolist() for k, v in E.items()}; res["above_floor_vs_horizon"] = {k: v.mean(0).tolist() for k, v in A_.items()}
    json.dump(res, open(OUT / "step2_3.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if "vs_horizon" not in k}, indent=1))

if stage in ("step1", "all"): step1()
if stage in ("step23", "all"): step23()
