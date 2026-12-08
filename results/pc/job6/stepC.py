"""JOB_6 step C (GPU): memory/speed, data, readout floor, competence for the MMBench2 base world model on cup-catch.
Fixed before running; follows docs/pc_jobs/JOB_6.md. Sampler settings = interactive.py defaults (shortcut K=8, d=0.125,
tau_ctx 0.01, tau_init 0.125, ctx_window 24, packing 2), AMP on CUDA. Stages are cached under ~/ext_repos/job6/data.
Usage: run_combo.sh stepC.py --stage {c1,data,readout,compete,all} [--device cuda] [--episodes N] [--horizon H]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

HOME = Path.home(); REPO = HOME / "ext_repos/job6/repo/src"; CK = HOME / "ext_repos/job6/ckpt/base"
DATA = HOME / "ext_repos/job6/data"; OUT = HOME / "jepresearch/results/pc/job6"
sys.path.insert(0, str(REPO))
import interactive as I
from model import temporal_patchify
from dm_control import suite
from dm_control.suite.wrappers import action_scale

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="all"); ap.add_argument("--device", default="cuda")
ap.add_argument("--episodes", type=int, default=64); ap.add_argument("--steps", type=int, default=128)
ap.add_argument("--horizon", type=int, default=64); ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--tag", default="")
a = ap.parse_args()
dev = torch.device(a.device); DATA.mkdir(exist_ok=True, parents=True)
PF, CTX_WIN, T0 = 2, 24, 4                  # context frames 1..4 are real; free-run starts at frame 5

tok, ti = I.load_tokenizer_from_ckpt(str(CK / "tokenizer.pt"), dev)
dyn, _, _, di = I.load_dynamics_from_ckpt(str(CK / "dynamics.pt"), device=dev, d_bottleneck=ti["d_bottleneck"],
                                          n_latents=ti["n_latents"], packing_factor=PF)
H, W, C, patch = ti["H"], ti["W"], ti["C"], ti["patch"]; ns, ds, k_max = di["n_spatial"], di["d_spatial"], di["k_max"]
sched = I.make_tau_schedule(k_max=k_max, schedule="shortcut", d=0.125)
meta = json.load(open(REPO.parent / "tasks.json"))["cup-catch"]; act_dim = int(meta["action_dim"])
lang1 = torch.tensor(meta["text_embedding"], dtype=torch.float32, device=dev).unsqueeze(0)
amp = dev.type == "cuda"
mask16 = torch.zeros(16); mask16[:act_dim] = 1

def encode(frames_u8):                       # (N,H,W,3) uint8 -> (N,ns,ds) float32, batched
    out = []
    with torch.inference_mode():
        for i in range(0, len(frames_u8), 32):
            x = torch.from_numpy(frames_u8[i:i + 32]).to(dev).permute(0, 3, 1, 2).float().div(255)
            pt = temporal_patchify(x.unsqueeze(1), patch)
            with torch.autocast(device_type=dev.type, enabled=amp):
                z, _ = tok.encoder(pt)
            out.append(I.pack_bottleneck_to_spatial(z, n_spatial=ns, k=PF)[:, 0].float().cpu())
    return torch.cat(out).numpy()

def step(past, al, lang):                    # past (B,t,ns,ds), al (B,t+1,16) -> z (B,ns,ds)
    B = past.shape[0]
    m = mask16.to(dev).view(1, 1, 16).expand(B, past.shape[1] + 1, 16)
    z, _ = I.sample_one_timestep_packed(dyn, past_packed=past, k_max=k_max, sched=sched, actions=al, act_mask=m,
                                        use_amp=amp, tau_ctx=0.01, lang_emb=lang.expand(B, -1), z_prev=past[:, -1], tau_init=0.125)
    return z.reshape(B, ns, ds)

def free_run(z_ctx, acts_ctx, acts_future, lang):
    """z_ctx (B,4,ns,ds) real latents; acts_ctx (B,4,act_dim) actions that produced them; acts_future (B,h,act_dim)."""
    B, h = acts_future.shape[0], acts_future.shape[1]
    zs = [z_ctx[:, i] for i in range(z_ctx.shape[1])]; acts = [acts_ctx[:, i] for i in range(acts_ctx.shape[1])]
    out = []
    for k in range(h):
        acts.append(acts_future[:, k]); g = len(zs); s = max(0, g - CTX_WIN)
        past = torch.stack(zs[s:g], 1)
        al = torch.zeros(B, past.shape[1] + 1, 16, device=dev)
        al[:, :, :act_dim] = torch.stack(acts[s:g + 1], 1)
        z = step(past, al, lang); zs.append(z); out.append(z)
    return torch.stack(out, 1)               # (B,h,ns,ds)

def rollout_env(seed, steps):
    env = action_scale.Wrapper(suite.load("ball_in_cup", "catch", task_kwargs={"random": seed}, visualize_reward=False), minimum=-1., maximum=1.)
    rng = np.random.default_rng(10_000 + seed); env.reset(); p = env.physics
    st = lambda: np.concatenate([p.data.qpos, p.data.qvel, p.named.data.xpos["ball"][[0, 2]], p.named.data.xpos["cup"][[0, 2]]]).astype(np.float32)
    fr = [p.render(H, W, 0).copy()]; S = [st()]; A = []
    for _ in range(steps):
        ac = rng.uniform(-1, 1, act_dim).astype(np.float32); A.append(ac)
        for _ in range(2): env.step(ac)
        fr.append(p.render(H, W, 0).copy()); S.append(st())
    return np.stack(fr), np.stack(S), np.stack(A)

def c1():
    res = {}
    torch.cuda.reset_peak_memory_stats() if amp else None
    fr, S, A = rollout_env(5, 8)
    z = torch.from_numpy(encode(fr[1:5])).to(dev)[None]; ac = torch.from_numpy(A[None, 0:4]).to(dev)
    with torch.inference_mode():
        free_run(z, ac, torch.from_numpy(A[None, 4:5]).to(dev), lang1)          # warm-up
        for name, h in (("one_step", 1), ("free_run_64", 64)):
            if amp: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            fa = torch.from_numpy(np.random.default_rng(3).uniform(-1, 1, (1, h, act_dim)).astype(np.float32)).to(dev)
            t = time.time(); free_run(z, ac, fa, lang1)
            if amp: torch.cuda.synchronize()
            dt = time.time() - t
            res[name] = {"seconds": dt, "steps_per_s": h / dt, "peak_alloc_GB": torch.cuda.max_memory_allocated() / 1e9 if amp else None,
                         "peak_reserved_GB": torch.cuda.max_memory_reserved() / 1e9 if amp else None}
    res["PASS_peak_le_7.5GB"] = bool(amp and res["free_run_64"]["peak_reserved_GB"] <= 7.5)
    json.dump(res, open(OUT / f"stepC1_vram{a.tag}.json", "w"), indent=1); print(json.dumps(res, indent=1))

def data():
    for name, base in (("A", 1000), ("B", 2000)):
        f = DATA / f"set{name}{a.tag}.npz"
        if f.exists(): continue
        t = time.time(); FR, SS, AA = [], [], []
        for e in range(a.episodes):
            fr, S, A = rollout_env(base + e, a.steps); FR.append(fr); SS.append(S); AA.append(A)
        np.savez_compressed(f, frames=np.stack(FR), states=np.stack(SS), actions=np.stack(AA))
        print(name, "saved", f.stat().st_size / 1e9, "GB", round(time.time() - t), "s", flush=True)

def load_set(name):
    z = np.load(DATA / f"set{name}{a.tag}.npz"); return z["frames"], z["states"], z["actions"]

def latents(name):
    f = DATA / f"lat{name}{a.tag}.npy"
    if f.exists(): return np.load(f)
    fr, _, _ = load_set(name); n, T = fr.shape[:2]
    L = encode(fr.reshape(n * T, *fr.shape[2:])).reshape(n, T, -1); np.save(f, L); return L

TARGETS = ["qpos0", "qpos1", "qpos2", "qpos3", "qvel0", "qvel1", "qvel2", "qvel3", "ball_x", "ball_z", "cup_x", "cup_z"]
POS = [8, 9, 10, 11]

def fit_readouts():
    LA, LB = latents("A"), latents("B"); SA, SB = load_set("A")[1], load_set("B")[1]
    n = LA.shape[0]; XA, YA = LA.reshape(-1, LA.shape[-1]), SA.reshape(-1, SA.shape[-1]); XB, YB = LB.reshape(-1, LB.shape[-1]), SB.reshape(-1, SB.shape[-1])
    mu, sd = XA.mean(0), XA.std(0) + 1e-6; ym, ys = YA.mean(0), YA.std(0) + 1e-6
    nx = lambda X: (X - mu) / sd
    # ridge, alpha chosen by 4-fold episode-grouped CV on set A (never on B)
    folds = np.array_split(np.arange(n), 4); T = LA.shape[1]; best = None
    Xn, Yn = nx(XA), (YA - ym) / ys
    for alpha in (1e1, 1e2, 1e3, 1e4, 1e5):
        err = 0
        for f in folds:
            te = np.zeros(n, bool); te[f] = True; tm = np.repeat(te, T)
            Xtr, Ytr = Xn[~tm], Yn[~tm]
            Wt = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
            err += np.mean((Xn[tm] @ Wt - Yn[tm])[:, POS] ** 2)
        if best is None or err < best[0]: best = (err, alpha)
    alpha = best[1]; Wr = np.linalg.solve(Xn.T @ Xn + alpha * np.eye(Xn.shape[1]), Xn.T @ Yn)
    ridge = lambda X: (nx(X) @ Wr) * ys + ym
    # small MLP (2 x 512), early-stopped on the last 8 episodes of set A
    torch.manual_seed(0); ntr = (n - 8) * T
    net = torch.nn.Sequential(torch.nn.Linear(Xn.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, Yn.shape[1])).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    Xt, Yt = torch.tensor(Xn, dtype=torch.float32, device=dev), torch.tensor(Yn, dtype=torch.float32, device=dev); bestv, bs = 1e9, None
    for ep in range(300):
        perm = torch.randperm(ntr, device=dev)
        for i in range(0, ntr, 512):
            idx = perm[i:i + 512]; loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): v = float(((net(Xt[ntr:]) - Yt[ntr:])[:, POS] ** 2).mean())
        if v < bestv: bestv, bs = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(bs)
    def mlp(X):
        with torch.no_grad(): return net(torch.tensor(nx(X), dtype=torch.float32, device=dev)).cpu().numpy() * ys + ym
    return {"ridge": ridge, "mlp": mlp}, {"ridge_alpha": alpha, "mlp_val_mse_A": bestv, "ridge_cv_mse_A": best[0]}, (XB, YB), (ym, ys)

def readout():
    rds, info, (XB, YB), _ = fit_readouts(); res = {"selection": info, "targets": TARGETS}
    sd = YB.std(0)
    for name, f in rds.items():
        rm = np.sqrt(((f(XB) - YB) ** 2).mean(0)); rel = rm / sd
        res[name] = {"rmse_over_std_per_target": dict(zip(TARGETS, rel.tolist())), "PASS_all_ball_cup_pos_le_0.25": bool(np.all(rel[POS] <= 0.25))}
    res["selected_by_set_A_validation"] = "ridge" if info["ridge_cv_mse_A"] <= info["mlp_val_mse_A"] else "mlp"
    json.dump(res, open(OUT / f"stepC3_readout{a.tag}.json", "w"), indent=1); print(json.dumps(res, indent=1)); return res

def compete():
    rds, info, _, _ = fit_readouts(); sel = "ridge" if info["ridge_cv_mse_A"] <= info["mlp_val_mse_A"] else "mlp"; rd = rds[sel]
    FR, SB, AB = load_set("B"); LB = latents("B"); n = FR.shape[0]; h = a.horizon
    base = np.random.default_rng(7)
    shuf = np.stack([base.permutation(AB[i, T0:T0 + h], axis=0) for i in range(n)])        # shuffled future actions (control)
    def run(acts_future):
        out = []
        for i in range(0, n, a.batch):
            sl = slice(i, i + a.batch)
            zc = torch.from_numpy(LB[sl, 1:5].reshape(-1, 4, ns, ds)).to(dev); ac = torch.from_numpy(AB[sl, 0:4]).to(dev)
            af = torch.from_numpy(acts_future[sl]).to(dev)
            with torch.inference_mode(): z = free_run(zc, ac, af, lang1)
            out.append(z.float().cpu().numpy().reshape(z.shape[0], h, -1)); print("run batch", i, flush=True)
        return np.concatenate(out)
    zm, zs = run(AB[:, T0:T0 + h]), run(shuf)
    true = SB[:, T0 + 1:T0 + 1 + h]                                                       # state after each future action (frame 4+k)
    pers = np.repeat(SB[:, T0:T0 + 1], h, axis=1)
    enc_true = rd(LB[:, T0 + 1:T0 + 1 + h].reshape(-1, LB.shape[-1])).reshape(n, h, -1)  # readout floor: encoded TRUE frames
    def pe(S):                                   # mean over ball and cup of the Euclidean (x,z) error vs true state
        d = lambda cols: np.linalg.norm(S[..., cols] - true[..., cols], axis=-1)
        return 0.5 * (d([8, 9]) + d([10, 11]))
    err = {"model": pe(rd(zm.reshape(-1, zm.shape[-1])).reshape(n, h, -1)), "shuffled": pe(rd(zs.reshape(-1, zs.shape[-1])).reshape(n, h, -1)),
           "persistence": pe(pers), "readout_floor": pe(enc_true)}           # (n,h): mean over ball and cup of Euclid (x,z) error
    rng = np.random.default_rng(11); bi = rng.integers(n, size=(10000, n)); res = {"readout": sel, "n_episodes": n, "horizon": h}
    for hh in (8, 32, 64):
        if hh > h: continue
        r = {}
        for base_name in ("persistence", "shuffled"):
            num, den = err["model"][:, hh - 1], err[base_name][:, hh - 1]
            ratios = num[bi].mean(1) / den[bi].mean(1)
            r[base_name] = {"ratio": float(num.mean() / den.mean()), "ci95": np.quantile(ratios, [0.025, 0.975]).tolist(), "PASS": bool(num.mean() / den.mean() <= 0.95 and np.quantile(ratios, 0.975) < 1)}
        res[f"h{hh}"] = r
    res["PASS_competent_h8_h32"] = (all(res[f"h{hh}"][b]["PASS"] for hh in (8, 32) for b in ("persistence", "shuffled")) if h >= 32 else None)  # None = h8/h32 not evaluated
    res["error_vs_horizon"] = {k: v.mean(0).tolist() for k, v in err.items()}
    json.dump(res, open(OUT / f"stepC4_competence{a.tag}.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "error_vs_horizon"}, indent=1))

def diag():
    """Diagnostic only (does not change C1-C4): is the h=1 failure a model failure or a pipeline/readout problem?"""
    FR, SB, AB = load_set("B"); LB = latents("B"); n = 8; res = {}
    zc = torch.from_numpy(LB[:n, 1:5].reshape(-1, 4, ns, ds)).to(dev); ac = torch.from_numpy(AB[:n, 0:4]).to(dev)
    with torch.inference_mode():
        z = free_run(zc, ac, torch.from_numpy(AB[:n, 4:12]).to(dev), lang1).float().cpu().numpy().reshape(n, 8, -1)
    tru = LB[:n, 5:13]; last = np.repeat(LB[:n, 4:5], 8, axis=1)
    res["latent_mse_pred_vs_enc_true"] = np.mean((z - tru) ** 2, axis=(0, 2)).tolist()
    res["latent_mse_persist_vs_enc_true"] = np.mean((last - tru) ** 2, axis=(0, 2)).tolist()
    res["latent_var_across_frames"] = float(LB[:n].reshape(-1, LB.shape[-1]).var(0).mean())
    res["pred_latent_mean_std"] = [float(z.mean()), float(z.std())]; res["enc_latent_mean_std"] = [float(tru.mean()), float(tru.std())]
    # pixel check: decode predicted latent at h=1 and h=8 vs true frame, vs persistence (last real frame)
    px = {}
    with torch.inference_mode():
        for hh in (1, 8):
            e_pred, e_pers, e_rec = [], [], []
            for i in range(n):
                zp = torch.from_numpy(z[i, hh - 1].reshape(ns, ds)).to(dev)
                dec = I.decode_single_packed_frame(tok.decoder, z_packed=zp, H=H, W=W, C=C, patch=patch, packing_factor=PF, d_bottleneck=ti["d_bottleneck"]).cpu()
                truth = torch.from_numpy(FR[i, 4 + hh]).permute(2, 0, 1).float() / 255; lastf = torch.from_numpy(FR[i, 4]).permute(2, 0, 1).float() / 255
                rec = I.decode_single_packed_frame(tok.decoder, z_packed=torch.from_numpy(tru[i, hh - 1].reshape(ns, ds)).to(dev), H=H, W=W, C=C, patch=patch, packing_factor=PF, d_bottleneck=ti["d_bottleneck"]).cpu()
                e_pred.append(float((dec - truth).pow(2).mean())); e_pers.append(float((lastf - truth).pow(2).mean())); e_rec.append(float((rec - truth).pow(2).mean()))
            px[f"h{hh}"] = {"pred_pixel_mse": float(np.mean(e_pred)), "persistence_pixel_mse": float(np.mean(e_pers)), "tokenizer_recon_pixel_mse": float(np.mean(e_rec))}
    res["pixel"] = px
    # readout applied to ENCODED true latents vs to PREDICTED latents at h=1 (position error)
    rds, info, _, _ = fit_readouts(); rd = rds["mlp"]; t = SB[:n, 5:13]
    d = lambda S, cols: np.linalg.norm(S[..., cols] - t[..., cols], axis=-1)
    for nm, L in (("pred", z), ("enc_true", tru)):
        S = rd(L.reshape(-1, L.shape[-1])).reshape(n, 8, -1); res[f"readout_pos_err_{nm}"] = (0.5 * (d(S, [8, 9]) + d(S, [10, 11]))).mean(0).tolist()
    json.dump(res, open(OUT / "stepC5_diagnostic.json", "w"), indent=1); print(json.dumps(res, indent=1))

def compete_rt():
    """POST-HOC VARIANT (decided after the registered-style C4 failed with the diagnostic in stepC5_diagnostic.json):
    same free-runs as C4, but each predicted latent is decoded to a frame, quantised to uint8, re-encoded with the tokenizer encoder
    (as real frames are) and only then passed through the SAME readout. Does not replace C4."""
    rds, info, _, _ = fit_readouts(); sel = "ridge" if info["ridge_cv_mse_A"] <= info["mlp_val_mse_A"] else "mlp"; rd = rds[sel]
    FR, SB, AB = load_set("B"); LB = latents("B"); n = FR.shape[0]; h = a.horizon
    base = np.random.default_rng(7)
    shuf = np.stack([base.permutation(AB[i, T0:T0 + h], axis=0) for i in range(n)])
    def run(acts_future, name):
        f = DATA / f"pred_{name}{a.tag}.npy"
        if f.exists(): return np.load(f)
        out = []
        for i in range(0, n, a.batch):
            sl = slice(i, i + a.batch)
            zc = torch.from_numpy(LB[sl, 1:5].reshape(-1, 4, ns, ds)).to(dev); ac = torch.from_numpy(AB[sl, 0:4]).to(dev)
            with torch.inference_mode(): z = free_run(zc, ac, torch.from_numpy(acts_future[sl]).to(dev), lang1)
            out.append(z.float().cpu().numpy().reshape(z.shape[0], h, -1)); print("run", name, i, flush=True)
        r = np.concatenate(out); np.save(f, r); return r
    zm, zs = run(AB[:, T0:T0 + h], "model"), run(shuf, "shuffled")
    def roundtrip(Z):                                    # (n,h,ns*ds) predicted latents -> readout of re-encoded decoded frames
        flat = Z.reshape(-1, ns, ds); outl = []
        with torch.inference_mode():
            for i in range(0, len(flat), 64):
                zz = torch.from_numpy(flat[i:i + 64]).to(dev)
                zb = I.unpack_spatial_to_bottleneck(zz.unsqueeze(1), k=PF, d_bottleneck=ti["d_bottleneck"])
                with torch.autocast(device_type=dev.type, enabled=amp):
                    fr = I.temporal_unpatchify(tok.decoder(zb), H, W, C, patch)[:, 0].clamp(0, 1)
                u8 = (fr.float() * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                outl.append(encode(u8))
        return np.concatenate(outl).reshape(Z.shape[0], Z.shape[1], -1)
    true = SB[:, T0 + 1:T0 + 1 + h]; pers = np.repeat(SB[:, T0:T0 + 1], h, axis=1)
    def pe(S):
        d = lambda cols: np.linalg.norm(S[..., cols] - true[..., cols], axis=-1)
        return 0.5 * (d([8, 9]) + d([10, 11]))
    err = {"model": pe(rd(roundtrip(zm).reshape(-1, LB.shape[-1])).reshape(n, h, -1)), "shuffled": pe(rd(roundtrip(zs).reshape(-1, LB.shape[-1])).reshape(n, h, -1)), "persistence": pe(pers),
           "readout_floor": pe(rd(LB[:, T0 + 1:T0 + 1 + h].reshape(-1, LB.shape[-1])).reshape(n, h, -1))}
    rng = np.random.default_rng(11); bi = rng.integers(n, size=(10000, n)); res = {"VARIANT": "post-hoc decode->re-encode readout; NOT the registered-style C4", "readout": sel, "n_episodes": n, "horizon": h}
    for hh in (8, 32, 64):
        r = {}
        for b in ("persistence", "shuffled"):
            num, den = err["model"][:, hh - 1], err[b][:, hh - 1]; ratios = num[bi].mean(1) / den[bi].mean(1)
            r[b] = {"ratio": float(num.mean() / den.mean()), "ci95": np.quantile(ratios, [0.025, 0.975]).tolist(), "PASS": bool(num.mean() / den.mean() <= 0.95 and np.quantile(ratios, 0.975) < 1)}
        res[f"h{hh}"] = r
    res["PASS_competent_h8_h32"] = all(res[f"h{hh}"][b]["PASS"] for hh in (8, 32) for b in ("persistence", "shuffled"))
    res["error_vs_horizon"] = {k: v.mean(0).tolist() for k, v in err.items()}
    json.dump(res, open(OUT / f"stepC6_competence_roundtrip{a.tag}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "error_vs_horizon"}, indent=1))

for s in ("c1", "data", "readout", "compete", "diag", "compete_rt"):
    if a.stage == s or (a.stage == "all" and s not in ("diag", "compete_rt")): {"c1": c1, "data": data, "readout": readout, "compete": compete, "diag": diag, "compete_rt": compete_rt}[s]()
