"""Hypothesis check (post-R2): does rollout error projected onto the probe's block-xy Jacobian track decoded block excess better than total latent MSE?
Inference only. -> results/r2_subspace.json"""
import json, sys, inspect, importlib.util
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
I = load("idm_check"); HD = I.HD; T = I.T; dev = torch.device("cuda"); H = 15
g21, entries, z, a, state, epi, test = T.setup(); zt = torch.as_tensor(z[test], device=dev, dtype=torch.float32); at = torch.as_tensor(a[test], device=dev, dtype=torch.float32); N = len(zt); s_t = state[test]; epi_t = epi[test]
torch.manual_seed(0); decode, _ = I.probe(); cv = inspect.getclosurevars(decode).nonlocals; net, f = cv["net"], cv["f"]; cf = inspect.getclosurevars(f).nonlocals; cv["mu"], cv["sd"] = cf["mu"], cf["sd"]
def blockxy(zz):   # raw latent -> block xy (state units); f's normalisation re-implemented differentiably
    mu, sd = cv["mu"], cv["sd"]; x = (zz - torch.as_tensor(mu, device=dev, dtype=torch.float32)) / torch.as_tensor(sd, device=dev, dtype=torch.float32); return net(x)[:, 2:4] * 100.0
def jac(zz):  # (B,2,192)
    return torch.stack([torch.autograd.grad(blockxy(zz)[:, k].sum(), zz, retain_graph=True)[0] for k in range(2)], 1)
model_off, _ = T.load("codex_gate20").load_model(); model_off.to(dev)
fns = {"official": lambda c, a_: model_off.predict(c, model_off.action_encoder(a_))[:, -1]}
for n in ["det_last", "detc_last", "detr_last", "detr15_last"]:
    m, _ = HD.load_model(n); fns[n] = (lambda c, a_, m=m: m(c, a_)[:, -1])
def err_block(zz, s): d = decode(zz) - s; return np.linalg.norm(d[:, 2:4], axis=1)
floor = {h: err_block(z[test][:, 2 + h], s_t[:, 2 + h, :5]) for h in (5, 10, 15)}
# Jacobian at true latents (detached copies requiring grad)
J = {}
for h in (5, 10, 15):
    out = []
    for st in range(0, N, 256):
        zz = zt[st:st + 256, 2 + h].clone().requires_grad_(True); out.append(jac(zz).detach())
    J[h] = torch.cat(out)

torch.manual_seed(123); decodeB, Xtr_t = I.probe()
Xtr, Ytr, _ = T.pool_arrays("train"); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
tg = np.concatenate([Ytr[:, :4] / 100.0, np.sin(Ytr[:, 4:5]), np.cos(Ytr[:, 4:5])], 1); Xn = (Xtr - mu) / sd
W = np.linalg.solve(Xn.T @ Xn + 100.0 * np.eye(192), Xn.T @ (tg - tg.mean(0))); b0 = tg.mean(0)
def decodeR(zz):
    o = ((zz - mu) / sd) @ W + b0; return np.concatenate([o[:, :4] * 100.0, np.arctan2(o[:, 4:5], o[:, 5:6])], 1)
def eb(dec, zz, s): d = dec(zz) - s; return np.linalg.norm(d[:, 2:4], axis=1)
res = {}; per = {}
for name, fn in fns.items():
    fr = []
    with torch.inference_mode():
        for st in range(0, N, 64):
            cur = zt[st:st + 64, :3]; o = []
            for t in range(H):
                p = fn(cur, at[st:st + 64, t:t + 3]); o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            fr.append(torch.stack(o, 1))
    fr = torch.cat(fr); per[name] = {}
    for h in (5, 10, 15):
        e = fr[:, h - 1] - zt[:, 2 + h]; je = torch.einsum("bkd,bd->bk", J[h], e); fz = fr[:, h - 1].cpu().numpy(); s_ = s_t[:, 2 + h, :5]; tz = z[test][:, 2 + h]
        exB = eb(decodeB, fz, s_) - eb(decodeB, tz, s_); exR = eb(decodeR, fz, s_) - eb(decodeR, tz, s_)
        per[name][h] = dict(exB=exB, exR=exR, tot=e.norm(dim=1).cpu().numpy(), proj=je.norm(dim=1).cpu().numpy())
        res.setdefault(name, {})[f"h{h}"] = {"excessA_mean": float(eb(decode, fz, s_).mean() - eb(decode, tz, s_).mean()), "excessB_mean": float(exB.mean()), "excessRidge_mean": float(exR.mean())}
early = np.linalg.norm(s_t[:, 4, 2:4] - s_t[:, 2, 2:4], axis=1) > 5.0
bsp = np.linalg.norm(s_t[:, 3, 2:4] - s_t[:, 2, 2:4], axis=1)
strat = {}
for h in (5, 10, 15):
    for lab, msk in (("early", early), ("static", ~early)):
        for key in ("exB",):
            ex = np.concatenate([per[n][h][key][msk] for n in per]); tot = np.concatenate([per[n][h]["tot"][msk] for n in per]); pr = np.concatenate([per[n][h]["proj"][msk] for n in per]); ep = np.tile(epi_t[msk], len(per)); bs = np.tile(bsp[msk], len(per))
            f1 = lambda r: I.partial_spearman(pr[r], ex[r], [tot[r], bs[r]])
            strat[f"{lab}_h{h}"] = {"n_anchors": int(msk.sum()), "partial_proj_given_tot_speed": f1(np.arange(len(ex))), "ci": I.boot_ci(f1, ep), "perhead": {n: I.partial_spearman(per[n][h]["proj"][msk], per[n][h][key][msk], [per[n][h]["tot"][msk], bsp[msk]]) for n in per}}
json.dump(strat, open(ROOT / "results/r2_subspace_strat.json", "w"), indent=1); print(json.dumps(strat, indent=1)); sys.exit()
for key in ("exB", "exR"):
    for h in (5, 10, 15):
        ex = np.concatenate([per[n][h][key] for n in per]); tot = np.concatenate([per[n][h]["tot"] for n in per]); pr = np.concatenate([per[n][h]["proj"] for n in per]); ep = np.tile(epi_t, len(per))
        f1 = lambda r: I.partial_spearman(pr[r], ex[r], [tot[r]]); f2 = lambda r: I.partial_spearman(tot[r], ex[r], [pr[r]])
        res[f"pooled_{key}_h{h}"] = {"partial_proj_given_tot": f1(np.arange(len(ex))), "ci": I.boot_ci(f1, ep), "partial_tot_given_proj": f2(np.arange(len(ex))), "ci2": I.boot_ci(f2, ep)}
        for n in per:
            x = per[n][h]; res[f"{n}_{key}_h{h}"] = I.partial_spearman(x["proj"], x[key], [x["tot"]])
(ROOT / "results/r2_subspace2.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k.startswith("pooled") or k.startswith("official") or k.startswith("detc")}, indent=1))
