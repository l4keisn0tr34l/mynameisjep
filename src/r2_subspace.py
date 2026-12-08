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
decode, _ = I.probe(); cv = inspect.getclosurevars(decode).nonlocals; net, f = cv["net"], cv["f"]; cf = inspect.getclosurevars(f).nonlocals; cv["mu"], cv["sd"] = cf["mu"], cf["sd"]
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
res = {}; per = {}
for name, fn in fns.items():
    fr = []
    with torch.inference_mode():
        for st in range(0, N, 64):
            cur = zt[st:st + 64, :3]; o = []
            for t in range(H):
                p = fn(cur, at[st:st + 64, t:t + 3]); o.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            fr.append(torch.stack(o, 1))
    fr = torch.cat(fr); res[name] = {}; per[name] = {}
    for h in (5, 10, 15):
        e = fr[:, h - 1] - zt[:, 2 + h]; je = torch.einsum("bkd,bd->bk", J[h], e)
        ex = err_block(fr[:, h - 1].cpu().numpy(), s_t[:, 2 + h, :5]) - floor[h]
        tot = (e ** 2).sum(1).sqrt().cpu().numpy(); proj = je.norm(dim=1).cpu().numpy()
        res[name][f"h{h}"] = {"decoded_block_excess": float(ex.mean()), "latent_err_norm": float(tot.mean()), "jac_proj_err": float(proj.mean()), "linearised_ratio": float(proj.mean() / tot.mean())}
        per[name][h] = (ex, tot, proj)
# anchor-level: partial Spearman of excess with proj err controlling total err, and vice versa (pooled over heads/arms per horizon)
for h in (5, 10, 15):
    ex = np.concatenate([per[n][h][0] for n in per]); tot = np.concatenate([per[n][h][1] for n in per]); pr = np.concatenate([per[n][h][2] for n in per])
    res[f"anchor_h{h}"] = {"spearman_excess_proj": I.partial_spearman(pr, ex, []), "spearman_excess_total": I.partial_spearman(tot, ex, []),
                          "partial_excess_proj_given_total": I.partial_spearman(pr, ex, [tot]), "partial_excess_total_given_proj": I.partial_spearman(tot, ex, [pr])}
(ROOT / "results/r2_subspace.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
