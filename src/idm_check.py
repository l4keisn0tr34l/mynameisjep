"""Brief 38 (docs/codex/BRIEF38.md): inverse-dynamics residual falsifier for candidate A, on frozen official LeWM PushT latents.
usage: venv_gpu/bin/python -I -B -u src/idm_check.py   -> results/idm_check.json
Index convention (codex_gate21.contexts): obs idx 0..17, a[:,k] = 10-d scaled action block from obs k to obs k+1; free-run latent h (1..15) is obs index 2+h and is produced with block a[:,1+h]."""
import importlib.util, json, sys
from math import pi
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
T = load("diag_lewm_tests"); HD = load("heads"); dev = torch.device("cuda")
OUT = ROOT / "results/idm_check.json"; H = 15; torch.manual_seed(0); np.random.seed(0)

def mlp(i, o): return torch.nn.Sequential(torch.nn.Linear(i, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, o)).to(dev)

def train_idm():
    tr, va = HD.Data("train"), HD.Data("val"); g = torch.Generator(device=dev).manual_seed(1)
    def pairs(d, B):
        z, a = d.batch(B, g); k = torch.randint(0, 3, (B,), device=dev, generator=g); ar = torch.arange(B, device=dev)
        return torch.cat([z[ar, k], z[ar, k + 1]], 1), a[ar, k]
    X0, _ = pairs(tr, 20000); mu, sd = X0.mean(0), X0.std(0) + 1e-6
    net = mlp(384, 10); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    gv = torch.Generator(device=dev).manual_seed(5); Xv, Yv = None, None
    zv, av = va.batch(8192, gv); kv = torch.randint(0, 3, (8192,), device=dev, generator=gv); arv = torch.arange(8192, device=dev)
    Xv = (torch.cat([zv[arv, kv], zv[arv, kv + 1]], 1) - mu) / sd; Yv = av[arv, kv]
    best, bs = 1e9, None
    for step in range(1, 12001):
        X, Y = pairs(tr, 512); loss = ((net((X - mu) / sd) - Y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            with torch.no_grad(): v = ((net(Xv) - Yv) ** 2).mean().item()
            if v < best: best, bs = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(bs); net.eval()
    return lambda z0, z1: net((torch.cat([z0, z1], -1) - mu) / sd), best, float(Yv.var(0).mean())

def probe():
    Xtr, Ytr, _ = T.pool_arrays("train"); Xv, Yv, _ = T.pool_arrays("val")
    targ = lambda s: np.concatenate([s[:, :4] / 100.0, np.sin(s[:, 4:5]), np.cos(s[:, 4:5])], 1).astype(np.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; f = lambda x: torch.as_tensor((x - mu) / sd, device=dev, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(192, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 6)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); X, Y = f(Xtr), torch.as_tensor(targ(Ytr), device=dev); XV, YV = f(Xv), torch.as_tensor(targ(Yv), device=dev)
    best, bs = 1e9, None
    for ep in range(60):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]; l = ((net(X[j]) - Y[j]) ** 2).mean(); opt.zero_grad(); loss = l; loss.backward(); opt.step()
        with torch.no_grad(): v = ((net(XV) - YV) ** 2).mean().item()
        if v < best: best, bs = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(bs)
    def decode(zz):
        with torch.no_grad(): o = net(f(zz)).cpu().numpy()
        return np.concatenate([o[:, :4] * 100.0, np.arctan2(o[:, 4:5], o[:, 5:6])], 1)
    return decode, torch.as_tensor(Xtr, device=dev)

def ranks(x): return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(np.float64)
def partial_spearman(x, y, cov):
    rx, ry = ranks(x), ranks(y); C = np.c_[np.ones(len(x)), *[ranks(c) for c in cov]]
    rx = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]; ry = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])
def auroc(score, label):
    label = label.astype(bool); r = ranks(score); n1 = int(label.sum()); n0 = len(label) - n1
    return float((r[label].sum() + n1 - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
def boot_ci(fn, epi_of_row, n=300, seed=0):
    rng = np.random.default_rng(seed); eps = np.unique(epi_of_row); idxs = {e: np.flatnonzero(epi_of_row == e) for e in eps}; vals = []
    for _ in range(n):
        pick = rng.choice(eps, len(eps)); rows = np.concatenate([idxs[e] for e in pick]); vals.append(fn(rows))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def main():
    res = {}; idm, best_mse, yvar = train_idm(); res["idm_val_mse"] = best_mse; res["action_var"] = yvar
    g21, entries, z, a, state, epi, test = T.setup(); model, _ = T.load("codex_gate20").load_model(); model.to(dev)
    z_t, a_t, s_t = z[test], a[test], state[test]; epi_t = epi[test]; N = len(z_t)
    zt = torch.as_tensor(z_t, device=dev, dtype=torch.float32); at = torch.as_tensor(a_t, device=dev, dtype=torch.float32)
    # G0: action recovery on REAL test pairs (all 17 transitions)
    with torch.no_grad(): pr = idm(zt[:, :-1], zt[:, 1:]).cpu().numpy()
    y = a_t[:, :17]; r2 = 1 - ((pr - y) ** 2).sum((0, 1)) / ((y - y.reshape(-1, 10).mean(0)) ** 2).sum((0, 1))
    bm = np.linalg.norm(s_t[:, 1:, 2:4] - s_t[:, :-1, 2:4], axis=-1) > 2.0     # block moved >2 px between obs k and k+1
    def r2_of(m): return float(1 - ((pr[m] - y[m]) ** 2).sum() / ((y[m] - y[m].mean(0)) ** 2).sum())
    res["G0"] = {"r2_per_dim": [float(v) for v in r2], "r2_all": r2_of(np.ones_like(bm)), "r2_block_moving": r2_of(bm), "r2_block_static": r2_of(~bm), "frac_block_moving": float(bm.mean())}
    res["G0"]["pass"] = res["G0"]["r2_all"] >= 0.5
    # free-running rollouts (official predictor), as in D7
    free = []
    with torch.inference_mode():
        for st in range(0, N, 64):
            cur = zt[st:st + 64, :3]; out = []
            for t in range(H):
                p = model.predict(cur, model.action_encoder(at[st:st + 64, t:t + 3]))[:, -1]; out.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            free.append(torch.stack(out, 1))
    free = torch.cat(free)                                                   # (N,15,192): h=1..15 <-> obs index 2+h
    prev = torch.cat([zt[:, 2:3], free[:, :-1]], 1)                           # latent before each step
    with torch.no_grad():
        blk = at[:, 2:2 + H]                                                  # block for step h: a[:,1+h] -> index 2..16 for h=1..15  (a index 1+h = 2..16)
        res_gen = (idm(prev, free) - blk).norm(dim=-1)                       # (N,15)
        res_true = (idm(zt[:, 1:2 + H], zt[:, 2:3 + H]) - at[:, 1:2 + H]).norm(dim=-1)[:, 1:]   # true pair for the same step (index 1+h -> 2+h)
        perm = torch.randperm(N, device=dev); res_shuf = (idm(prev, free) - blk[perm]).norm(dim=-1)
    res_gen, res_true, res_shuf = [x.cpu().numpy() for x in (res_gen, res_true, res_shuf)]
    res["residual_by_h"] = {"generated": res_gen.mean(0).tolist(), "true_pairs_floor": res_true.mean(0).tolist(), "shuffled_action": res_shuf.mean(0).tolist()}
    decode, bank = probe(); fr = free.cpu().numpy()
    def perr(zz, ss):
        d = decode(zz) - ss; d[:, 4] = (d[:, 4] + pi) % (2 * pi) - pi
        return np.linalg.norm(d[:, 0:2], axis=1), np.linalg.norm(d[:, 2:4], axis=1), np.abs(np.degrees(d[:, 4]))
    A_err, B_err, G_err = (np.zeros((N, H)) for _ in range(3)); nn = np.zeros((N, H)); nrm = np.zeros((N, H)); lat = np.zeros((N, H))
    for h in range(1, H + 1):
        a_, b_, g_ = perr(fr[:, h - 1], s_t[:, 2 + h, :5]); A_err[:, h - 1], B_err[:, h - 1], G_err[:, h - 1] = a_, b_, g_
        q = free[:, h - 1]; nn[:, h - 1] = torch.cat([torch.cdist(q[i:i + 256], bank).min(1).values for i in range(0, N, 256)]).cpu().numpy()
        nrm[:, h - 1] = q.norm(dim=-1).cpu().numpy(); lat[:, h - 1] = (free[:, h - 1] - zt[:, 2 + h]).norm(dim=-1).cpu().numpy()
    hh = np.tile(np.arange(1, H + 1), (N, 1)); ep_rows = np.repeat(epi_t, H)
    flat = lambda x: x.reshape(-1)
    cov = [flat(hh), flat(nrm), flat(nn)]
    res["probe_error_mean_by_h"] = {"agent": A_err.mean(0).tolist(), "block": B_err.mean(0).tolist(), "angle": G_err.mean(0).tolist()}
    res["tests"] = {}
    for tag, rr in (("generated", res_gen), ("shuffled", res_shuf)):
        for tgt, E in (("block_xy", B_err), ("agent_xy", A_err), ("angle", G_err), ("latent", lat)):
            x, yv = flat(rr), flat(E); ps = partial_spearman(x, yv, cov); rho = float(np.corrcoef(ranks(x), ranks(yv))[0, 1])
            top = (yv >= np.quantile(yv, 0.75)).astype(int)
            ci = boot_ci(lambda rows: partial_spearman(x[rows], yv[rows], [c[rows] for c in cov]), ep_rows)
            res["tests"][f"{tag}/{tgt}"] = {"spearman": rho, "partial_spearman": ps, "partial_ci95": ci, "auroc_top_quartile": auroc(x, top)}
    # contact concentration: residual (generated) in steps where the TRUE block moved vs not
    moved = np.zeros((N, H), bool)
    for h in range(1, H + 1): moved[:, h - 1] = np.linalg.norm(s_t[:, 2 + h, 2:4] - s_t[:, 1 + h, 2:4], axis=-1) > 2.0
    res["contact_split"] = {"resid_gen_block_moving": float(res_gen[moved].mean()), "resid_gen_block_static": float(res_gen[~moved].mean()), "resid_true_block_moving": float(res_true[moved].mean()), "resid_true_block_static": float(res_true[~moved].mean()), "frac_moving": float(moved.mean())}
    pb = res["tests"]["generated/block_xy"]; ps_ = res["tests"]["shuffled/block_xy"]; pa = res["tests"]["generated/agent_xy"]
    alive = res["G0"]["pass"] and pb["partial_spearman"] >= 0.20 and pb["partial_ci95"][0] > 0 and ps_["partial_spearman"] <= 0.5 * pb["partial_spearman"]
    agent_only = res["G0"]["pass"] and not alive and pa["partial_spearman"] >= 0.20 and pa["partial_ci95"][0] > 0
    res["verdict"] = "ALIVE" if alive else ("AGENT-ONLY (weak)" if agent_only else "DEAD")
    OUT.write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("G0", "verdict", "contact_split")}, indent=1)); print(json.dumps(res["tests"], indent=1))
if __name__ == "__main__": main()
