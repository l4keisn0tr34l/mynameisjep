"""D3: perturbation-ensemble spread-skill on frozen LeWM (docs/11_prereg_lewm_jacobian.md)."""
import importlib.util, json
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; CACHE = Path.home() / "ext_repos/lewm_cache/gate21"; H = 15; M = 16
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def spear(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
def main():
    g21 = load("codex_gate21"); man = json.loads((CACHE / "manifest.json").read_text()); entries = []
    for ep in man["episodes"]:
        with np.load(CACHE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as d: entries.append((ep, dict(d.items())))
    z, a, state, epi, _ = g21.contexts(entries); N = len(z); dev = torch.device("cuda")
    model, _ = load("codex_gate20").load_model(); model.to(dev); torch.set_float32_matmul_precision("highest")
    zt = torch.as_tensor(z, device=dev); at = torch.as_tensor(a, device=dev)
    def roll(cur, idx):
        out = []
        for t in range(H):
            cond = model.action_encoder(at[idx][:, t:t + 3]); p = model.predict(cur, cond)[:, -1]; out.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
        return torch.stack(out, 1)
    sd0 = 0.186 / np.sqrt(192); res = {}
    g = torch.Generator(device=dev).manual_seed(3001)
    det, S, EM = [], {}, {}
    with torch.inference_mode():
        for scale in (1.0, 4.0, 0.25):
            spread, emean = [], []
            for st in range(0, N, 32):
                idx = torch.arange(st, min(N, st + 32), device=dev); seed = zt[idx][:, :3]
                if scale == 1.0: det.append((roll(seed, idx) - zt[idx][:, 3:3 + H]).cpu())
                noise = torch.randn(len(idx), M, 3, 192, device=dev, generator=g) * sd0 * scale
                members = roll((seed[:, None] + noise).reshape(-1, 3, 192), idx.repeat_interleave(M)).reshape(len(idx), M, H, 192)
                mu = members.mean(1); spread.append(((members - mu[:, None]) ** 2).sum(-1).mean(1).sqrt().cpu())
                emean.append((mu - zt[idx][:, 3:3 + H]).norm(dim=-1).cpu())
            S[scale] = torch.cat(spread).numpy(); EM[scale] = torch.cat(emean).numpy()
    E = torch.cat(det).norm(dim=-1).numpy()      # (N,H)
    rng = np.random.default_rng(0); eps = np.unique(epi)
    for scale in S:
        rows = {}
        for h in (1, 2, 5, 8, 10, 15):
            k = h - 1; rho = spear(S[scale][:, k], E[:, k])
            bs = []
            for _ in range(300):
                pick = rng.choice(eps, len(eps)); idx = np.concatenate([np.flatnonzero(epi == e) for e in pick]); bs.append(spear(S[scale][idx, k], E[idx, k]))
            rows[h] = {"spearman": rho, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "amplification": float(np.sqrt((S[scale][:, k] ** 2).mean()) / (0.186 * scale)),
                       "det_err_rms": float(np.sqrt((E[:, k] ** 2).mean())), "ens_mean_err_rms": float(np.sqrt((EM[scale][:, k] ** 2).mean())), "ratio_mean_over_det": float(np.sqrt((EM[scale][:, k] ** 2).mean() / (E[:, k] ** 2).mean()))}
        res[str(scale)] = rows
        print("scale", scale)
        for h, r in rows.items(): print(" ", h, {k: (round(v, 3) if not isinstance(v, list) else [round(x, 3) for x in v]) for k, v in r.items()})
    (ROOT / "results/diag_lewm_ens.json").write_text(json.dumps(res, indent=1))
if __name__ == "__main__": main()
