"""D9: additivity of singleton defect responses (docs/11_prereg_lewm_jacobian.md). Inference only."""
import importlib.util, json
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; CACHE = Path.home() / "ext_repos/lewm_cache/gate21"; H = 15
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
@torch.no_grad()
def main():
    g21 = load("codex_gate21"); man = json.loads((CACHE / "manifest.json").read_text()); ent = []
    for ep in man["episodes"]:
        with np.load(CACHE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as d: ent.append((ep, dict(d.items())))
    z, a, st, epi, _ = g21.contexts(ent); N = len(z); dev = torch.device("cuda")
    model, _ = load("codex_gate20").load_model(); model.to(dev); torch.set_float32_matmul_precision("highest")
    zt = torch.as_tensor(z, device=dev); at = torch.as_tensor(a, device=dev)
    def F(cur, t, idx): return model.predict(cur, model.action_encoder(at[idx][:, t:t + 3]))[:, -1]
    res = {}; S = np.zeros((N, H, H, 192), np.float32); D = np.zeros((N, H, 192), np.float32); chk = 0.0
    for st0 in range(0, N, 64):
        idx = torch.arange(st0, min(N, st0 + 64), device=dev); truth = zt[idx][:, 3:3 + H]
        e = torch.stack([F(zt[idx][:, t:t + 3], t, idx) - truth[:, t] for t in range(H)], 1)           # (B,H,192) defects at true histories
        def roll(m):
            cur = zt[idx][:, :3].clone(); out = []
            for t in range(H):
                p = F(cur, t, idx) - e[:, t] + m[t] * e[:, t]; out.append(p); cur = torch.cat((cur[:, 1:], p[:, None]), 1)
            return torch.stack(out, 1) - truth
        d0 = roll([0] * H); chk = max(chk, float(d0.abs().max()))
        D[st0:st0 + len(idx)] = roll([1] * H).cpu().numpy()
        for t in range(H): S[st0:st0 + len(idx), t] = roll([1 if k == t else 0 for k in range(H)]).cpu().numpy()
    print("zero-toggle max abs diff (should be ~0):", chk)
    ids = np.unique(epi); members = [np.flatnonzero(epi == i) for i in ids]; rng = np.random.default_rng(0)
    e10 = (D[:, 9] ** 2).sum(-1); tail = np.zeros(N, bool); tail[np.argsort(-e10)[: N // 10]] = True
    out = {"zero_toggle_max_abs": chk}
    for h in (5, 10, 15):
        k = h - 1; add = S[:, :h, k].sum(1); d = D[:, k]
        def rec(mask):
            num = ((d - add) ** 2).sum(-1); den = (d ** 2).sum(-1)
            per = [(num[m[mask[m]]].sum(), den[m[mask[m]]].sum()) for m in members]; per = np.array([p for p in per if p[1] > 0])
            point = 1 - per[:, 0].sum() / per[:, 1].sum()
            bs = [1 - per[ix, 0].sum() / per[ix, 1].sum() for ix in rng.integers(0, len(per), (1000, len(per)))]
            return {"R": float(point), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        sumsq = (S[:, :h, k] ** 2).sum((1, 2)); tot = (d ** 2).sum(-1); addn = (add ** 2).sum(-1)
        out[h] = {"recovery_all": rec(np.ones(N, bool)), "recovery_tail": rec(tail), "singleton_energy_over_free_energy": float(sumsq.sum() / tot.sum()), "additive_sum_energy_over_free_energy": float(addn.sum() / tot.sum())}
        print(h, out[h], flush=True)
    (ROOT / "results/diag_c1.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__": main()
