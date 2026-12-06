"""SCORE: fine-tune the saved flow x-pred baseline with (1) its original flow loss, (2) an end-to-end ENERGY SCORE on the differentiable
K-step sampler output (K random in {2,3,4,8}, 2 samples), (3) a lower-tail penalty on interior contexts (displacement norm < CUTOFF).
One checkpoint evaluated at K=3 and K=64 with codex_gate8.evaluate (arm name 'SC' -> ckpt/gate8-sc-seed*.pt)."""
import argparse, sys
from time import monotonic
import numpy as np, torch
sys.path.insert(0, 'src')
from codex_gate5 import clearance, load_checkpoint, save_checkpoint, WALL_EPS
from codex_gate6 import CUTOFF
from codex_gate7 import MAX_SPEED
from codex_stoch import Flow, TRAIN_FRAMES, sample, sim, windows
import codex_gate8 as g8

def finetune(seed, updates, lam_es, lam_tail, name):
    out = g8.comparator_path(name, seed)
    if out.exists(): raise SystemExit(f"exists {out}")
    base = g8.saved_model("flow", seed); torch.manual_seed(seed)
    data_rng = np.random.default_rng(seed + 123); k_rng = np.random.default_rng(seed + 456)
    paths = sim(16000, TRAIN_FRAMES, np.random.default_rng(seed))
    pairs = torch.from_numpy(np.diff(paths, axis=1)); scale = pairs[:, 1:].std(dim=(0, 1), correction=0)
    torch.testing.assert_close(scale, base["model"]["scale"], rtol=0, atol=0)
    model = Flow(scale); model.load_state_dict(base["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4); t0 = monotonic()
    for i in range(updates):
        opt.param_groups[0]["lr"] = 3e-4 * (1 - i / updates) + 1e-5
        rows = data_rng.integers(0, len(paths), g8.BATCH); offs = data_rng.integers(0, TRAIN_FRAMES - 2, g8.BATCH)
        w = torch.from_numpy(windows(paths[rows], offs, 3)); ctx = w[:, :2]; y = w[:, -1] - ctx[:, 1]  # true displacement
        target = y / scale
        # (1) original flow loss
        tau = torch.rand(g8.BATCH); tau[:g8.BATCH // 2] = tau[:g8.BATCH // 2].square(); t = tau[:, None, None]
        z = (1 - t) * torch.randn_like(target) + t * target
        l_flow = (model(z, tau, model.condition(ctx)) - target).square().mean()
        # (2) energy score through K-step sampler (K random)
        K = int(k_rng.choice([2, 3, 4, 8]))
        x1 = sample(model, ctx, torch.randn_like(target), K); x2 = sample(model, ctx, torch.randn_like(target), K)
        d1 = ((x1 - y) / scale).norm(dim=-1); d12 = ((x1 - x2) / scale).norm(dim=-1)
        es = (d1 - 0.5 * d12).mean()
        # (3) lower-tail penalty on interior contexts
        inc = (ctx[:, 1] - ctx[:, 0]).norm(dim=-1)
        interior = (inc >= CUTOFF) & (inc <= MAX_SPEED) & (clearance(ctx[:, 1]) > MAX_SPEED + WALL_EPS)
        tail = (torch.relu(CUTOFF - x1.norm(dim=-1)) / CUTOFF).square()[interior].mean() if interior.any() else x1.sum() * 0
        loss = l_flow + lam_es * es + lam_tail * tail
        opt.zero_grad(); loss.backward(); opt.step()
        if (i + 1) % 500 == 0:
            print(f"seed {seed} upd {i+1} flow {l_flow.item():.4f} es {es.item():.4f} tail {tail.item():.5f} K {K} t {monotonic()-t0:.0f}s", flush=True)
    saved = dict(model=model.state_dict(), arm=name, seed=seed, steps=updates, train_k="2-8", lam_es=lam_es, lam_tail=lam_tail)
    save_checkpoint(out, lambda f: torch.save(saved, f))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--lam_es", type=float, default=1.0); ap.add_argument("--lam_tail", type=float, default=5.0)
    ap.add_argument("--name", default="SC"); ap.add_argument("--eval_only", action="store_true"); a = ap.parse_args(); torch.set_num_threads(2)
    if not a.eval_only: finetune(a.seed, a.updates, a.lam_es, a.lam_tail, a.name)
    for k in (3, 64): g8.evaluate(a.name, a.seed, k)
