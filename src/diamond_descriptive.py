"""DESCRIPTIVE (non-decision-bearing) secondary analysis for JOB_4b (AMENDMENT 1, item 5).

Section D of docs/pc_jobs/JOB_4b_prereg.md (paired attribution arms + accumulation null) with PIXEL MSE and the
DIAMOND actor-critic-ENCODER feature distance in place of the physical (object) loss. It does not use any tracker.
It re-uses src/diamond_probe.py (model wrapper, RNG keys, anchor definitions, bootstrap helpers) unchanged and does
not apply the 'fixable defect exists' rule: it reports recoveries, nulls, excesses and intervals only.

Differences from the registered physical analysis (all logged in results/pc/job4b/CHANGES.md):
  * the accumulation null is computed from per-lead Gram matrices of the calibration teacher-forced residual bank
    (exactly equal to probe.accumulation, but without materialising bootstrap x lead x dimension arrays);
  * the reference-stability check uses only the registered ratio (each of K=3/Euler40/Heun20 distance to Euler20 must be
    <= 25% of the K=3-to-Euler20 distance); the absolute 0.1 floor is in physical units and is not applied;
  * the 'competence' flag is the pixel-only skill check of probe.skill_check (free K=3 vs persistence and shuffled actions
    at h=8 and 16), plus the same check on the feature metric reported separately.
Run with the DIAMOND venv python.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def load_probe(path):
    spec = importlib.util.spec_from_file_location("dp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gram_accumulation(dp, bank, sq, choices):
    """bank: (n, L, D) mean-over-members residual per cal anchor and lead; sq: (n, L) member-mean squared norm.
    Returns (single, full) like probe.accumulation, but from Gram matrices."""
    n, L, _ = bank.shape
    weights = np.stack([np.bincount(v, minlength=n) for v in choices]) / n            # (B, n)
    flat = bank.reshape(n * L, -1).astype(np.float64)
    gram = (flat @ flat.T).reshape(n, L, n, L).transpose(1, 3, 0, 2)                  # (L, L, n, n)
    squares = weights @ sq                                                           # (B, L)
    diag = np.einsum("bn,lnm,bm->bl", weights, np.stack([gram[l, l] for l in range(L)]), weights)
    variance = np.maximum(squares - diag, 0)

    def expected(keep):
        idx = np.flatnonzero(keep)
        pair = gram[np.ix_(idx, idx)].sum(axis=(0, 1))                                # (n, n)
        return np.einsum("bn,nm,bm->b", weights, pair, weights) + variance[:, idx].sum(1)

    keep = np.ones(L, dtype=bool)
    total = expected(keep)
    keep[dp.RESET_LEAD - 1] = False
    single = 1 - dp.divide(expected(keep), total)
    keep[:dp.RESET_LEAD] = False
    full = 1 - dp.divide(expected(keep), total)
    return single, full


def attribution(dp, cal, rows, samples, key, competent):
    n_cal = len(cal)
    bank = np.stack([c["tf_mean_residual"] for c in cal])                              # (n, L, D)
    sq = np.stack([c["tf_sq"] for c in cal])                                           # (n, L)
    choices = dp.rng(*key, "null-bootstrap").integers(n_cal, size=(len(samples), n_cal))
    one_null, full_null = gram_accumulation(dp, bank, sq, np.vstack([np.arange(n_cal), choices]))
    nulls = (np.maximum(one_null, full_null), full_null, one_null)
    base = np.array([r["free"][:, dp.ATTR_LEAD - 1].mean() for r in rows])
    losses = {arm: np.array([r[arm][:, -1].mean() for r in rows]) for arm in dp.ARMS}
    refs = {c: np.sqrt(np.mean([row[f"ref_{c}"] for row in cal], axis=(0, 1))) for c in ("truth", "generated")}
    stable = all(d[0] > 0 and np.all(d[1:] <= 0.25 * d[0]) for d in refs.values())
    alpha = 0.05 / (len(dp.ARMS) * len(dp.GAMES))
    out = {}
    for arm, null in zip(dp.ARMS, nulls):
        loss = losses[arm]
        observed = 1 - dp.divide(loss.mean(), base.mean())
        observed_samples = 1 - dp.divide(loss[samples].mean(1), base[samples].mean(1))
        ci = dp.interval(observed_samples - null[1:], alpha)
        out[arm] = {"recovery": dp.finite(observed), "recovery_ci95": dp.interval(observed_samples),
                    "null": dp.finite(null[0]), "null_ci95": dp.interval(null[1:]),
                    "excess": dp.finite(observed - null[0]), "excess_simultaneous_ci": ci,
                    "interval_alpha": alpha}
    return {"arms": out, "ref_pass_ratio_only": bool(stable),
            "ref_rms_3_40_heun20_vs_20": {k: v.tolist() for k, v in refs.items()},
            "single_step_null": dp.finite(one_null[0]), "first_eight_null": dp.finite(full_null[0]),
            "full_minus_newest_recovery": dp.ratio_ci(losses["newest"] - losses["full"], base, samples),
            "competent_pixel_skill": bool(competent)}


def skill(dp, rows, samples, metric):
    scores = {}
    for h in (8, 16):
        loss = np.array([r["free"][:, h - 1].mean() for r in rows])
        for baseline in ("persist", "shuffle"):
            control = np.array([r[baseline][:, h - 1].mean() for r in rows])
            scores[f"{metric}/{h}/{baseline}"] = dp.ratio_ci(loss, control, samples)
    passed = all(s["estimate"] is not None and s["estimate"] <= 0.95 and s["ci95"] is not None and s["ci95"][1] < 1
                 for s in scores.values())
    return passed, scores


class Metrics:
    """pixel MSE on [0,1] scale and actor-critic-encoder feature MSE; all per (member, lead)."""

    def __init__(self, dp, agent):
        self.dp, self.encoder, self.device = dp, agent.actor_critic.encoder.eval(), agent.device

    def feat(self, frames):                         # (..., 3, 64, 64) in [-1,1] numpy -> (..., F)
        shape = frames.shape[:-3]
        x = torch.as_tensor(frames.reshape(-1, *frames.shape[-3:]), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            f = self.encoder(x).flatten(1).cpu().numpy()
        return f.reshape(*shape, -1)

    def both(self, pred, truth):
        """pred (M, T, 3,64,64), truth (T,3,64,64) -> dict(pixel=(M,T), feature=(M,T))"""
        pix = np.square((pred - truth) * 0.5).mean(axis=(-3, -2, -1))
        fp, ft = self.feat(pred), self.feat(truth)
        return {"pixel": pix, "feature": np.square(fp - ft).mean(-1)}

    def residual(self, pred, truth):
        """member-mean residual vectors scaled so that |r|^2 == mean-squared error, per lead: (T, D) and sq (T,)"""
        out = {}
        e = (pred - truth) * 0.5
        d = int(np.prod(e.shape[-3:]))
        r = e.reshape(*e.shape[:2], -1) / math.sqrt(d)
        out["pixel"] = (r.mean(0), np.square(r).sum(-1).mean(0))
        fe = (self.feat(pred) - self.feat(truth))
        fe = fe / math.sqrt(fe.shape[-1])
        out["feature"] = (fe.mean(0), np.square(fe).sum(-1).mean(0))
        return out

    def dist(self, a, b):
        """per-member squared distance between two (M,3,64,64) batches for both metrics"""
        pix = np.square((a - b) * 0.5).mean(axis=(-3, -2, -1))
        fa, fb = self.feat(a), self.feat(b)
        return {"pixel": pix, "feature": np.square(fa - fb).mean(-1)}


def cal_anchor(dp, row, model, metrics, key):
    obs, actions = dp.tensors(row, model.device)
    truth = obs[dp.CONTEXT:].cpu().numpy()
    members = 4
    tf = model.roll(obs, actions, key, dp.ATTR_LEAD, members, teacher=True)
    free = model.roll(obs, actions, key, dp.ATTR_LEAD, members)
    if not np.allclose(tf[:, 0], free[:, 0], rtol=0, atol=1e-6):
        raise RuntimeError(f"{key}: teacher-forced/free lead-one mismatch")
    res = metrics.residual(tf, truth[:dp.ATTR_LEAD])
    j = dp.RESET_LEAD - 1
    command = actions[j:j + dp.CONTEXT]
    histories = (obs[j:j + dp.CONTEXT].unsqueeze(0).expand(members, -1, -1, -1, -1),
                 torch.as_tensor(free[:, j - dp.CONTEXT:j], device=model.device))
    out = {m: {"tf_mean_residual": res[m][0], "tf_sq": res[m][1]} for m in ("pixel", "feature")}
    for name, history in zip(("truth", "generated"), histories):
        preds = {}
        for k, order in ((3, 1), (20, 1), (40, 1), (20, 2)):
            preds[k, order] = model.step(history, command, key, dp.RESET_LEAD, k, order).cpu().numpy()
        pivot = preds[20, 1]
        d = [metrics.dist(preds[pair], pivot) for pair in ((3, 1), (40, 1), (20, 2))]
        for m in ("pixel", "feature"):
            out[m][f"ref_{name}"] = np.stack([x[m] for x in d], axis=-1)
    return out


def test_anchor(dp, row, model, metrics, key):
    obs, actions = dp.tensors(row, model.device)
    truth = obs[dp.CONTEXT:].cpu().numpy()
    members, L, r = dp.MEMBERS, dp.ATTR_LEAD, dp.RESET_LEAD
    free = model.roll(obs, actions, key, L, members)
    out = {m: {} for m in ("pixel", "feature")}
    for m, v in metrics.both(free, truth[:L]).items():
        out[m]["free"] = v
    persist = np.broadcast_to(obs[dp.CONTEXT - 1].cpu().numpy(), (1, L, *truth.shape[1:]))
    for m, v in metrics.both(persist, truth[:L]).items():
        out[m]["persist"] = v
    shuffled = row["actions"].copy()
    future = shuffled[dp.CONTEXT - 1:]
    permuted = dp.rng(*key, "shuffle").permutation(future)
    if np.array_equal(permuted, future) and len(np.unique(future)) > 1:
        permuted = np.roll(future, 1)
    future[:] = permuted
    sh = model.roll(obs, torch.as_tensor(shuffled, device=model.device), key, L, members)
    for m, v in metrics.both(sh, truth[:L]).items():
        out[m]["shuffle"] = v
    post = torch.as_tensor(free[:, r - dp.CONTEXT:r], device=model.device)
    real = obs[r:r + dp.CONTEXT].unsqueeze(0).expand_as(post)
    prior = torch.as_tensor(free[:, r - dp.CONTEXT - 1:r - 1], device=model.device)
    same = model.step(prior, actions[r - 1:r - 1 + dp.CONTEXT], key, r, 3)
    if not np.allclose(same.cpu().numpy(), free[:, r - 1], rtol=0, atol=1e-6):
        raise RuntimeError(f"{key}: pre-intervention transition differs")
    refined = model.step(prior, actions[r - 1:r - 1 + dp.CONTEXT], key, r, 20)
    histories = (torch.cat((post[:, :-1], real[:, -1:]), dim=1), real,
                 torch.cat((post[:, :-1], refined[:, None]), dim=1))
    for arm, history in zip(dp.ARMS, histories):
        forecast = model.roll(obs, actions, key, L - r, members, lead_start=r + 1, history=history)
        for m, v in metrics.both(forecast, truth[r:L]).items():
            out[m][arm] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True)
    p.add_argument("--diamond", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True, help="probe output root holding <game>/cal and <game>/test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--probe", type=Path, default=HERE / "diamond_probe.py")
    p.add_argument("--root-seed", type=int, default=32004, help="must equal the seed used at collection")
    p.add_argument("--member-chunk", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="smoke: number of cal and test anchors")
    args = p.parse_args()
    dp = load_probe(args.probe)
    dp.ROOT_SEED = args.root_seed
    sys.path.insert(0, str((args.diamond / "src").resolve()))
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)
    from agent import Agent
    from hydra.utils import instantiate
    from models.diffusion import DiffusionSamplerConfig
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({part: OmegaConf.load(args.assets / f"config/{part}/{'default' if part == 'agent' else 'atari'}.yaml")
                            for part in ("agent", "env")})
    cfg.env.train.id = f"{args.game}NoFrameskip-v4"
    sd = OmegaConf.to_container(OmegaConf.load(args.diamond / "config/trainer.yaml").world_model_env.diffusion_sampler,
                                resolve=False)
    sd.pop("_target_")
    if sd["s_tmax"] == '${eval:\'float("inf")\'}':
        sd["s_tmax"] = math.inf
    sampler_config = DiffusionSamplerConfig(**sd)
    env = dp.create_env(args.game, cfg.env.train)
    n_actions = env.action_space.n
    env.close()
    with torch.inference_mode():
        agent = Agent(instantiate(cfg.agent, num_actions=n_actions)).to(device).eval()
        agent.load(args.assets / "models" / f"{args.game}.pt")
        model = dp.Forecast(agent, sampler_config, args.member_chunk)
        metrics = Metrics(dp, agent)
        game_root = args.root / args.game
        cal_paths, test_paths = (dp.accepted_paths(game_root / s) for s in ("cal", "test"))
        if args.limit:
            cal_paths, test_paths = cal_paths[:args.limit], test_paths[:args.limit]
        args.out.mkdir(parents=True, exist_ok=True)
        cache = args.out / f"{args.game}_descriptive_shards"
        cache.mkdir(exist_ok=True)
        cal, rows = [], []
        for split, paths, sink in (("cal", cal_paths, cal), ("test", test_paths, rows)):
            for path in paths:
                dst = cache / f"{split}_{path.stem}.npz"
                if not dst.exists():
                    key = (args.game, split, int(path.stem))
                    out = (cal_anchor if split == "cal" else test_anchor)(dp, dp.read_shard(path), model, metrics, key)
                    flat = {f"{m}__{k}": v for m, d in out.items() for k, v in d.items()}
                    np.savez(dst, **flat)
                    print(f"{split} {path.stem} done", flush=True)
                z = np.load(dst)
                sink.append({m: {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(m + "__")}
                             for m in ("pixel", "feature")})
        key = (args.game, "descriptive-summary")
        samples = dp.rng(*key, "test-bootstrap").integers(len(rows), size=(dp.BOOTSTRAPS, len(rows)))
        result = {"LABEL": "DESCRIPTIVE secondary analysis (AMENDMENT 1 item 5); not decision-bearing; the 'fixable defect' rule is NOT applied",
                  "game": args.game, "root": str(args.root), "root_seed": args.root_seed, "cal_count": len(cal),
                  "test_count": len(rows), "smoke_limit": args.limit}
        for m in ("pixel", "feature"):
            passed, sk = skill(dp, [r[m] for r in rows], samples, m)
            pixel_ok = passed if m == "pixel" else skill(dp, [r["pixel"] for r in rows], samples, "pixel")[0]
            result[m] = {"skill": sk, "skill_pass": bool(passed),
                         "attribution": attribution(dp, [c[m] for c in cal], [r[m] for r in rows], samples, key, pixel_ok)}
        dp.atomic_write(args.out / f"{args.game}_descriptive.json", result)
        print(json.dumps({m: {a: result[m]["attribution"]["arms"][a] for a in dp.ARMS} for m in ("pixel", "feature")}, indent=1))


if __name__ == "__main__":
    main()
