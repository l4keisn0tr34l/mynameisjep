"""Brief 18: run the ordered F0 competence gate and its conditional follow-ups."""

import argparse
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import codex_gate12 as baseline
import codex_gate17 as previous
from codex_gate13b import load_frozen_encoder, nearest
from codex_gate15 import PROBE_UPDATES, WIDTH, ClampedFlow, clamp, probe_passed
from codex_gate16 import (
    BALL_DIM, GEOMETRY_STEPS, HORIZONS, check_metrics, energy_score, normal_fraction, tangent_basis,
)

CASES, MEMBERS, D, NB = baseline.CASES, baseline.MEMBERS, baseline.D, baseline.NB
CONTEXT, SEEDS = previous.CONTEXT, previous.SEEDS
UPDATES = {1: 10000, 2: 30000, 3: 30000}
SKILL_GATE = 0.10
REPORT = Path(__file__).resolve().parents[1] / "docs/codex/gate18.md"


class Predictor(ClampedFlow):
    def __init__(self, attempt):
        super().__init__()
        self.groups = NB if attempt == 3 else 1
        self.dim = D // self.groups
        hidden = 384
        self.context = nn.Linear((CONTEXT + 1) * self.dim, hidden)
        self.noise_time = nn.Linear(self.dim + 16, hidden, bias=False)
        layers = [nn.SiLU()]
        for _ in range(4):
            layers.extend((nn.Linear(hidden, hidden), nn.SiLU()))
        self.endpoint = nn.Sequential(*layers, nn.Linear(hidden, self.dim))

    def condition(self, context):
        frames = context.unflatten(-1, (self.groups, self.dim)).transpose(1, 2)
        velocity = baseline.DELTA_SCALE * (frames[:, :, -1] - frames[:, :, -2])
        return self.context(torch.cat((frames.flatten(start_dim=2), velocity), dim=-1))

    def forward(self, noise, time_features, condition):
        noise = noise.unflatten(-1, (self.groups, self.dim))
        times = time_features[:, None].expand(-1, self.groups, -1)
        hidden = self.noise_time(torch.cat((noise, times), dim=-1)) + condition
        return clamp(self.endpoint(hidden).flatten(start_dim=1))


def checkpoint(attempt, arm, seed):
    return baseline.CHECKPOINTS / f"gate18-a{attempt}-{arm}-seed{seed}-u{UPDATES[attempt]}.pt"


def write_once(block):
    if block not in REPORT.read_text():
        with REPORT.open("a") as report:
            report.write(block)


def trained(attempt, arm, seed, device):
    output = checkpoint(attempt, arm, seed)
    args = SimpleNamespace(arm=arm, seed=seed, width=WIDTH, updates=UPDATES[attempt],
                           probe_updates=PROBE_UPDATES)
    # Brief 17 looks up its predictor class, update budget and output path at call time.
    def output_path(*_args):
        return output

    if not output.exists():
        signals = (signal.SIGTERM, signal.SIGINT)
        handlers = [signal.getsignal(sig) for sig in signals]
        try:
            with patch.multiple(previous, FourFrameFlow=lambda: Predictor(attempt),
                                UPDATES=args.updates, checkpoint=output_path):
                previous.train(args, device)
        finally:
            for sig, handler in zip(signals, handlers):
                signal.signal(sig, handler)
    saved = baseline.load_checkpoint(output)
    assert (saved["arm"], saved["seed"], saved["width"], saved["updates"], saved["schedule"]) == (
        arm, seed, WIDTH, args.updates, args.updates,
    )
    if "gate" not in saved:
        with patch.object(baseline, "checkpoint", output_path):
            baseline.run_probe(args, device)
        saved = baseline.load_checkpoint(output)
    return saved


@torch.no_grad()
def evaluate(attempt, arm, seed, saved, device, followup=False):
    assert probe_passed(saved)
    encoder = load_frozen_encoder(saved, device)
    model = Predictor(attempt).to(device).eval()
    model.load_state_dict(saved["flow"])
    rng = np.random.default_rng(seed + 3000)
    paths = baseline.sim(CASES, baseline.TRAIN_FRAMES + baseline.HORIZON, rng)
    offsets = rng.integers(0, baseline.TRAIN_FRAMES - CONTEXT, CASES)
    truth = baseline.windows(paths, offsets, baseline.HORIZON + CONTEXT)
    clean, _ = baseline.clean_latents(encoder, truth, device)
    clean = clean.reshape(CASES, baseline.HORIZON + CONTEXT, D)
    balls = clean.unflatten(-1, (NB, BALL_DIM))

    # Replay the Brief 17 donor draws from h8 before taking the h15 draw.
    rng = np.random.default_rng(seed + 24000)
    cases = np.arange(CASES)[:, None]
    for _ in (8, 15):
        donors = rng.integers(0, CASES - 1, size=(CASES, MEMBERS))
        donors += donors >= cases
    assert (donors != cases).all()
    target = CONTEXT - 1 + 15
    reference, _ = baseline.clean_latents(encoder, truth[donors, target], device)
    climatology = energy_score(reference.reshape(CASES, MEMBERS, NB, BALL_DIM), balls[:, target])

    drift_steps = HORIZONS if followup and arm == "f0" else (15,) if followup else ()
    geometry_steps = GEOMETRY_STEPS if followup and arm == "f0" else ()
    if drift_steps:
        bank_paths = baseline.sim(1000, baseline.TRAIN_FRAMES, np.random.default_rng(seed + 15000))
        bank, _ = baseline.clean_latents(encoder, bank_paths, device)
    bases, true_geometry = {}, {}
    if geometry_steps:
        predecessors = [CONTEXT - 2 + h for h in geometry_steps]
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            positions = torch.as_tensor(truth[:, predecessors], device=device)
            basis_tensor = tangent_basis(encoder, positions)
        finally:
            torch.set_float32_matmul_precision(precision)
        bases = dict(zip(geometry_steps, basis_tensor.unbind(dim=1)))
        true_geometry = {
            h: normal_fraction(balls[:, pred + 1] - balls[:, pred], bases[h])
            for h, pred in zip(geometry_steps, predecessors)
        }

    result = {"climatology": climatology, "drift": [], "geometry": []}
    ks = (3, 64) if geometry_steps else (3,)
    for k in ks:
        rng = baseline.generator(device, seed + 5000)
        clocks = model.clock(torch.arange(k, device=device) / k)
        context = clean[:, :CONTEXT].repeat_interleave(MEMBERS, dim=0)
        for h in range(1, max((15, *drift_steps)) + 1):
            noise = torch.randn((len(context), D), device=device, generator=rng)
            generated = model.sample(context, noise, k, clocks)
            assert torch.isfinite(generated).all() and (generated.abs() <= 3).all()
            i = CONTEXT - 1 + h
            if k == 3 and h == 15:
                es = energy_score(generated.reshape(CASES, MEMBERS, NB, BALL_DIM), balls[:, i])
                result.update(es=es, skill=1 - es / climatology)
            if h in drift_steps:
                real_nn = nearest(clean[:, i], bank)[0].double().mean().item()
                model_nn = nearest(generated, bank)[0].double().mean().item()
                result["drift"].append((k, h, model_nn, real_nn, model_nn / real_nn))
            if h in bases:
                true_context = clean[:, h - 1:h - 1 + CONTEXT].repeat_interleave(MEMBERS, dim=0)
                teacher = generated if h == 1 else model.sample(true_context, noise, k, clocks)
                error = teacher.reshape(CASES, MEMBERS, NB, BALL_DIM) - balls[:, i, None]
                normal, zeros = normal_fraction(error, bases[h][:, None])
                result["geometry"].append((k, h, normal, zeros, *true_geometry[h]))
            context = previous.shift(context, generated)
    baseline.emit("evaluation", seed, attempt=attempt, arm=arm, followup=followup, **result)
    return result


def measurements(attempt, arm, seed, device, followup=False):
    output = checkpoint(attempt, arm, seed)
    saved = trained(attempt, arm, seed, device)
    key = "followup" if followup else "competence"
    if probe_passed(saved) and key not in saved:
        saved[key] = evaluate(attempt, arm, seed, saved, device, followup)
        baseline.save_checkpoint(output, lambda file: torch.save(saved, file))
    return saved["gate"]["rmse"], saved.get(key)


def run(device):
    check_metrics()
    summaries = {}
    for attempt in UPDATES:
        write_once(f"\n## Attempt {attempt} — {UPDATES[attempt]:,} joint updates\n\n"
                   "| Seed | Probe RMSE | Model ES | Climatology ES | h15 K=3 skill | Gate |\n"
                   "|---:|---:|---:|---:|---:|---|\n")
        scores = []
        for seed in SEEDS:
            rmse, result = measurements(attempt, "f0", seed, device)
            if result is None:
                write_once(f"| {seed} | {rmse:.8f} | — | — | — | Probe failed |\n")
                continue
            skill = result["skill"]
            scores.append((skill, seed))
            write_once(f"| {seed} | {rmse:.8f} | {result['es']:.8f} | "
                       f"{result['climatology']:.8f} | {skill:+.4%} | "
                       f"{'Pass' if skill >= SKILL_GATE else 'Fail'} |\n")
        summaries[attempt] = scores
        passed = len(scores) == len(SEEDS) and all(skill >= SKILL_GATE for skill, _ in scores)
        write_once(f"\nAttempt {attempt} competence gate **{'passed' if passed else 'failed'}**.\n")
        if passed:
            followups(attempt, device)
            return

    all_scores = [(skill, attempt, seed) for attempt, scores in summaries.items()
                  for skill, seed in scores]
    if all_scores:
        skill, attempt, seed = max(all_scores)
        best = f"Best h15 K=3 skill was **{skill:+.4%}** (attempt {attempt}, seed {seed}). "
    else:
        best = "No model passed the position probe, so h15 skill was unavailable. "
    write_once("\n## Decision\n\n"
               f"{best}The learned-latent toy cannot answer the question in this regime.\n")


def followups(attempt, device):
    decisions = []
    for seed in SEEDS:
        _, f0 = measurements(attempt, "f0", seed, device, followup=True)
        competence = baseline.load_checkpoint(checkpoint(attempt, "f0", seed))["competence"]
        assert f0["skill"] == competence["skill"]
        drift = "".join(f"| {k} | {h} | {model:.8f} | {real:.8f} | {ratio:.6f}× |\n"
                        for k, h, model, real, ratio in f0["drift"])
        geometry = "".join(
            f"| {k} | {h} | {normal:.4%} | 75% | {real:.4%} | {zeros} / {real_zeros} |\n"
            for k, h, normal, zeros, real, real_zeros in f0["geometry"]
        )
        write_once(f"\n## Follow-ups — seed {seed}\n\n"
                   "| K | Horizon | Generated 1-NN | Real 1-NN | Drift ratio |\n"
                   "|---:|---:|---:|---:|---:|\n" + drift +
                   "\n| K | Step | Error normal fraction | Isotropic null | "
                   "True transition normal fraction | Zero errors / transitions |\n"
                   "|---:|---:|---:|---:|---:|---:|\n" + geometry)
        rmse, f1 = measurements(attempt, "f1", seed, device, followup=True)
        if f1 is None:
            decisions.append(False)
            write_once(f"\nSeed {seed} F1 probe failed at RMSE {rmse:.8f}.\n")
            continue
        f0_ratio = next(ratio for k, h, _, _, ratio in f0["drift"] if (k, h) == (3, 15))
        f1_ratio = f1["drift"][0][-1]
        drift_pass = f1_ratio <= 0.5 * f0_ratio
        skill_pass = f1["skill"] >= f0["skill"]
        decisions.append(drift_pass and skill_pass)
        write_once(f"\nSeed {seed} F1 probe RMSE {rmse:.8f}. At h15, K=3, F0 and F1 "
                   f"drift ratios were {f0_ratio:.6f}× and {f1_ratio:.6f}× "
                   f"(F1/F0 {f1_ratio / f0_ratio:.4%}, drift {'pass' if drift_pass else 'fail'}). "
                   f"Skills were {f0['skill']:+.4%} and {f1['skill']:+.4%} "
                   f"(skill {'pass' if skill_pass else 'fail'}).\n")
    write_once(f"\nF1 **{'passed' if all(decisions) else 'failed'}** the preregistered switching rule.\n")


def check_predictor():
    torch.manual_seed(0)
    context, noise = torch.randn(2, CONTEXT, D), torch.randn(2, D)
    for attempt in (1, 3):
        model = Predictor(attempt)
        clocks = model.clock(torch.arange(3) / 3)
        generated = model.sample(context, noise, 3, clocks)
        assert generated.shape == (2, D) and (generated.abs() <= 3).all()
        if attempt == 3:
            flip_balls = lambda frames: frames.unflatten(-1, (NB, BALL_DIM)).flip(-2).flatten(-2)
            swapped = model.sample(flip_balls(context), flip_balls(noise), 3, clocks)
            torch.testing.assert_close(swapped, flip_balls(generated))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "check"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "check":
        check_predictor()
        check_metrics()
        return
    if not torch.cuda.is_available():
        raise SystemExit("Brief 18 requires CUDA via venv_gpu.")
    torch.set_float32_matmul_precision("high")
    run(torch.device("cuda"))


if __name__ == "__main__":
    main()
