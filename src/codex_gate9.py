"""Trace the Gate 7 one-step slow tail and test one localized oracle substitution."""

import argparse

import numpy as np
import torch

from codex_gate3 import InteriorOracle, known_answer
from codex_gate7 import (
    CASES, CUTOFF, HORIZONS, MAX_SPEED, MEMBERS, SEEDS, STEPS, TRAIN_FRAMES,
    WALL_EPS, Flow, checkpoint, clearance, draws, load_checkpoint, sim, turns, windows,
)
from codex_stoch import NB


def interior_mask(context):
    speed = (context[:, 1] - context[:, 0]).norm(dim=-1)
    return ((speed >= CUTOFF) & (speed <= MAX_SPEED)
            & (clearance(context[:, 1]) > MAX_SPEED + WALL_EPS))


def evaluation(seed):
    saved = load_checkpoint(checkpoint(seed))
    assert (saved["gate1"]["seed"] if "gate1" in saved else saved["seed"]) == seed
    model = Flow(saved["model"]["scale"]).eval()
    model.load_state_dict(saved["model"])
    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZONS[-1], rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.from_numpy(windows(paths, offsets, 3))
    interior = interior_mask(truth[:, :2])
    context = truth[:, :2].repeat_interleave(MEMBERS, dim=0)
    generator = torch.Generator().manual_seed(seed + 5000)
    noise = torch.randn(context[:, 1].shape, generator=generator)
    return model, truth, interior, context, noise


def measure(model, context, noise):
    current = context[:, 1]
    return (current + draws(model, context, noise, STEPS)) - current


def trace(model, context, noise, balls):
    rows = torch.arange(len(balls))
    scale = model.scale[balls].double()
    velocity = (context[:, 1] - context[:, 0])[rows, balls].double()
    oracle = InteriorOracle(scale, 1)
    condition = model.condition(context)
    oracle_condition = oracle.condition(velocity)
    z = noise
    oracle_z = noise[rows, balls].double()
    records = []
    for step in range(STEPS):
        tau = z.new_full((len(z),), step / STEPS)
        endpoint = model(z, tau, condition, 0.0)
        same_state = oracle(z[rows, balls].double(), tau, oracle_condition, 0.0)
        oracle_endpoint = oracle(oracle_z, tau, oracle_condition, 0.0)
        state, x, same_x, oracle_state, oracle_x = (
            value * scale for value in
            (z[rows, balls], endpoint[rows, balls], same_state, oracle_z, oracle_endpoint)
        )
        records.append(torch.stack((
            state.norm(dim=-1), oracle_state.norm(dim=-1), x.norm(dim=-1),
            same_x.norm(dim=-1), oracle_x.norm(dim=-1), (x - same_x).square().sum(dim=-1),
        ), dim=1))
        z = z + (endpoint - z) / (STEPS - step)
        oracle_z = oracle_z + (oracle_endpoint - oracle_z) / (STEPS - step)

    final = z[rows, balls] * model.scale[balls]
    terminal = torch.full_like(records[-1], torch.nan)
    terminal[:, 0] = final.norm(dim=-1)
    terminal[:, 1] = (oracle_z * scale).norm(dim=-1)
    return torch.stack(records + [terminal]), final


def collect(seed):
    model, truth, interior, context, noise = evaluation(seed)
    eligible = interior.repeat_interleave(MEMBERS, dim=0)
    delta = measure(model, context, noise)
    slow = eligible & (delta.norm(dim=-1) < CUTOFF)
    incoming = context[:, 1] - context[:, 0]
    turning = torch.from_numpy(turns(delta.numpy(), incoming.numpy()))
    straight = slow & ~turning
    generator = torch.Generator().manual_seed(seed + 9000)
    member = torch.randint(MEMBERS, (CASES, NB), generator=generator)
    random_rows = torch.arange(CASES)[:, None] * MEMBERS + member
    random = torch.zeros_like(eligible)
    random[random_rows, torch.arange(NB)] = interior
    hit_context = slow.reshape(CASES, MEMBERS, NB).any(dim=1)
    groups = (slow, straight, random, random & hit_context.repeat_interleave(MEMBERS, dim=0))
    rows, balls = torch.where(slow | random)
    records, final = [], []
    for batch in torch.arange(len(rows)).split(512):
        values, endpoint = trace(model, context[rows[batch]], noise[rows[batch]], balls[batch])
        records.append(values)
        final.append(endpoint)
    final = torch.cat(final)
    torch.testing.assert_close(final, delta[rows, balls], rtol=0, atol=2e-7)
    assert torch.equal(final.norm(dim=-1) < CUTOFF, slow[rows, balls])
    records = torch.cat(records, dim=1)
    simulator_slow = ((truth[:, 2] - truth[:, 1]).norm(dim=-1)[interior] < CUTOFF).sum()
    return ([records[:, group[rows, balls]] for group in groups],
            [incoming.norm(dim=-1)[group] for group in groups], int(simulator_slow))


def crossing_stats(state):
    below = state < CUTOFF
    assert below[-1].all()
    first = below.long().argmax(dim=0)
    downward = below[1:] & ~below[:-1]
    first_down = (1 + downward.long().argmax(dim=0)).masked_fill(~downward.any(dim=0), STEPS + 1)
    grid = torch.arange(STEPS + 1)[:, None]
    sustained = 1 + torch.where(~below, grid, -1).amax(dim=0)
    return first, first_down, sustained


def choose_interval(excess):
    positive = excess.clamp_min(0)
    peak = int(positive.argmax())
    mass = positive.sum().item()
    assert mass > 0
    for width in range(1, STEPS + 1):
        candidates = [
            (positive[start:start + width].sum().item(), start)
            for start in range(max(0, peak - width + 1), min(peak, STEPS - width) + 1)
        ]
        captured, start = max(candidates, key=lambda item: (item[0], -item[1]))
        if captured >= 0.8 * mass:
            return start, start + width - 1, peak, captured / mass


def diagnostic():
    outcomes = [collect(seed) for seed in SEEDS]
    pooled = [torch.cat(group, dim=1) for group in zip(*(result[0] for result in outcomes))]
    means = [group.mean(dim=1) for group in pooled]
    speeds = [torch.cat(group) for group in zip(*(result[1] for result in outcomes))]
    slow, straight, random, affected = pooled
    print("## Paired Euler paths and denoiser error\n")
    print("| Cohort | Draws | Mean incoming speed |")
    print("| --- | ---: | ---: |")
    for name, group, speed in zip(
            ("Slow", "Straight slow", "Random", "Random member of a slow-draw context"), pooled, speeds):
        print(f"| {name} | {group.shape[1]:,} | {speed.mean():.5f} |")
    print(f"\nSimulator slow successors: {sum(result[2] for result in outcomes)}/{random.shape[1]:,}.")
    print(f"The learned baseline had {slow.shape[1]:,}/{random.shape[1] * MEMBERS:,} slow draws, "
          f"including {straight.shape[1]:,} straight draws.")
    print("\n| Slow cohort | Crossing event | Started below | Median τ | 10th–90th percentile τ | Never crossed downward |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for name, group in (("All", slow), ("Straight", straight)):
        first, down, sustained = crossing_stats(group[:, :, 0])
        for label, times in zip(("First below", "First downward crossing", "Final stretch below"),
                                (first, down, sustained)):
            observed = times[times <= STEPS]
            lo, median, hi = (observed.double() / STEPS).quantile(
                torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
            ).tolist()
            print(f"| {name} | {label} | {int((first == 0).sum()):,} | "
                  f"{median:.3f} | {lo:.3f}–{hi:.3f} | {int((times > STEPS).sum()):,} |")

    print("\nAt τ = 1, the full oracle reference ended below 0.02 on "
          f"{int((slow[-1, :, 1] < CUTOFF).sum())}/{slow.shape[1]:,} of the baseline slow draws and "
          f"{int((straight[-1, :, 1] < CUTOFF).sum())}/{straight.shape[1]:,} of the baseline straight slow draws. "
          f"The oracle x-prediction at τ = 63/64 on the learned state was below 0.02 on "
          f"{int((slow[-2, :, 3] < CUTOFF).sum())}/{slow.shape[1]:,} baseline slow draws.\n")
    print("Norms are straight-slow cohort means. The error columns give "
          "√E[‖network prediction − oracle prediction‖²] on the learned states. "
          "Values are in units of 0.001 displacement.")
    print("\n| τ | Learned state | Oracle state | Network x | Oracle x on learned state | Oracle x on oracle state "
          "| Slow error | Straight slow error | Random error | Slow-context error | First below (all / straight) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    first_counts = [torch.bincount(crossing_stats(group[:, :, 0])[0], minlength=STEPS + 1)
                    for group in (slow, straight)]
    for i, values in enumerate(means[1]):
        norm_cells = [f"{1000 * value:.2f}" for value in values[:5]]
        error_cells = [f"{1000 * group[i, 5].sqrt():.2f}" for group in means]
        if i == STEPS:
            norm_cells[2:] = ["—"] * 3
            error_cells = ["—"] * 4
        counts = f"{first_counts[0][i]} / {first_counts[1][i]}"
        print("| " + " | ".join([f"{i}/{STEPS}", *norm_cells, *error_cells, counts]) + " |")

    start, end, peak, share = choose_interval(means[1][:-1, 5] - means[2][:-1, 5])
    print(f"\nThe peak excess squared error occurs at τ = {peak}/{STEPS}. "
          f"The selected window is **{start}/{STEPS} through {end}/{STEPS}, inclusive**, "
          f"which captures {share:.1%} of the positive excess ({end - start + 1} of {STEPS} calls).")


class OracleWindow:
    def __init__(self, model, start, end):
        self.model = model
        self.scale = model.scale
        self.start = start
        self.end = end

    def condition(self, context):
        eligible = interior_mask(context)
        scale = self.scale.expand_as(context[:, 1])[eligible].double()
        oracle = InteriorOracle(scale, 1)
        velocity = (context[:, 1] - context[:, 0])[eligible].double()
        return self.model.condition(context), eligible, oracle, oracle.condition(velocity)

    def __call__(self, z, tau, condition, step):
        learned, eligible, oracle, posterior = condition
        endpoint = self.model(z, tau, learned, step)
        if self.start <= int(tau[0] * STEPS) <= self.end and eligible.any():
            selected = z[eligible].double()
            parts = (slice(i, i + 512) for i in range(0, len(selected), 512))
            answer = [oracle(selected[part], tau, tuple(field[part] for field in posterior), 0.0)
                      for part in parts]
            endpoint[eligible] = torch.cat(answer).to(endpoint.dtype)
        return endpoint


def intervention(start, end):
    print("\n## Localized oracle intervention\n", flush=True)
    print("| Seed | Eligible draws | Baseline slow | Oracle-window slow | Recovered | New slow | Straight slow, before → after |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    totals = np.zeros(7, dtype=int)
    for seed in SEEDS:
        model, _, interior, context, noise = evaluation(seed)
        eligible = interior.repeat_interleave(MEMBERS, dim=0)
        before_delta = measure(model, context, noise)
        after_delta = measure(OracleWindow(model, start, end), context, noise)
        incoming = (context[:, 1] - context[:, 0]).numpy()
        before = eligible & (before_delta.norm(dim=-1) < CUTOFF)
        after = eligible & (after_delta.norm(dim=-1) < CUTOFF)
        recovered = before & ~after
        new = after & ~before
        before_straight = before & ~torch.from_numpy(turns(before_delta.numpy(), incoming))
        after_straight = after & ~torch.from_numpy(turns(after_delta.numpy(), incoming))
        counts = [int(mask.sum()) for mask in (
            eligible, before, after, recovered, new, before_straight, after_straight)]
        totals += counts
        print_intervention(seed, counts)
    print_intervention("Pooled", totals)
    assert totals[2] == totals[1] - totals[3] + totals[4]


def print_intervention(seed, counts):
    n, before, after, recovered, new, straight_before, straight_after = counts
    print(f"| {seed} | {n:,} | {before:,} ({before / n:.3%}) | {after:,} ({after / n:.3%}) "
          f"| {recovered:,} | {new:,} | {straight_before:,} → {straight_after:,} |", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-window", type=int, nargs=2, metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.oracle_window is None:
        known_answer()
        diagnostic()
    else:
        start, end = args.oracle_window
        if not 0 <= start <= end < STEPS:
            parser.error(f"require 0 <= FIRST <= LAST < {STEPS}")
        intervention(start, end)


if __name__ == "__main__":
    main()
