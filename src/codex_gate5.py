"""Brief 5 analysis of wall contact and exposure at K=64 and K=4."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from codex_stoch import (
    Flow, HIGH, LOW, NB, TRAIN_FRAMES, oracle_moments, oracle_trace, sample, sim, train, windows,
)
from codex_stoch_rollout import CASES, MEMBERS


CHECKPOINTS = Path(__file__).resolve().parents[1] / "ckpt"
VALIDATED = Path("/tmp/jepresearch-brief3-gate1.pt")


def checkpoint(seed):
    return CHECKPOINTS / f"gate5-flow-seed{seed}.pt"


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            write(file)
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def prepare(seed):
    CHECKPOINTS.mkdir(exist_ok=True)
    seed_one = checkpoint(1)
    if not seed_one.exists():
        source = load_checkpoint(VALIDATED)
        assert source["gate1"]["seed"] == 1 and source["gate1"]["passed"]
        save_checkpoint(seed_one, lambda file: file.write(VALIDATED.read_bytes()))
    path = checkpoint(seed)
    if path.exists():
        return
    updates = load_checkpoint(seed_one)["steps"]
    model = train(seed, updates)
    saved = dict(model=model.state_dict(), seed=seed, steps=updates)
    save_checkpoint(path, lambda file: torch.save(saved, file))
    print(f"Saved {path} after {updates} updates", flush=True)


HORIZONS = (16, 24)
PROBES = (1, 8, 15, 23)
WALL_EPS = 1e-6
SPEED_CALIPER = 0.001
WALL_CALIPER = 0.005
MAX_TRUE_SPEED = 0.05


def clearance(position):
    return torch.minimum(position - LOW, HIGH - position).amin(dim=-1)


def speed_stats(model_speed, true_speed, mask):
    model_speed, true_speed = model_speed[mask], true_speed[mask]
    return dict(n=model_speed.numel(), model_sum=model_speed.double().sum().item(),
                true_sum=true_speed.double().sum().item())


def emit(stage, seed, **results):
    print(json.dumps(dict(stage=stage, seed=seed, **results), allow_nan=False), flush=True)


def draws(model, contexts, noise, steps):
    if len(contexts) == 0:
        return torch.empty_like(noise)
    return torch.cat([sample(model, c, z, steps)
                      for c, z in zip(contexts.split(2048), noise.split(2048))])


def oracle_speed(context, drift, speed):
    position = context[:, 1].numpy().astype(np.float64)
    previous = position - context[:, 0].numpy()
    means = [oracle_moments(position[s], drift[s], speed[s], previous[s])[2]
             for s in (slice(i, i + 256) for i in range(0, len(position), 256))]
    return torch.from_numpy(np.concatenate(means))


def teacher_forced(seed, context, drift, speed, model_speed):
    distance = clearance(context[:, 1])
    post_clip = distance <= WALL_EPS
    interior = distance > torch.from_numpy(speed) + WALL_EPS
    expected = oracle_speed(context, drift, speed)
    groups = {"interior": interior, "wall_adjacent": ~(interior | post_clip), "post_clip": post_clip}
    emit("teacher", seed, groups={name: speed_stats(model_speed, expected, mask)
                                  for name, mask in groups.items()})


def match_controls(free_speed, free_wall, true_speed, true_wall):
    free_values = torch.stack((free_speed, free_wall), dim=-1)
    true_values = torch.stack((true_speed, true_wall), dim=-1)
    tolerances = free_values.new_tensor([SPEED_CALIPER, WALL_CALIPER])
    # Preserve boundary and guaranteed-interior status in addition to the calipers.
    controls = []
    for batch in free_values.split(512):
        gaps = (batch[:, None, :] - true_values).abs() / tolerances
        free_distance = batch[:, None, 1]
        true_distance = true_values[:, 1]
        same_region = ((free_distance <= WALL_EPS) == (true_distance <= WALL_EPS)) & (
            (free_distance > MAX_TRUE_SPEED + WALL_EPS) == (true_distance > MAX_TRUE_SPEED + WALL_EPS)
        )
        valid = (gaps <= 1).all(dim=-1) & same_region & (free_distance >= -WALL_EPS)
        cost = gaps.square().sum(dim=-1).masked_fill(~valid, torch.inf)
        best_cost, best = cost.min(dim=-1)
        controls.append(best.masked_fill(best_cost.isinf(), -1))
    return torch.cat(controls)


def exposure(model, seed, k, context, free_speed, noise, free_hit, true_context, drift, speed):
    free_previous = (context[:, 1] - context[:, 0]).norm(dim=-1)
    true_previous = (true_context[:, 1] - true_context[:, 0]).norm(dim=-1)
    free_wall = clearance(context[:, 1])
    true_wall = clearance(true_context[:, 1])
    expected = oracle_speed(true_context, drift, speed)
    no_hit_interior = ~free_hit & (free_wall > MAX_TRUE_SPEED + WALL_EPS)
    pairs = []
    for ball in range(NB):
        controls = match_controls(free_previous[:, ball], free_wall[:, ball],
                                  true_previous[:, ball], true_wall[:, ball])
        queries = torch.where(controls >= 0)[0]
        matched = controls[queries]
        teacher_context = true_context[matched]
        delta = draws(model, teacher_context, noise[queries], 64)
        teacher = ((teacher_context[:, 1] + delta) - teacher_context[:, 1]).norm(dim=-1)[:, ball]
        previous = free_previous[queries, ball]
        teacher_previous = true_previous[matched, ball]
        pairs.append((free_speed[queries, ball], teacher, expected[matched, ball],
                      previous, teacher_previous,
                      (free_wall[queries, ball] - true_wall[matched, ball]).abs(),
                      no_hit_interior[queries, ball]))
    free, teacher, reference, previous, teacher_previous, wall_gap, interior = map(torch.cat, zip(*pairs))
    speed_gap = previous - teacher_previous
    normalized_gap = (teacher[interior] / teacher_previous[interior]
                      - free[interior] / previous[interior])
    cohorts = {"all": (torch.ones_like(interior), free_speed.numel()),
               "no_hit_interior": (interior, int(no_hit_interior.sum()))}
    emit("exposure", seed, k=k, groups={name: dict(
        **speed_stats(free, reference, mask), teacher_sum=teacher[mask].double().sum().item(),
        speed_gap_sum=speed_gap[mask].abs().double().sum().item(),
        signed_speed_gap_sum=speed_gap[mask].double().sum().item(),
        wall_gap_sum=wall_gap[mask].double().sum().item(),
        normalized_gap_sum=normalized_gap.double().sum().item() if name == "no_hit_interior" else 0.0,
        eligible=eligible) for name, (mask, eligible) in cohorts.items()})


@torch.inference_mode()
def evaluate(seed, steps):
    saved = load_checkpoint(checkpoint(seed))
    assert (saved["gate1"]["seed"] if "gate1" in saved else saved["seed"]) == seed
    state = saved["model"]
    model = Flow(state["scale"])
    model.load_state_dict(state)
    model.eval()

    rng = np.random.default_rng(seed + 3000)
    frames = TRAIN_FRAMES + HORIZONS[-1]
    paths, drift, speeds = oracle_trace(CASES, frames, rng)
    assert np.array_equal(paths, sim(CASES, frames, np.random.default_rng(seed + 3000)))
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.from_numpy(windows(paths, offsets, HORIZONS[-1] + 2))
    drift = windows(drift, offsets, HORIZONS[-1] + 2)
    true_wall = clearance(truth)
    true_hit = torch.zeros((CASES, NB), dtype=torch.bool)
    context = truth[:, :2].repeat_interleave(MEMBERS, dim=0)
    free_hit = clearance(context[:, 1]) <= WALL_EPS
    generator = torch.Generator().manual_seed(seed + 5000)
    probes = []
    for h in range(1, HORIZONS[-1] + 1):
        noise = torch.randn(CASES * MEMBERS, NB, 2, generator=generator)
        position = context[:, 1] + draws(model, context, noise, steps)
        speed = (position - context[:, 1]).norm(dim=-1)
        ensemble_speed = speed.reshape(CASES, MEMBERS, NB)
        if steps == 64 and h == 1:
            teacher_forced(seed, truth[:, :2], drift[:, 1], speeds, ensemble_speed.mean(dim=1))
        if steps == 64 and h - 1 in PROBES:
            probes.append((h - 1, context, speed, noise, free_hit, truth[:, h - 1:h + 1], drift[:, h], speeds))
        true_hit |= true_wall[:, h + 1] <= WALL_EPS
        free_hit = free_hit | (clearance(position) <= WALL_EPS)
        if h in HORIZONS:
            realized = (truth[:, h + 1] - truth[:, h]).norm(dim=-1)
            measured = ensemble_speed.mean(dim=1)
            both_clear = ~free_hit.reshape(CASES, MEMBERS, NB) & ~true_hit[:, None, :]
            groups = {"all": speed_stats(measured, realized, torch.ones_like(true_hit)),
                      "true_contact": speed_stats(measured, realized, true_hit),
                      "true_no_contact": speed_stats(measured, realized, ~true_hit),
                      "both_clear": speed_stats(ensemble_speed, realized[:, None].expand_as(ensemble_speed), both_clear)}
            assert groups["true_contact"]["n"] + groups["true_no_contact"]["n"] == CASES * NB
            emit("rollout", seed, steps=steps, h=h, groups=groups)
        context = torch.stack((context[:, 1], position), dim=1)
    for probe in probes:
        exposure(model, seed, *probe)


def check_matching():
    selected = match_controls(torch.tensor([0.03, 0.04, 0.03, 0.03, 0.03]),
                              torch.tensor([0.200, 0.200, -0.001, 0.051, 0.002]),
                              torch.tensor([0.0304, 0.0300, 0.03, 0.03]),
                              torch.tensor([0.201, 0.202, 0.049, 0.000]))
    assert selected.tolist() == [1, -1, -1, -1, -1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--steps", type=int, choices=(4, 64))
    args = parser.parse_args()
    if args.prepare == (args.steps is not None):
        parser.error("choose either --prepare or --steps")
    torch.set_num_threads(1)
    if args.prepare:
        prepare(args.seed)
    else:
        check_matching()
        evaluate(args.seed, args.steps)


if __name__ == "__main__":
    main()
