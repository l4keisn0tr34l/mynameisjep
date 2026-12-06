"""Measure whether one-step inflow explains the K=64 rollout slow tail."""

import numpy as np
import torch

from codex_gate5 import (
    CASES, MEMBERS, Flow, WALL_EPS, checkpoint, clearance, draws, emit, load_checkpoint,
)
from codex_gate6 import CUTOFF, SEEDS, rollout
from codex_stoch import TRAIN_FRAMES, sim, turns, windows


HORIZONS = (8, 16, 24)
MAX_SPEED = 0.05
STEPS = 64


def angular_counts(delta, incoming, interior):
    speed = delta.norm(dim=-1)
    slow = speed < CUTOFF
    turning = torch.from_numpy(turns(delta.numpy(), incoming.numpy()))
    assert (speed[interior] > 1e-7).all(), "A sample has no measurable turn angle"
    return torch.tensor([
        [int(group.sum()), int((group & slow).sum())]
        for group in (interior & ~turning, interior & turning)
    ])


@torch.inference_mode()
def one_step(seed):
    saved = load_checkpoint(checkpoint(seed))
    assert (saved["gate1"]["seed"] if "gate1" in saved else saved["seed"]) == seed
    model = Flow(saved["model"]["scale"])
    model.load_state_dict(saved["model"])
    model.eval()

    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZONS[-1], rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.from_numpy(windows(paths, offsets, 3))
    incoming = truth[:, 1] - truth[:, 0]
    speed = incoming.norm(dim=-1)
    interior = ((speed >= CUTOFF) & (speed <= MAX_SPEED)
                & (clearance(truth[:, 1]) > MAX_SPEED + WALL_EPS))
    simulator = angular_counts(truth[:, 2] - truth[:, 1], incoming, interior)

    context = truth[:, :2].repeat_interleave(MEMBERS, dim=0)
    current = context[:, 1]
    generator = torch.Generator().manual_seed(seed + 5000)
    noise = torch.randn(current.shape, generator=generator)
    delta = (current + draws(model, context, noise, STEPS)) - current
    flow = angular_counts(delta, incoming.repeat_interleave(MEMBERS, dim=0),
                          interior.repeat_interleave(MEMBERS, dim=0))
    assert flow[:, 0].sum() == MEMBERS * simulator[:, 0].sum()
    return flow, simulator, int((delta.norm(dim=-1) < CUTOFF).sum())


def transition_counts(speed):
    bins = (speed >= CUTOFF).long() + (speed > MAX_SPEED).long()
    transitions = torch.stack([
        torch.bincount(3 * previous + current, minlength=9).reshape(3, 3)
        for previous, current in zip(bins, bins[1:])
    ])
    slow = (speed < CUTOFF).sum(dim=1)
    assert torch.equal(transitions[:, 0, :].sum(dim=1), slow[:-1])
    assert torch.equal(transitions[:, :, 0].sum(dim=1), slow[1:])
    assert (transitions.sum(dim=(1, 2)) == speed.shape[1]).all()
    return transitions, slow


def predict(start, inflow, recovery):
    tail = [start]
    for _ in range(HORIZONS[-1]):
        tail.append((1 - recovery) * tail[-1] + inflow * (1 - tail[-1]))
    return tail


def main():
    torch.set_num_threads(1)
    teacher = []
    start_counts = {}
    for seed in SEEDS:
        flow, simulator, start_counts[seed] = one_step(seed)
        teacher.append((flow, simulator))
        emit("one_step", seed, flow=flow.tolist(), simulator=simulator.tolist())
    flow, simulator = (torch.stack(group).sum(dim=0) for group in zip(*teacher))
    emit("one_step", "pooled", flow=flow.tolist(), simulator=simulator.tolist())
    teacher_inflow = flow[:, 1].sum().item() / flow[:, 0].sum().item()

    results = []
    for seed in SEEDS:
        speed, true_speed, _ = rollout(seed, STEPS)
        transitions, slow = transition_counts(speed)
        assert slow[1].item() == start_counts[seed]
        true_slow = (true_speed < CUTOFF).sum(dim=1)
        results.append((transitions, slow, true_slow))
        emit("rollout", seed, transitions=transitions.tolist(), slow=slow.tolist(),
             true_slow=true_slow.tolist(), n=speed.shape[1], true_n=true_speed.shape[1])

    transitions, slow, true_slow = (torch.stack(group).sum(dim=0) for group in zip(*results))
    total = transitions.sum(dim=0)
    inflow = total[1:, 0].sum().item() / total[1:, :].sum().item()
    recovery = total[0, 1:].sum().item() / total[0, :].sum().item()
    n = transitions[0].sum().item()
    measured = slow.double() / n
    assert measured[0].item() == true_slow[0].item() / (n // MEMBERS)
    from_teacher = predict(measured[0].item(), teacher_inflow, recovery)
    from_rollout = predict(measured[0].item(), inflow, recovery)
    emit("rates", "pooled", teacher_inflow=teacher_inflow, rollout_inflow=inflow,
         recovery=recovery, initial_tail=measured[0].item(), counts=total.tolist())
    emit("rollout", "pooled", transitions=transitions.tolist(), slow=slow.tolist(),
         true_slow=true_slow.tolist(), n=n, true_n=n // MEMBERS)
    for h in HORIZONS:
        observed = measured[h].item()
        emit("prediction", "pooled", h=h, teacher=from_teacher[h], rollout=from_rollout[h],
             measured=observed, true=true_slow[h].item() / (n // MEMBERS),
             teacher_relative_error=abs(from_teacher[h] / observed - 1),
             rollout_relative_error=abs(from_rollout[h] / observed - 1))


if __name__ == "__main__":
    main()
