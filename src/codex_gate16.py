"""Brief 16 inference-only forecast skill and tangent/normal diagnostics."""

import argparse
from time import monotonic

import numpy as np
import torch

from codex_gate12 import (
    CASES, D, HIGH, HORIZON, LOW, MEMBERS, NB, Q, TRAIN_FRAMES, Flow,
    check_crps, clean_latents, crps, emit, generator, load_checkpoint, sim, windows,
)
from codex_gate13b import assert_frozen, fine_checkpoint, inversion_grid, load_frozen_encoder
from codex_gate14 import decode
from codex_gate15 import WIDTH, UPDATES, ClampedFlow, checkpoint, probe_passed


HORIZONS = (8, 15, 24)
GEOMETRY_STEPS = (1, *HORIZONS)
BALL_DIM = D // NB


def simulator_step(position, angle, speed, rng):
    # Match stoch.sim, including the random draws consumed where no kick occurs.
    kick = rng.random(angle.shape) < Q
    angle = np.where(kick, rng.uniform(0, 2 * np.pi, angle.shape), angle)
    position = position + np.stack((np.cos(angle), np.sin(angle)), -1) * speed[..., None]
    for axis in range(2):
        hit = (position[..., axis] < LOW) | (position[..., axis] > HIGH)
        position[..., axis] = position[..., axis].clip(LOW, HIGH)
        angle = np.where(hit, np.pi - angle if axis == 0 else -angle, angle)
    return position, angle


def evaluation_data(seed):
    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZON, rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = windows(paths, offsets, HORIZON + 2)

    # Replay the path RNG to retrieve full-precision hidden states at initialization.
    rng = np.random.default_rng(seed + 3000)
    position = rng.uniform(0.15, 0.85, (CASES, NB, 2))
    angle = rng.uniform(0, 2 * np.pi, (CASES, NB))
    speed = rng.uniform(0.02, 0.05, (CASES, NB))
    initial_position = np.empty_like(position)
    initial_angle = np.empty_like(angle)
    for t, frame in enumerate(paths.swapaxes(0, 1)):
        np.testing.assert_array_equal(position.astype(np.float32), frame)
        selected = offsets + 1 == t
        initial_position[selected] = position[selected]
        initial_angle[selected] = angle[selected]
        position, angle = simulator_step(position, angle, speed, rng)

    position = np.repeat(initial_position[:, None], MEMBERS, axis=1)
    angle = np.repeat(initial_angle[:, None], MEMBERS, axis=1)
    oracle_rng = np.random.default_rng(seed + 14000)
    perfect = {}
    for h in range(1, HORIZON + 1):
        position, angle = simulator_step(position, angle, speed[:, None], oracle_rng)
        if h in HORIZONS:
            perfect[h] = position.astype(np.float32)

    clim_rng = np.random.default_rng(seed + 24000)
    cases = np.arange(CASES)[:, None]
    climatology = {}
    for h in HORIZONS:
        donors = clim_rng.integers(0, CASES - 1, size=(CASES, MEMBERS))
        donors += donors >= cases
        assert (donors != cases).all()
        climatology[h] = truth[donors, h + 1]
    return truth, climatology, perfect


def energy_score(samples, truth):
    distance = (samples - truth[:, None]).norm(dim=-1).mean()
    spread = (samples[:, :, None] - samples[:, None, :]).norm(dim=-1).mean()
    return (distance - 0.5 * spread).item()


@torch.enable_grad()
def tangent_basis(encoder, positions):
    # Summing an output coordinate gives all of its gradients at once because
    # each single-ball encoder evaluation is independent.
    jacobians = []
    for points in positions.reshape(-1, 2).split(512):
        points = points.detach().requires_grad_()
        latent = encoder.features(encoder.render(points)[:, None]).float()
        latent = 3 * (latent / 3).tanh()
        rows = [
            torch.autograd.grad(latent[:, i].sum(), points, retain_graph=i < BALL_DIM - 1)[0]
            for i in range(BALL_DIM)
        ]
        jacobians.append(torch.stack(rows, dim=-2))
    jacobian = torch.cat(jacobians).reshape(*positions.shape[:-1], BALL_DIM, 2)
    basis, triangular = torch.linalg.qr(jacobian, mode="reduced")
    tolerance = torch.finfo(jacobian.dtype).eps * BALL_DIM * jacobian.norm(dim=(-2, -1))
    assert (triangular.diagonal(dim1=-2, dim2=-1).abs() > tolerance[..., None]).all()
    return basis


def normal_fraction(displacement, basis):
    tangent = basis @ (basis.transpose(-1, -2) @ displacement.unsqueeze(-1))
    normal_sq = (displacement - tangent.squeeze(-1)).square().sum(-1)
    total_sq = displacement.square().sum(-1)
    # The directional fraction is undefined for a displacement of exactly zero.
    moving = total_sq > 0
    fraction = normal_sq[moving] / total_sq[moving]
    return fraction.mean().item(), int((~moving).sum().item())


def check_metrics():
    check_crps()
    samples = torch.tensor([[[[0.0, 0.0]], [[2.0, 0.0]]]])
    assert energy_score(samples, torch.tensor([[[1.0, 0.0]]])) == 0.5
    basis = torch.eye(3)[:, :2]
    assert normal_fraction(torch.tensor([[1.0, 0.0, 0.0]]), basis) == (0.0, 0)
    assert normal_fraction(torch.tensor([[0.0, 0.0, 1.0]]), basis) == (1.0, 0)
    assert normal_fraction(torch.tensor([[1.0, 0.0, 1.0]]), basis) == (0.5, 0)


@torch.no_grad()
def evaluate(arm, seed, device):
    started = monotonic()
    baseline_arm = "v1" if arm == "v1" else "v0"
    base = load_checkpoint(checkpoint(baseline_arm, seed, WIDTH, UPDATES))
    stored_arm = "flow" if baseline_arm == "v0" and seed in (2, 3) else baseline_arm
    assert (base["arm"], base["seed"], base["width"], base["updates"]) == (
        stored_arm, seed, WIDTH, UPDATES,
    )
    assert probe_passed(base)
    saved = base
    if arm in ("fl", "es"):
        saved = load_checkpoint(fine_checkpoint(arm, seed))
        assert (saved["arm"], saved["seed"], saved["updates"]) == (arm, seed, 3000)
        assert_frozen(saved, base)
    encoder = load_frozen_encoder(base, device)
    model = (ClampedFlow() if arm == "v1" else Flow()).to(device).eval()
    model.load_state_dict(saved["flow"])

    truth, climatology, perfect = evaluation_data(seed)
    truth = torch.from_numpy(truth)
    clean, _ = clean_latents(encoder, truth, device)
    clean = clean.reshape(CASES, HORIZON + 2, D)
    clean_balls = clean.reshape(CASES, HORIZON + 2, NB, BALL_DIM)
    grid_xy, grid_z = inversion_grid(encoder, device)

    reference_es = {}
    for h in HORIZONS:
        for label, draws in (("climatology", climatology[h]), ("perfect", perfect[h])):
            encoded, _ = clean_latents(encoder, draws, device)
            score = energy_score(encoded.reshape(CASES, MEMBERS, NB, BALL_DIM), clean_balls[:, h + 1])
            if label == "climatology":
                reference_es[h] = score
            decoded = decode(encoded, grid_xy, grid_z).reshape(CASES, MEMBERS, NB, 2).cpu()
            emit("reference", seed, arm=arm, h=h, ensemble=label, es=score,
                 crps=crps(torch.from_numpy(draws), truth[:, h + 1]).item(),
                 decoded_crps=crps(decoded, truth[:, h + 1]).item())

    bases = {}
    if arm in ("v0", "v1"):
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            positions = truth[:, GEOMETRY_STEPS].to(device)
            bases = dict(zip(GEOMETRY_STEPS, tangent_basis(encoder, positions).unbind(dim=1)))
        finally:
            torch.set_float32_matmul_precision(precision)
        for h, basis in bases.items():
            fraction, zeros = normal_fraction(clean_balls[:, h + 1] - clean_balls[:, h], basis)
            emit("true_normal", seed, arm=arm, h=h, fraction=fraction, zeros=zeros)

    initial = clean[:, :2].repeat_interleave(MEMBERS, dim=0)
    assert initial.shape == (CASES * MEMBERS, 2, D)
    for k in (3, 64):
        rng = generator(device, seed + 5000)
        clocks = model.clock(torch.arange(k, device=device) / k)
        context = initial
        for h in range(1, HORIZON + 1):
            noise = torch.randn((len(context), D), device=device, generator=rng)
            generated = model.sample(context, noise, k, clocks)
            if h in bases:
                true_context = clean[:, h - 1:h + 1].repeat_interleave(MEMBERS, dim=0)
                teacher = generated if h == 1 else model.sample(true_context, noise, k, clocks)
                for label, delta in (("teacher", teacher - true_context[:, -1]),
                                     ("self", generated - context[:, -1])):
                    fraction, zeros = normal_fraction(
                        delta.reshape(CASES, MEMBERS, NB, BALL_DIM), bases[h][:, None])
                    emit("model_normal", seed, arm=arm, k=k, h=h, context=label,
                         fraction=fraction, zeros=zeros)
            context = torch.stack((context[:, -1], generated), dim=1)
            if h not in HORIZONS:
                continue
            assert torch.isfinite(generated).all()
            if arm == "v1":
                assert (generated.abs() <= 3).all()
            score = energy_score(generated.reshape(CASES, MEMBERS, NB, BALL_DIM), clean_balls[:, h + 1])
            decoded = decode(generated, grid_xy, grid_z).reshape(CASES, MEMBERS, NB, 2).cpu()
            emit("rollout", seed, arm=arm, k=k, h=h, es=score, skill=1 - score / reference_es[h],
                 crps=crps(decoded, truth[:, h + 1]).item())
    emit("done", seed, arm=arm, seconds=monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("v0", "v1", "fl", "es"))
    parser.add_argument("--seed", required=True, type=int, choices=(2, 3, 4, 5))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.arm in ("fl", "es") and args.seed not in (2, 3):
        parser.error("FL and ES checkpoints are available for seeds 2 and 3")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    check_metrics()
    evaluate(args.arm, args.seed, device)


if __name__ == "__main__":
    main()
