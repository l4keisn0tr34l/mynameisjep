"""Brief 12: joint stochastic latent flow and its clean-position probe gate."""

import argparse
import math
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from codex_gate5 import (
    CHECKPOINTS, MAX_TRUE_SPEED, WALL_EPS, clearance, emit, load_checkpoint, save_checkpoint,
)
from codex_stoch import HIGH, LOW, NB, Q, TRAIN_FRAMES, oracle_trace, sim, windows
from codex_stoch_rollout import CASES, MEMBERS, check_crps, crps
from testbed import D, varreg


RESOLUTION = 64
BATCH = 128
TRAIN_K = 3
GATE = 0.004
DELTA_SCALE = 4.0
HORIZON = 24
CUTOFF = 0.02


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("grid", (torch.arange(RESOLUTION) + 0.5) / RESOLUTION)
        self.features = nn.Sequential(
            nn.Conv2d(1, width, 7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv2d(width, width * 2, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(width * 2 * (RESOLUTION // 8) ** 2, width * 16),
            nn.GELU(),
            nn.Linear(width * 16, D // NB),
        )

    def render(self, positions):
        x, y = positions.unbind(-1)
        gx = (-0.5 * ((x[..., None] - self.grid) / 0.06).square()).exp()
        gy = (-0.5 * ((y[..., None] - self.grid) / 0.06).square()).exp()
        return gy[..., :, None] * gx[..., None, :]

    def forward(self, images):
        leading = images.shape[:-3]
        images = images.reshape(-1, 1, RESOLUTION, RESOLUTION)
        z = self.features(images).float().reshape(*leading, D)
        return 3 * (z / 3).tanh()

    def encode(self, positions):
        return self(self.render(positions))


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frequency", 2 * math.pi * torch.logspace(0, 2, 8))
        self.context = nn.Linear(2 * D, 192)
        self.noise_time = nn.Linear(D + 16, 192, bias=False)
        self.endpoint = nn.Sequential(
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, D),
        )

    def condition(self, context):
        previous, current = context.unbind(dim=1)
        return self.context(torch.cat((current, DELTA_SCALE * (current - previous)), dim=-1))

    def forward(self, noise, time_features, condition):
        return self.endpoint(self.noise_time(torch.cat((noise, time_features), dim=-1)) + condition)

    def clock(self, tau):
        angles = tau[..., None] * self.frequency
        return torch.cat((angles.sin(), angles.cos()), dim=-1)

    def sample(self, context, noise, steps, clocks):
        condition = self.condition(context)
        displacement = noise
        for i, clock in enumerate(clocks):
            endpoint = self(displacement, clock.expand(len(displacement), -1), condition)
            displacement = displacement + (endpoint.float() - displacement) / (steps - i)
        return context[:, -1] + displacement / DELTA_SCALE


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def checkpoint(arm, seed, width, updates):
    return CHECKPOINTS / f"gate12-{arm}-seed{seed}-w{width}-u{updates}.pt"


def resume_or_new(args, encoder, model, optimizer, randomness):
    if not args.resume:
        return 0, 0
    saved = load_checkpoint(args.resume)
    assert saved["seed"] == args.seed and saved["arm"] == args.arm and saved["width"] == args.width
    encoder.load_state_dict(saved["encoder"])
    model.load_state_dict(saved["flow"])
    optimizer.load_state_dict(saved["optimizer"])
    for name, rng in randomness.items():
        if isinstance(rng, np.random.Generator):
            rng.bit_generator.state = saved["randomness"][name]
        else:
            rng.set_state(saved["randomness"][name])
    return saved["updates"], saved["switched"]


def train(args, device):
    started = monotonic()
    output = checkpoint(args.arm, args.seed, args.width, args.updates)
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(args.seed)
    encoder = Encoder(args.width).to(device)
    model = Flow().to(device)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *model.parameters()], lr=1e-3, fused=device.type == "cuda")
    paths = sim(16000, TRAIN_FRAMES, np.random.default_rng(args.seed))
    randomness = {
        "data": np.random.default_rng(args.seed + 6000),
        "switch": np.random.default_rng(args.seed + 7000),
        "sample": generator(device, args.seed + 8000),
        "flow": generator(device, args.seed + 9000),
    }
    start, switched = resume_or_new(args, encoder, model, optimizer, randomness)
    assert start < args.updates <= args.schedule
    clocks = model.clock(torch.arange(TRAIN_K, device=device) / TRAIN_K)
    for i in range(start, args.updates):
        optimizer.param_groups[0]["lr"] = 1e-5 + 1e-3 * (1 - i / args.schedule)
        rows = randomness["data"].integers(0, len(paths), BATCH)
        offsets = randomness["data"].integers(0, TRAIN_FRAMES - 3, BATCH)
        frames = torch.as_tensor(windows(paths[rows], offsets, 4), device=device)
        replace_context = args.arm == "s3" and randomness["switch"].random() < 0.5
        if device.type == "cuda":
            encoder_amp = torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            encoder_amp = torch.autocast("cpu", enabled=False)
        with encoder_amp:
            latents = encoder.encode(frames)
        regularizer = varreg(latents)
        context = latents[:, 1:3]
        if replace_context:
            with torch.no_grad():
                noise = torch.randn((BATCH, D), device=device, generator=randomness["sample"])
                latest = model.sample(latents[:, :2], noise, TRAIN_K, clocks)
            context = torch.stack((latents[:, 1], latest), dim=1)
            switched += 1
        target = DELTA_SCALE * (latents[:, 3] - context[:, -1]).detach()
        tau = torch.rand(BATCH, device=device, generator=randomness["flow"])
        tau[:BATCH // 2] = tau[:BATCH // 2].square()
        noise = torch.randn(target.shape, device=device, generator=randomness["flow"])
        interpolated = torch.lerp(noise, target, tau[:, None])
        prediction = model(interpolated, model.clock(tau), model.condition(context))
        flow_loss = ((prediction - target).square() * (0.1 + 0.9 * tau[:, None])).mean()
        loss = flow_loss + regularizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if (i + 1) % 500 == 0 or i + 1 == args.updates:
            assert torch.isfinite(loss)
            emit("train_progress", args.seed, arm=args.arm, updates=i + 1,
                 flow=flow_loss.item(), varreg=regularizer.item(), seconds=monotonic() - started)

    saved = dict(seed=args.seed, arm=args.arm, width=args.width, updates=args.updates,
                 switched=switched, encoder=encoder.state_dict(), flow=model.state_dict(),
                 optimizer=optimizer.state_dict(), schedule=args.schedule,
                 randomness={name: rng.bit_generator.state if isinstance(rng, np.random.Generator)
                             else rng.get_state() for name, rng in randomness.items()})
    save_checkpoint(output, lambda file: torch.save(saved, file))
    emit("trained", args.seed, arm=args.arm, checkpoint=output.name,
         switched=switched, seconds=monotonic() - started)


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(D // NB))
        self.register_buffer("scale", torch.ones(D // NB))
        self.linear = nn.Linear(D // NB, 2)
        self.residual = nn.Sequential(
            nn.Linear(D // NB, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 2),
        )

    def forward(self, latent):
        x = (latent.reshape(*latent.shape[:-1], NB, D // NB) - self.center) / self.scale
        return 0.5 + self.linear(x) + self.residual(x)


@torch.no_grad()
def clean_latents(encoder, position, device):
    data = torch.as_tensor(position.reshape(-1, NB, 2), device=device)
    return torch.cat([encoder.encode(chunk) for chunk in data.split(1024)]), data


def run_probe(args, device):
    started = monotonic()
    output = checkpoint(args.arm, args.seed, args.width, args.updates)
    saved = load_checkpoint(output)
    torch.manual_seed(args.seed + 10000)
    encoder = Encoder(saved["width"]).to(device).eval()
    encoder.load_state_dict(saved["encoder"])
    training = sim(8192, TRAIN_FRAMES, np.random.default_rng(args.seed + 11000))[:, ::2]
    test = sim(2048, TRAIN_FRAMES, np.random.default_rng(args.seed + 12000))[:, ::2]
    z, y = clean_latents(encoder, training, device)
    held_z, held_y = clean_latents(encoder, test, device)
    probe = Probe().to(device)
    flat = z.reshape(-1, D // NB)
    probe.center.copy_(flat.mean(0))
    probe.scale.copy_(flat.std(0).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(probe.parameters(), lr=2e-3, fused=device.type == "cuda")
    rng = generator(device, args.seed + 13000)
    for i in range(args.probe_updates):
        ids = torch.randint(len(z), (512,), device=device, generator=rng)
        optimizer.param_groups[0]["lr"] = 1e-5 + 1e-3 * (1 + math.cos(math.pi * i / args.probe_updates))
        loss = F.mse_loss(probe(z[ids]), y[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = torch.cat([probe(chunk) for chunk in held_z.split(2048)])
        coordinate_mse = (pred - held_y).double().square().mean((0, 1))
    rmse = coordinate_mse.mean().sqrt().item()
    summary = dict(rmse=rmse, axis_rmse=coordinate_mse.sqrt().tolist(),
                   ball_rmse=coordinate_mse.sum().sqrt().item(), passed=rmse <= GATE,
                   test_positions=len(held_y) * NB, probe_updates=args.probe_updates)
    saved.update(probe=probe.state_dict(), gate=summary)
    save_checkpoint(output, lambda file: torch.save(saved, file))
    emit("probe", args.seed, arm=args.arm, checkpoint=output.name,
         seconds=monotonic() - started, **summary)


def simulator_continuations(position, drift, speed, seed):
    rng = np.random.default_rng(seed + 14000)
    position = np.repeat(position[:, None], MEMBERS, axis=1).astype(np.float64)
    angles = np.arctan2(drift[..., 1], drift[..., 0])[:, None]
    angle = np.repeat(angles, MEMBERS, axis=1)
    for _ in range(HORIZON):
        kick = rng.random(angle.shape) < Q
        angle = np.where(kick, rng.uniform(0, 2 * np.pi, angle.shape), angle)
        position += np.stack((np.cos(angle), np.sin(angle)), -1) * speed[:, None, :, None]
        for axis in range(2):
            hit = (position[..., axis] < LOW) | (position[..., axis] > HIGH)
            position[..., axis] = position[..., axis].clip(LOW, HIGH)
            angle = np.where(hit, np.pi - angle if axis == 0 else -angle, angle)
    return torch.from_numpy(position.astype(np.float32))


def speed_summary(speed, true_mean):
    return dict(slow=int((speed < CUTOFF).sum()), count=speed.numel(),
                tail=(speed < CUTOFF).double().mean().item(),
                speed=speed.double().mean().item(),
                deficit_pct=100 * (1 - speed.double().mean().item() / true_mean))


@torch.inference_mode()
def evaluate(args, device):
    started = monotonic()
    saved = load_checkpoint(checkpoint(args.arm, args.seed, args.width, args.updates))
    if "gate" not in saved or not saved["gate"]["passed"] or saved["gate"]["rmse"] > GATE:
        raise RuntimeError("A passing held-out position probe is required for rollout evaluation.")
    check_crps()
    encoder = Encoder(saved["width"]).to(device).eval()
    model = Flow().to(device).eval()
    probe = Probe().to(device).eval()
    encoder.load_state_dict(saved["encoder"])
    model.load_state_dict(saved["flow"])
    probe.load_state_dict(saved["probe"])

    rng = np.random.default_rng(args.seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZON, rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.as_tensor(windows(paths, offsets, HORIZON + 2), device=device)
    traced, drift, hidden_speed = oracle_trace(
        CASES, TRAIN_FRAMES + HORIZON, np.random.default_rng(args.seed + 3000))
    assert np.array_equal(paths, traced)
    oracle = simulator_continuations(truth[:, 1].cpu().numpy(),
                                     drift[np.arange(CASES), offsets + 1], hidden_speed, args.seed)
    oracle_crps = crps(oracle, truth[:, -1].cpu()).item()
    assert oracle_crps >= 0
    true_speed = truth.diff(dim=1).norm(dim=-1)
    incoming = true_speed[:, 0]
    interior = ((incoming >= CUTOFF) & (incoming <= MAX_TRUE_SPEED)
                & (clearance(truth[:, 1]) > MAX_TRUE_SPEED + WALL_EPS))
    true_mean = true_speed[:, -1].double().mean().item()
    true_inflow = int((true_speed[:, 1][interior] < CUTOFF).sum())
    assert interior.any() and true_inflow == 0

    clean_latent, _ = clean_latents(encoder, truth, device)
    clean_latent = clean_latent.reshape(CASES, HORIZON + 2, D)
    clean_decoded = probe(clean_latent[:, [1, 2, -2, -1]])
    clean_step = (clean_decoded[:, 1] - clean_decoded[:, 0]).norm(dim=-1)
    clean_final = (clean_decoded[:, -1] - clean_decoded[:, -2]).norm(dim=-1)
    clean_inflow = int((clean_step[interior] < CUTOFF).sum())

    context = clean_latent[:, :2].repeat_interleave(MEMBERS, dim=0)
    interior_members = interior.repeat_interleave(MEMBERS, dim=0)
    noise_rng = generator(device, args.seed + 5000)
    clocks = model.clock(torch.arange(args.k, device=device) / args.k)
    for h in range(1, HORIZON + 1):
        noise = torch.randn((len(context), D), device=device, generator=noise_rng)
        nxt = model.sample(context, noise, args.k, clocks)
        if h in (1, HORIZON):
            end = probe(nxt)
            previous = probe(context[:, -1])
            speed = (end - previous).norm(dim=-1)
            if h == 1:
                inflow = int((speed[interior_members] < CUTOFF).sum())
        context = torch.stack((context[:, -1], nxt), dim=1)
    assert torch.isfinite(end).all() and torch.isfinite(speed).all()
    assert int(interior_members.sum()) == MEMBERS * int(interior.sum())
    position = end.reshape(CASES, MEMBERS, NB, 2).cpu()
    score = crps(position, truth[:, -1].cpu()).item()
    latent_outside = (nxt.reshape(-1, NB, D // NB).abs() > 3).any(dim=-1).double().mean().item()
    position_outside = ((end < LOW) | (end > HIGH)).any(dim=-1).double().mean().item()
    emit("evaluated", args.seed, arm=args.arm, k=args.k, updates=args.updates, width=args.width,
         model=speed_summary(speed, true_mean), clean=speed_summary(clean_final, true_mean),
         truth=speed_summary(true_speed[:, -1], true_mean), crps=score, oracle_crps=oracle_crps,
         latent_outside=latent_outside, position_outside=position_outside,
         inflow=inflow, inflow_n=int(interior_members.sum()), clean_inflow=clean_inflow,
         true_inflow=true_inflow, true_inflow_n=int(interior.sum()), seconds=monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "probe", "evaluate"))
    parser.add_argument("--arm", required=True, choices=("flow", "s3"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--schedule", type=int, default=10000)
    parser.add_argument("--resume")
    parser.add_argument("--probe-updates", type=int, default=8000)
    parser.add_argument("--k", type=int, choices=(3, 64))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (args.action == "evaluate") != (args.k is not None):
        parser.error("--k is required for evaluate and only valid for evaluate")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if args.action == "train":
        train(args, device)
    elif args.action == "probe":
        run_probe(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
