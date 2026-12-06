"""Brief 13b: frozen-encoder, prior-free latent energy-score fine-tuning."""

import argparse
from time import monotonic

import numpy as np
import torch

from codex_gate12 import (
    BATCH, CASES, CHECKPOINTS, D, DELTA_SCALE, GATE, HIGH, HORIZON, LOW, MEMBERS,
    NB, TRAIN_FRAMES, Encoder, Flow, Probe, check_crps, checkpoint, clean_latents,
    crps, emit, generator, load_checkpoint, save_checkpoint, sim, windows,
)


ARMS = ("fl", "es", "es-self")
TRAIN_STEPS = (2, 3, 4, 8)
UPDATES = 3000
HORIZONS = (8, 16, 24)


def fine_checkpoint(arm, seed):
    return CHECKPOINTS / f"gate13b-{arm}-seed{seed}-u{UPDATES}.pt"


def load_baseline(seed):
    saved = load_checkpoint(checkpoint("flow", seed, 8, 10000))
    assert (saved["arm"], saved["seed"], saved["width"], saved["updates"]) == ("flow", seed, 8, 10000)
    assert saved["gate"]["passed"] and saved["gate"]["rmse"] <= GATE
    return saved


def load_frozen_encoder(base, device):
    encoder = Encoder(base["width"]).to(device).eval().requires_grad_(False)
    encoder.load_state_dict(base["encoder"])
    return encoder


def assert_frozen(saved, baseline):
    actual, expected = saved["encoder"], baseline["encoder"]
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[name], expected[name]) for name in expected)


def energy_score(samples, truth):
    distance_to_target = (samples - truth).norm(dim=-1).mean()
    distance_between_draws = (samples[0] - samples[1]).norm(dim=-1).mean()
    return distance_to_target - 0.5 * distance_between_draws


def train(seed, arm, device):
    started = monotonic()
    base = load_baseline(seed)
    encoder = load_frozen_encoder(base, device)
    model = Flow().to(device)
    model.load_state_dict(base["flow"])
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-4, fused=device.type == "cuda")
    paths = sim(16000, TRAIN_FRAMES, np.random.default_rng(seed))
    data_rng = np.random.default_rng(seed + 16000)
    depth_rng = np.random.default_rng(seed + 17000)
    flow_rng = generator(device, seed + 18000)
    draw_rng = generator(device, seed + 19000)
    self_rng = generator(device, seed + 20000)
    output = fine_checkpoint(arm, seed)
    start = 0
    if output.exists():
        saved = load_checkpoint(output)
        assert (saved["seed"], saved["arm"], saved["schedule"]) == (seed, arm, UPDATES)
        assert_frozen(saved, base)
        start = saved["updates"]
        if start == UPDATES:
            emit("already_trained", seed, arm=arm, checkpoint=output.name)
            return
        model.load_state_dict(saved["flow"])
        optimizer.load_state_dict(saved["optimizer"])
        data_rng.bit_generator.state, depth_rng.bit_generator.state = saved["numpy_rngs"]
        flow_rng.set_state(saved["flow_rng"])
        draw_rng.set_state(saved["draw_rng"])
        self_rng.set_state(saved["self_rng"])

    clocks = {k: model.clock(torch.arange(k, device=device) / k) for k in TRAIN_STEPS}
    zero = torch.zeros((), device=device)
    for i in range(start, UPDATES):
        optimizer.param_groups[0]["lr"] = 1e-5 + 3e-4 * (1 - i / UPDATES)
        rows = data_rng.integers(0, len(paths), BATCH)
        offsets = data_rng.integers(0, TRAIN_FRAMES - 3, BATCH)
        positions = torch.from_numpy(windows(paths[rows], offsets, 4)).to(device)
        with torch.no_grad():
            z = encoder.encode(positions)
        context = z[:, :2]
        target = DELTA_SCALE * (z[:, 2] - context[:, -1])
        tau = torch.rand(BATCH, device=device, generator=flow_rng)
        tau[:BATCH // 2] = tau[:BATCH // 2].square()
        noise = torch.randn(target.shape, device=device, generator=flow_rng)
        prediction = model(torch.lerp(noise, target, tau[:, None]), model.clock(tau),
                           model.condition(context))
        flow_loss = ((prediction - target).square() * (0.1 + 0.9 * tau[:, None])).mean()

        es = self_es = zero
        if arm != "fl":
            k = int(depth_rng.choice(TRAIN_STEPS))
            noise = torch.randn((2 * BATCH, D), device=device, generator=draw_rng)
            draws = model.sample(context.repeat(2, 1, 1), noise, k, clocks[k])
            es = energy_score(draws.reshape(2, BATCH, D), z[:, 2])
            if arm == "es-self":
                self_context = torch.stack((context[:, -1].repeat(2, 1), draws), dim=1).detach()
                noise = torch.randn((2 * BATCH, D), device=device, generator=self_rng)
                next_draws = model.sample(self_context, noise, k, clocks[k])
                self_es = energy_score(next_draws.reshape(2, BATCH, D), z[:, 3])

        loss = flow_loss + es + self_es
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        updates = i + 1
        expired = monotonic() - started >= 510
        if updates % 500 == 0 or updates == UPDATES or expired:
            assert torch.isfinite(loss).item()
            state = dict(seed=seed, arm=arm, schedule=UPDATES, updates=updates,
                         encoder=base["encoder"], flow=model.state_dict(),
                         optimizer=optimizer.state_dict(),
                         numpy_rngs=(data_rng.bit_generator.state, depth_rng.bit_generator.state),
                         flow_rng=flow_rng.get_state(), draw_rng=draw_rng.get_state(),
                         self_rng=self_rng.get_state())
            save_checkpoint(output, lambda file: torch.save(state, file))
            emit("trained" if updates == UPDATES else "train_progress", seed,
                 arm=arm, updates=updates, flow=flow_loss.item(), es=es.item(),
                 self_es=self_es.item(), checkpoint=output.name, seconds=monotonic() - started)
        if expired:
            return


@torch.inference_mode()
def verify_probe(seed, device):
    base = load_baseline(seed)
    for arm in ARMS:
        saved = load_checkpoint(fine_checkpoint(arm, seed))
        assert saved["updates"] == UPDATES
        assert_frozen(saved, base)
    encoder = load_frozen_encoder(base, device)
    probe = Probe().to(device).eval()
    probe.load_state_dict(base["probe"])
    heldout = sim(2048, TRAIN_FRAMES, np.random.default_rng(seed + 12000))[:, ::2]
    held_z, held_y = clean_latents(encoder, heldout, device)
    decoded = torch.cat([probe(chunk) for chunk in held_z.split(2048)])
    rmse = (decoded - held_y).double().square().mean().sqrt().item()
    recorded = base["gate"]["rmse"]
    assert rmse <= GATE and abs(rmse - recorded) < 1e-6
    emit("probe", seed, rmse=rmse, recorded=recorded, passed=True,
         test_positions=len(held_y) * NB, encoder_identical=list(ARMS))


def nearest(query, bank):
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        matches = [torch.cdist(chunk, bank).min(dim=1) for chunk in query.split(512)]
    finally:
        torch.set_float32_matmul_precision(precision)
    return torch.cat([match.values for match in matches]), torch.cat([match.indices for match in matches])


def inversion_grid(encoder, device):
    axis = (torch.arange(401, dtype=torch.float64, device=device) / 400).float()
    xy = torch.cartesian_prod(axis, axis)
    bank = []
    for chunk in xy.split(1024):
        features = encoder.features(encoder.render(chunk)[:, None]).float()
        bank.append(3 * (features / 3).tanh())
    return xy, torch.cat(bank)


@torch.inference_mode()
def evaluate(seed, arm, k, device):
    started = monotonic()
    check_crps()
    base = load_baseline(seed)
    encoder = load_frozen_encoder(base, device)
    model = Flow().to(device).eval()
    saved = base if arm == "baseline" else load_checkpoint(fine_checkpoint(arm, seed))
    if arm != "baseline":
        assert (saved["seed"], saved["arm"], saved["updates"]) == (seed, arm, UPDATES)
        assert_frozen(saved, base)
    model.load_state_dict(saved["flow"])

    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + HORIZON, rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = windows(paths, offsets, HORIZON + 2)
    clean, _ = clean_latents(encoder, truth, device)
    clean = clean.reshape(CASES, HORIZON + 2, D)

    real_paths = sim(1000, TRAIN_FRAMES, np.random.default_rng(seed + 15000))
    real_bank, _ = clean_latents(encoder, real_paths, device)
    grid_xy, grid_z = inversion_grid(encoder, device)
    real_at_h = clean[:, [h + 1 for h in HORIZONS]].reshape(-1, D)
    reference = nearest(real_at_h, real_bank)[0].reshape(CASES, len(HORIZONS))
    reference = reference.double().mean(dim=0).tolist()
    ref_xy = grid_xy[nearest(real_at_h.reshape(-1, D // NB), grid_z)[1]]
    real_xy = torch.as_tensor(truth[:, [h + 1 for h in HORIZONS]], device=device)
    grid_rmse = (ref_xy.reshape_as(real_xy) - real_xy).double().square().mean().sqrt().item()
    assert grid_rmse < 0.001
    emit("reference", seed, arm=arm, k=k, grid_rmse=grid_rmse, real_nn=reference)

    context = clean[:, :2].repeat_interleave(MEMBERS, dim=0)
    rng = generator(device, seed + 5000)
    clocks = model.clock(torch.arange(k, device=device) / k)
    for h in range(1, HORIZON + 1):
        noise = torch.randn((len(context), D), device=device, generator=rng)
        nxt = model.sample(context, noise, k, clocks)
        context = torch.stack((context[:, -1], nxt), dim=1)
        if h == 1:
            draws = nxt.reshape(CASES, MEMBERS, NB, D // NB).cpu()
            target = clean[:, 2].reshape(CASES, NB, D // NB).cpu()
            emit("calibration", seed, arm=arm, k=k, h=h, crps=crps(draws, target).item())
        if h in HORIZONS:
            assert torch.isfinite(nxt).all().item()
            drift = nearest(nxt, real_bank)[0].double().mean().item()
            real = reference[HORIZONS.index(h)]
            decoded = grid_xy[nearest(nxt.reshape(-1, D // NB), grid_z)[1]]
            outside = ((decoded < LOW) | (decoded > HIGH)).any(dim=-1)
            emit("rollout", seed, arm=arm, k=k, h=h, rollout_nn=drift, real_nn=real,
                 ratio=drift / real, gt3=int((nxt > 3).sum()), abs_gt3=int((nxt.abs() > 3).sum()),
                 components=nxt.numel(), outside=int(outside.sum()), balls=outside.numel(),
                 seconds=monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "probe", "evaluate"))
    parser.add_argument("--seed", required=True, type=int, choices=(2, 3))
    parser.add_argument("--arm", choices=(*ARMS, "baseline"))
    parser.add_argument("--k", type=int, choices=(3, 64))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.action == "train" and (args.arm not in ARMS or args.k is not None):
        parser.error("train requires a fine-tuning arm and no --k")
    if args.action == "evaluate" and (args.arm is None or args.k is None):
        parser.error("evaluate requires --arm and --k")
    if args.action == "probe" and (args.k is not None or args.arm is not None):
        parser.error("probe takes --seed and checks all three arms")

    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if args.action == "train":
        train(args.seed, args.arm, device)
    elif args.action == "probe":
        verify_probe(args.seed, device)
    else:
        evaluate(args.seed, args.arm, args.k, device)


if __name__ == "__main__":
    main()
