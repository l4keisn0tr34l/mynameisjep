"""Brief 6 inference on the saved plain-flow checkpoints."""

import argparse
import math

import numpy as np
import torch

from codex_gate5 import CASES, MEMBERS, Flow, checkpoint, draws, emit, load_checkpoint
from codex_stoch import TRAIN_FRAMES, sim, windows
from codex_stoch_rollout import crps


HORIZONS = (1, 8, 16, 24)
SEEDS = (1, 2, 3)
BIN_LABELS = ("<.02", "[.02,.03)", "[.03,.04)", "[.04,.05]", ">.05")
CUTOFF = 0.02


def bin_drift(incoming, outgoing):
    cutoffs = incoming.new_tensor([CUTOFF, .03, .04, .05])
    # Include both physical support endpoints in the in-support bins.
    bins = torch.bucketize(incoming, cutoffs[:3], right=True) + (incoming > cutoffs[3])
    count = torch.bincount(bins, minlength=len(BIN_LABELS))
    delta = outgoing.double() - incoming
    total = torch.bincount(bins, weights=delta, minlength=len(BIN_LABELS))
    assert int(count.sum()) == incoming.numel()
    return count, total


def jedi_sample(model, context, noise, churn, generator):
    """DIAMOND's three-step Euler sampler with a flow x-prediction adapter."""
    high, low = 5.0 ** (1 / 7), 0.002 ** (1 / 7)
    sigmas = (5.0, ((high + low) / 2) ** 7, 0.002, 0.0)
    gamma = min(churn / 3, math.sqrt(2) - 1)
    condition = model.condition(context)
    x = noise
    for sigma, next_sigma in zip(sigmas, sigmas[1:]):
        sigma_hat = sigma * (1 + gamma)
        if gamma:
            epsilon = torch.randn(x.shape, dtype=x.dtype, generator=generator)
            x = x + math.sqrt(sigma_hat ** 2 - sigma ** 2) * epsilon
        # DIAMOND calls the denoiser at nominal sigma and steps from sigma_hat.
        # Flow trains on z = (target + sigma * epsilon) / (1 + sigma).
        tau = x.new_full((len(x),), 1 / (1 + sigma))
        endpoint = model(x / (1 + sigma), tau, condition)
        x = x + ((next_sigma - sigma_hat) / sigma_hat) * (x - endpoint)
    return x * model.scale


@torch.inference_mode()
def rollout(seed, steps, churn=None):
    saved = load_checkpoint(checkpoint(seed))
    assert (saved["gate1"]["seed"] if "gate1" in saved else saved["seed"]) == seed
    model = Flow(saved["model"]["scale"])
    model.load_state_dict(saved["model"])
    model.eval()

    horizon = HORIZONS[-1]
    rng = np.random.default_rng(seed + 3000)
    paths = sim(CASES, TRAIN_FRAMES + horizon, rng)
    offsets = rng.integers(0, TRAIN_FRAMES - 2, CASES)
    truth = torch.from_numpy(windows(paths, offsets, horizon + 2))
    true_speed = truth.diff(dim=1).norm(dim=-1).transpose(0, 1).flatten(1)
    context = truth[:, :2].repeat_interleave(MEMBERS, dim=0)
    noise_rng = torch.Generator().manual_seed(seed + 5000)
    churn_rng = torch.Generator().manual_seed(seed + 6000)
    speed = [(context[:, 1] - context[:, 0]).norm(dim=-1).flatten()]
    for _ in range(horizon):
        previous = context[:, 1]
        noise = torch.randn(previous.shape, generator=noise_rng)
        if churn is None:
            delta = draws(model, context, noise, steps)
        else:
            delta = torch.cat([jedi_sample(model, c, z, churn, churn_rng)
                               for c, z in zip(context.split(2048), noise.split(2048))])
        position = previous + delta
        speed.append((position - previous).norm(dim=-1).flatten())
        context = torch.stack((previous, position), dim=1)

    ensemble = position.reshape(CASES, MEMBERS, *position.shape[1:])
    final_speed = (ensemble - previous.reshape_as(ensemble)).norm(dim=-1)
    score = dict(speed=final_speed.mean(1).double().mean().item(),
                 true_speed=true_speed[-1].double().mean().item(),
                 crps=crps(ensemble, truth[:, -1]).item())
    return torch.stack(speed), true_speed, score


def accounting(speed, true_speed, measured, seed):
    counts, totals = map(torch.stack, zip(*(bin_drift(a, b) for a, b in zip(speed, speed[1:]))))
    reference = true_speed[-1].double().mean().item()
    shared_start = true_speed[0].double().mean().item()
    assert abs(speed[0].double().mean().item() - shared_start) < 1e-10
    predicted = shared_start + totals.sum().item() / speed.shape[1]
    measured_deficit = 100 * (1 - measured / reference)
    reconstructed_deficit = 100 * (1 - predicted / reference)
    emit("accounting", seed, measured=measured_deficit, reconstructed=reconstructed_deficit,
         closure_pp=abs(measured_deficit - reconstructed_deficit),
         simulator_drift_pp=100 * (reference - shared_start) / reference,
         start=shared_start, measured_speed=measured, reconstructed_speed=predicted,
         true_speed=reference)
    if abs(measured_deficit - reconstructed_deficit) > 1:
        raise SystemExit("Rule C: speed accounting missed the measured deficit by more than 1 pp.")
    return counts, totals


def distribution(speed):
    quantiles = speed.new_tensor([.01, .05, .25, .50, .75, .95, .99])
    return dict(n=speed.numel(), quantiles=torch.quantile(speed, quantiles).tolist(),
                below=int((speed < CUTOFF).sum()), mean=speed.double().mean().item(),
                mean_shortfall=(CUTOFF - speed.double()).clamp_min(0).mean().item())


def run_diagnostics():
    speed, true_speed, scores = zip(*(rollout(seed, 64) for seed in SEEDS))
    for seed, free, realized, score in zip(SEEDS, speed, true_speed, scores):
        accounting(free, realized, score["speed"], seed)

    free = torch.cat(speed, dim=1)
    realized = torch.cat(true_speed, dim=1)
    counts, totals = accounting(free, realized, np.mean([s["speed"] for s in scores]), "pooled")
    reference = realized[-1].double().mean().item()
    emit("drift", "pooled", bins=BIN_LABELS, counts=counts.tolist(), sums=totals.tolist(),
         weight_per_unit=-100 / (reference * free.shape[1]))
    for h in HORIZONS:
        emit("distribution", "pooled", h=h, rollout=distribution(free[h]), true=distribution(realized[h]))
    for seed, score in zip(SEEDS, scores):
        emit("h24", seed, steps=64, **score)


def check_jedi():
    class ConstantDenoiser:
        scale = torch.ones(2, 2)

        def condition(self, context):
            return None

        def __call__(self, x, tau, condition):
            calls.append(tau[0].item())
            return torch.full_like(x, 0.5)

    for churn in (0, 1):
        calls = []
        noise = torch.ones(2, 2, 2)
        result = jedi_sample(ConstantDenoiser(), None, noise, churn, torch.Generator().manual_seed(7))
        assert len(calls) == 3 and calls[0] < calls[1] < calls[2] < 1
        torch.testing.assert_close(result, torch.full_like(noise, 0.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jedi", action="store_true", help="run the Rule A K=3 comparison")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.jedi:
        check_jedi()
        for seed in SEEDS:
            for churn in (0, 1):
                _, _, score = rollout(seed, 3, churn)
                emit("h24", seed, steps=3, churn=churn, **score)
        return

    counts, totals = bin_drift(torch.tensor([.01, .02, .03, .04, .05, .06]), torch.zeros(6))
    assert counts.tolist() == [1, 1, 1, 2, 1]
    torch.testing.assert_close(totals, -torch.tensor([.01, .02, .03, .09, .06], dtype=torch.float64))
    run_diagnostics()


if __name__ == "__main__":
    main()
