"""CPU pilot for scoring noisy, partially observed bouncing-ball forecast paths."""
import argparse
from itertools import combinations, product
import json
import time

import numpy as np

from testbed import sim


HORIZONS = np.array([8, 16, 32])
FREQUENCIES = np.array([
    [frequency * component for component in direction]
    for frequency in (14, 27, 40)
    for direction in (
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
        (0, 1, 1), (0, 1, -1),
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
    )
])
GRID = np.array(list(product(np.linspace(-0.05, 0.05, 7), repeat=3)))
PAIRS = tuple(combinations(range(len(HORIZONS)), 2))


def sample_split(n, rng):
    positions = sim(n, int(HORIZONS[-1]) + 2, rng)
    positions = positions.transpose(0, 2, 3, 1).reshape(-1, positions.shape[1])
    prefix = positions[:, :2].astype(float)
    increments = (positions[:, HORIZONS + 1] - positions[:, HORIZONS]).astype(float)
    prefix_noise = rng.normal(size=prefix.shape)
    # Each selected increment uses two distinct frames, giving noise variance 2 sigma^2.
    target_noise = np.sqrt(2) * rng.normal(size=(2, *increments.shape))
    return prefix, increments, prefix_noise, target_noise


def context_groups(prefix):
    side = np.digitize(prefix[:, 1], [0.33, 0.67])
    group = 2 * side + (prefix[:, 1] > prefix[:, 0])
    return [group == index for index in range(6)]


def characteristic(values, frequencies):
    return np.exp(1j * (values @ frequencies.T))


def on_simplex(values):
    ordered = np.sort(values, axis=1)[:, ::-1]
    totals = np.cumsum(ordered, axis=1) - 1
    counts = np.arange(1, values.shape[1] + 1)
    last = (ordered > totals / counts).sum(axis=1) - 1
    offsets = totals[np.arange(len(last)), last] / (last + 1)
    return np.maximum(values - offsets[:, None], 0)


def fit_grid(features, targets, iterations=600):
    # The objective is a convex least squares problem on the probability simplex.
    design = np.concatenate((features.real, features.imag), axis=1)
    target = np.concatenate((targets.real, targets.imag), axis=1)
    step = 1.0 / np.linalg.norm(design, ord=2) ** 2
    probabilities = np.full((len(target), len(GRID)), 1.0 / len(GRID))
    extrapolated = probabilities
    momentum = 1.0
    for _ in range(iterations):
        gradient = (extrapolated @ design - target) @ design.T
        update = on_simplex(extrapolated - step * gradient)
        next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        extrapolated = update + (momentum - 1) / next_momentum * (update - probabilities)
        probabilities, momentum = update, next_momentum
    assert np.allclose(probabilities.sum(axis=1), 1)
    return probabilities


def fit_measurement_likelihood(targets, groups, variance):
    """Fit the same grid weights using an isotropic Gaussian observation likelihood."""
    result = []
    grid_norm = (GRID**2).sum(axis=1)
    for group in groups:
        observed = targets[group]
        distance = (observed**2).sum(axis=1)[:, None] + grid_norm - 2 * observed @ GRID.T
        # Row-wise rescaling leaves the mixture responsibilities unchanged.
        kernel = np.exp(-(distance - distance.min(axis=1, keepdims=True)) / (2 * variance))
        weights = np.full(len(GRID), 1 / len(GRID))
        for _ in range(400):
            weights *= kernel.T @ (1 / (kernel @ weights)) / len(observed)
        result.append(weights)
    return np.stack(result)


def grid_moments(probabilities):
    means = probabilities @ GRID
    second = np.einsum("bg,gi,gj->bij", probabilities, GRID, GRID)
    return means, second - means[:, :, None] * means[:, None, :]


def covariance_groups(values, groups, means):
    return np.stack([
        (values[group] - mean).T @ (values[group] - mean) / group.sum()
        for group, mean in zip(groups, means)
    ])


def diagnose(phi, means, covariances, reference, clean, groups, joint):
    counts = np.array([group.sum() for group in groups])
    ref_means = np.stack([clean[group].mean(axis=0) for group in groups])
    ref_cov = covariance_groups(clean, groups, ref_means)
    gap = np.abs(phi[:, joint] - reference[:, joint]) ** 2
    cov_gap = np.stack([(covariances - ref_cov)[:, i, j] for i, j in PAIRS], axis=1)
    motion_mse = np.stack([
        ((clean[group] - mean) ** 2).mean(axis=0)
        for group, mean in zip(groups, means)
    ])
    return {
        "joint_cf_error": float(np.average(gap.mean(axis=1), weights=counts)),
        "cross_cov_rmse": float(np.sqrt(np.average((cov_gap**2).mean(axis=1), weights=counts))),
        "mean_motion_rmse": np.sqrt(np.average(motion_mse, axis=0, weights=counts)).tolist(),
    }


def evaluate(calibration, train, test, sigma, measurement_likelihood=False):
    _, calibration_values, _, calibration_noise = calibration
    replicate_a, replicate_b = calibration_values + sigma * calibration_noise
    paired_difference = replicate_a - replicate_b
    attenuation = np.sqrt(np.maximum(characteristic(paired_difference, FREQUENCIES).real.mean(axis=0), 0))
    retained = attenuation >= 0.25
    frequencies = FREQUENCIES[retained]
    rho = attenuation[retained]
    joint = np.count_nonzero(frequencies, axis=1) > 1
    if not joint.any():
        raise ValueError("No joint contrast frequencies survived calibration at this noise scale")

    prefix, increments, prefix_noise, target_noise = train
    train_groups = context_groups(prefix + sigma * prefix_noise)
    targets = increments + sigma * target_noise[0]
    empirical = characteristic(targets, frequencies)
    moments = np.stack([empirical[group].mean(axis=0) for group in train_groups])
    features = characteristic(GRID, frequencies)

    prefix, clean, prefix_noise, _ = test
    test_groups = context_groups(prefix + sigma * prefix_noise)
    truth = characteristic(clean, frequencies)
    reference = np.stack([truth[group].mean(axis=0) for group in test_groups])

    results = {}
    for name, design, labels in (
        ("uncorrected", features, moments),
        ("forward", rho * features, moments),
        ("inverse", features, moments / rho),
    ):
        probabilities = fit_grid(design, labels)
        means, covariances = grid_moments(probabilities)
        phi = probabilities @ features
        results[name] = diagnose(phi, means, covariances, reference, clean, test_groups, joint)
        if name == "forward":
            independent_phi = np.ones_like(phi)
            for axis in range(len(HORIZONS)):
                marginal_features = characteristic(GRID[:, [axis]], frequencies[:, [axis]])
                independent_phi *= probabilities @ marginal_features
            assert np.allclose(independent_phi[:, ~joint], phi[:, ~joint])
            independent_cov = covariances * np.eye(len(HORIZONS))
            results["independent_marginals"] = diagnose(
                independent_phi, means, independent_cov, reference, clean, test_groups, joint
            )

    means = np.stack([targets[group].mean(axis=0) for group in train_groups])
    noise_cov = paired_difference.T @ paired_difference / (2 * len(paired_difference))
    corrected = covariance_groups(targets, train_groups, means) - noise_cov
    eigenvalues, eigenvectors = np.linalg.eigh(corrected)
    covariances = (eigenvectors * np.maximum(eigenvalues, 0)[:, None, :]) @ eigenvectors.transpose(0, 2, 1)
    variance = np.einsum("ki,bij,kj->bk", frequencies, covariances, frequencies)
    phi = np.exp(1j * (means @ frequencies.T) - 0.5 * variance)
    results["calibrated_gaussian"] = diagnose(phi, means, covariances, reference, clean, test_groups, joint)

    if measurement_likelihood and sigma > 0:
        probabilities = fit_measurement_likelihood(targets, train_groups, np.trace(noise_cov) / len(HORIZONS))
        means, covariances = grid_moments(probabilities)
        results["measurement_likelihood"] = diagnose(
            probabilities @ features, means, covariances, reference, clean, test_groups, joint
        )

    if sigma == 0:
        assert retained.all() and np.all(rho == 1)
        assert results["uncorrected"] == results["forward"] == results["inverse"]
    motion_rms = float(np.sqrt((clean**2).mean()))
    return {
        "sigma": sigma,
        "step_motion_rms": motion_rms,
        "sigma_over_step_motion_rms": sigma / motion_rms,
        "frequencies_retained": int(retained.sum()),
        "joint_frequencies_retained": int(joint.sum()),
        "methods": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append", help="Repeat to run multiple seeds")
    parser.add_argument("--sigma", type=float, action="append", help="Repeat to set noise levels")
    parser.add_argument("--measurement-likelihood", action="store_true",
                        help="Also fit the Gaussian measurement likelihood at positive noise levels")
    args = parser.parse_args()
    seeds = args.seed if args.seed is not None else [0, 1, 2]
    sigmas = args.sigma if args.sigma is not None else [0, 0.00625, 0.025, 0.05]
    if any(not np.isfinite(sigma) or sigma < 0 for sigma in sigmas):
        parser.error("--sigma must be finite and nonnegative")

    started = time.monotonic()
    cases = []
    for seed in seeds:
        rngs = [np.random.default_rng(split) for split in np.random.SeedSequence(seed).spawn(3)]
        splits = [sample_split(n, rng) for n, rng in zip((4000, 6000, 6000), rngs)]
        for sigma in sigmas:
            cases.append({"seed": seed, **evaluate(*splits, sigma, args.measurement_likelihood)})
    print(json.dumps({"horizons": HORIZONS.tolist(), "cases": cases, "secs": time.monotonic() - started}))


if __name__ == "__main__":
    main()
