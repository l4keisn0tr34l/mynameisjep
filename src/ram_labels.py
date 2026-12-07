"""AtariARI position bytes and a CPU audit against DIAMOND RGB centroids."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np


# Bytes are in (x, y) order. AtariARI has no Breakout paddle y byte.
POSITION_BYTES = {
    "Pong": {"ball": (49, 54), "left_paddle": (45, 50), "right_paddle": (46, 51)},
    "Breakout": {"ball": (99, 101), "paddle": (72,)},
    "Boxing": {"white_player": (32, 34), "black_player": (33, 35)},
}


def ram_positions(game, ram):
    """Extract unsigned object position bytes from one or more ALE RAM snapshots."""
    ram = np.asarray(ram)
    if ram.shape[-1:] != (128,) or ram.dtype != np.uint8:
        raise ValueError("Expected ALE uint8 RAM with shape (..., 128)")
    return {name: ram[..., list(indices)] for name, indices in POSITION_BYTES[game].items()}


def _centroid(strength, crop, threshold, ball=False):
    import cv2

    x0, y0, x1, y1 = crop
    weights = strength[y0:y1, x0:x1]
    mask = weights >= threshold
    if ball:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        # A ball is a tiny blob. Reject ambiguous or large colour components.
        candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] <= 6]
        if len(candidates) != 1:
            return np.full(2, np.nan)
        mask = labels == candidates[0]
    y, x = np.nonzero(mask)
    if not x.size:
        return np.full(2, np.nan)
    mass = weights[y, x]
    return np.array([np.average(x, weights=mass) + x0, np.average(y, weights=mass) + y0])


def colour_centroids(game, frame):
    """Return RGB-only (x, y) centroids in a 64×64 uint8 frame, or NaNs."""
    if frame.shape != (64, 64, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected a 64×64 uint8 RGB frame")
    r, g, b = frame.astype(np.int16).transpose(2, 0, 1)
    if game == "Pong":
        return {
            "ball": _centroid(55 + b - g, (0, 11, 64, 59), 7, ball=True),
            "left_paddle": _centroid(np.where(r - g > 73, r - 144, 0), (5, 10, 9, 60), 8),
            "right_paddle": _centroid(g - r, (55, 10, 59, 60), 5),
        }
    if game == "Breakout":
        red = r - g - 3 * np.abs(g - b)
        return {
            "ball": _centroid(red, (2, 20, 62, 57), 9, ball=True),
            "paddle": _centroid(red, (2, 58, 62, 60), 10),
        }
    if game == "Boxing":
        return {
            "white_player": _centroid(b - 66, (10, 9, 54, 57), 12),
            "black_player": _centroid(66 - b, (10, 9, 54, 57), 8),
        }
    raise KeyError(game)


def fit_affine(ram_xy, image_xy):
    """Fit image_xy = ram_xy @ slopes + offset on rows with finite centroids."""
    visible = np.isfinite(image_xy).all(axis=1)
    x, y = ram_xy[visible].astype(float), image_xy[visible]
    if len(x) < x.shape[1] + 1:
        raise ValueError("Too few visible frames for affine calibration")
    center = x.mean(axis=0)
    slopes = np.linalg.lstsq(x - center, y - y.mean(axis=0), rcond=None)[0]
    return slopes, y.mean(axis=0) - center @ slopes


def _collect(game, make_env, seeds, steps):
    import cv2

    data = {name: ([], [], []) for name in POSITION_BYTES[game]}
    # Check every rendered frame up to the first life boundary or reset.
    with make_env(game) as env:
        for seed in seeds:
            env.reset(seed=seed)
            policy = np.random.default_rng(seed + 10_000)
            for _ in range(steps):
                frame, _, terminated, truncated, info = env.step(int(policy.integers(env.action_space.n)))
                if terminated or truncated or info["life_loss"]:
                    break
                ram = env.ale.getRAM()
                if not np.any(ram != ram[0]):
                    raise RuntimeError("ALE returned uniform RAM. Use DIAMOND's NumPy 1.26.0 pin.")
                positions = ram_positions(game, ram)
                pooled = colour_centroids(game, frame)
                raw = env.ale.getScreenRGB()
                last = colour_centroids(game, cv2.resize(raw, (64, 64), interpolation=cv2.INTER_AREA))
                for name, (byte_rows, pooled_rows, last_rows) in data.items():
                    byte_rows.append(positions[name])
                    pooled_rows.append(pooled[name])
                    last_rows.append(last[name])
    return {name: tuple(map(np.asarray, rows)) for name, rows in data.items()}


def _score(fit, heldout, ram_indicator):
    train_ram, train_xy = fit
    ram, xy = heldout
    slopes, offset = fit_affine(train_ram, train_xy)
    visible = np.isfinite(xy).all(axis=1)
    if not visible.any():
        raise ValueError("No visible held-out centroids")
    residuals = np.linalg.norm(ram[visible] @ slopes + offset - xy[visible], axis=1)
    median, p90 = np.quantile(residuals, (0.5, 0.9)).tolist()
    result = {
        "fit_visible": int(np.isfinite(train_xy).all(axis=1).sum()),
        "heldout_visible": int(visible.sum()),
        "median_px": median,
        "p90_px": p90,
        "passes_e1": median <= 0.5 and p90 <= 1.0,
        "slopes": slopes.tolist(),
        "offset": offset.tolist(),
    }
    if ram_indicator is not None:
        result["visible_with_nonzero_ram_y"] = int((visible & ram_indicator).sum())
        result["visible_with_zero_ram_y"] = int((visible & ~ram_indicator).sum())
    return result


def selftest(diamond, episodes, steps):
    """Run independent calibration and held-out seeds against the installed ROMs."""
    import ale_py
    from ale_py import roms
    import cv2
    import gymnasium as gym

    if ale_py.__version__ != "0.9.0":
        raise RuntimeError(f"E1 requires ALE 0.9.0, found {ale_py.__version__}")
    source = diamond / "src/envs/atari_preprocessing.py"
    if not source.is_file():
        raise FileNotFoundError(f"DIAMOND Atari wrapper not found at {source}. Set --diamond.")
    spec = spec_from_file_location("diamond_atari_preprocessing", source)
    wrapper = module_from_spec(spec)
    spec.loader.exec_module(wrapper)

    def make_env(game):
        inner = gym.make(f"{game}NoFrameskip-v4", full_action_space=False, frameskip=1,
                         render_mode="rgb_array", repeat_action_probability=0.0)
        return wrapper.AtariPreprocessing(inner, noop_max=30, frame_skip=4, screen_size=64)

    fit_seeds = range(36, 36 + episodes)
    heldout_start = max(84, fit_seeds.stop)
    heldout_seeds = range(heldout_start, heldout_start + episodes)
    summary = {"ale_py": ale_py.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
               "gymnasium": gym.__version__, "fit_seeds": list(fit_seeds),
               "heldout_seeds": list(heldout_seeds), "max_steps_per_seed": steps,
               "wrapper_sha256": sha256(source.read_bytes()).hexdigest(), "games": {}}
    for game in POSITION_BYTES:
        fit = _collect(game, make_env, fit_seeds, steps)
        heldout = _collect(game, make_env, heldout_seeds, steps)
        rom = Path(roms.get_rom_path(game.lower()))
        objects = {}
        for name, (ram, pooled, last) in heldout.items():
            train_ram, train_pooled, train_last = fit[name]
            ram_indicator = ram[:, 1] != 0 if name == "ball" else None
            objects[name] = {
                "ram_range": np.stack((ram.min(axis=0), ram.max(axis=0)), axis=-1).tolist(),
                "nonzero_ram_y": int(ram_indicator.sum()) if ram_indicator is not None else None,
                "pooled": _score((train_ram, train_pooled), (ram, pooled), ram_indicator),
                "last_frame": _score((train_ram, train_last), (ram, last), ram_indicator),
            }
            if ram_indicator is not None:
                # This conditions on a RAM heuristic as a timing diagnostic only.
                train_nonzero = train_ram[:, 1] != 0
                objects[name]["pooled_nonzero_ram_y"] = _score(
                    (train_ram[train_nonzero], train_pooled[train_nonzero]),
                    (ram[ram_indicator], pooled[ram_indicator]), None,
                )
        summary["games"][game] = {"rom": str(rom), "rom_sha256": sha256(rom.read_bytes()).hexdigest(),
                                  "fit_frames": len(train_ram), "heldout_frames": len(ram), "objects": objects}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.add_argument("--diamond", type=Path, default=Path.home() / "ext_repos/foundations/diamond")
    parser.add_argument("--episodes", type=int, default=16, help="independent resets per split")
    parser.add_argument("--steps", type=int, default=512, help="maximum decisions per reset")
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1:
        parser.error("--episodes and --steps must be positive")
    print(json.dumps(selftest(args.diamond, args.episodes, args.steps), indent=2, allow_nan=False))
