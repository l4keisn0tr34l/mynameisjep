"""Frozen LeWM competence and JPEG sensitivity on the pinned PushT mirror."""

import argparse
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / "ext_repos/lewm_cache/gate21"
RESULT = ROOT / "results/gate21.json"
REVISION = "ef7966e5f19b8fb1368ac6dab77a6cdd57696153"
SOURCE = f"hf://datasets/fracapuano/lewm-pusht@{REVISION}/train.lance"
SOURCE_SHA256 = "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"
VERSION = 40
HORIZONS = (1, 2, 5, 8, 10, 15)
STRIDE = 5


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def write_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def update_result(**sections):
    saved = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    saved.update(sections)
    write_json(RESULT, saved)


def mirror():
    import lance

    return lance.dataset(SOURCE, version=VERSION)


def make_manifest(dataset):
    columns = ("episode_idx", "step_idx")
    table = dataset.to_table(columns=list(columns))
    episode, step = (table[name].to_numpy() for name in columns)
    starts = np.r_[0, np.flatnonzero(np.diff(episode) != 0) + 1, len(episode)]
    lengths = np.diff(starts)
    ids = episode[starts[:-1]]
    assert np.all(np.diff(ids) > 0)
    assert np.array_equal(step, np.arange(len(step)) - np.repeat(starts[:-1], lengths))
    eligible = ids[lengths >= 86]
    assert len(eligible) >= 96
    index = rng(1901).permutation(eligible)[:96]
    crops, anchors = rng(1901), rng(1902)
    episodes = []
    for position, episode_id in enumerate(index):
        i = np.searchsorted(ids, episode_id)
        length = int(lengths[i])
        crop = min(128, length)
        first = int(crops.integers(length - crop + 1))
        valid = np.arange(first + 10, first + crop - 75)
        picked = anchors.choice(valid, min(8, len(valid)), replace=False)
        episodes.append({
            "id": int(episode_id), "row": int(starts[i]), "length": length,
            "crop": [first, first + crop], "anchors": picked.tolist(),
            "split": "fit" if position < 48 else "val" if position < 64 else "test",
        })
    counts = {
        "rows": len(step), "episodes": len(ids), "eligible": len(eligible),
        "dropped": len(ids) - len(eligible), "min_length": int(lengths.min()),
        "max_length": int(lengths.max()), "mean_length": float(lengths.mean()),
        "selected_rows": sum(ep["length"] for ep in episodes),
        "splits": {split: {
            "episodes": sum(ep["split"] == split for ep in episodes),
            "crop_frames": sum(ep["crop"][1] - ep["crop"][0] for ep in episodes if ep["split"] == split),
            "anchors": sum(len(ep["anchors"]) for ep in episodes if ep["split"] == split),
        } for split in ("fit", "val", "test")},
    }
    return {
        "source": SOURCE, "source_archive_sha256": SOURCE_SHA256, "lance_version": VERSION,
        "schema": str(dataset.schema), "counts": counts, "episodes": episodes,
    }


def vector(array):
    assert array.null_count == 0
    values = array.flatten()
    assert values.null_count == 0
    return values.to_numpy().reshape(len(array), array.type.list_size)


def action_scaler(dataset):
    """Match StandardScaler's FP64 population moments over non-NaN rows."""
    count, dropped = 0, 0
    mean, m2 = np.zeros(2), np.zeros(2)
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for batch in dataset.scanner(columns=["action"], batch_size=65536).to_batches():
        action = vector(batch.column(0))
        good = action[~np.isnan(action).any(axis=1)].astype(np.float64)
        dropped += len(action) - len(good)
        assert np.isfinite(good).all()
        if len(good) == 0:
            continue
        center = good.mean(axis=0)
        delta = center - mean
        m2 += np.square(good - center).sum(axis=0) + delta ** 2 * count * len(good) / (count + len(good))
        count += len(good)
        mean += delta * len(good) / count
        low = np.minimum(low, good.min(axis=0))
        high = np.maximum(high, good.max(axis=0))
    assert count + dropped == dataset.count_rows() and count > 0
    variance = m2 / count
    scale = np.where(variance == 0, 1, np.sqrt(variance))
    return {
        "n_samples_seen": count, "nan_rows": dropped, "mean": mean.tolist(),
        "var": variance.tolist(), "scale": scale.tolist(), "minimum": low.tolist(),
        "maximum": high.tolist(), "source": "full mirror action column", "ddof": 0,
    }


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    dataset = mirror()
    manifest = make_manifest(dataset)
    write_json(CACHE / "manifest.json", manifest)
    update_result(mirror={key: manifest[key] for key in ("source", "source_archive_sha256", "lance_version", "schema")},
                  selection=manifest["counts"])
    print("Selection", manifest["counts"], flush=True)
    scaler = action_scaler(dataset)
    write_json(CACHE / "action_scaler.json", scaler)
    update_result(action_scaler=scaler)
    print("Full mirror scaler", scaler, flush=True)


def load_gate20():
    spec = importlib.util.spec_from_file_location("gate20", ROOT / "src/codex_gate20.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def jpeg_tables():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (224, 224)).save(buf, format="JPEG", quality=95, subsampling=2)
    with Image.open(buf) as image:
        return image.quantization


def decode_frames(blobs, table, jpeg_rows):
    from PIL import Image, JpegImagePlugin

    frames = np.empty((len(blobs), 224, 224, 3), dtype=np.uint8)
    extra = []
    sampling = set()
    for i, blob in enumerate(blobs):
        assert isinstance(blob, bytes) and 0 < len(blob) < 256_000
        with Image.open(io.BytesIO(blob), formats=["JPEG"]) as image:
            assert image.size == (224, 224) and image.mode == "RGB"
            assert image.quantization == table, "JPEG quantization differs from pinned converter quality 95"
            sample = JpegImagePlugin.get_sampling(image)
            assert sample in (0, 1, 2)
            sampling.add(sample)
            frames[i] = np.asarray(image)
            if i in jpeg_rows:
                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=95, subsampling=sample)
                with Image.open(buf) as second:
                    extra.append(np.array(second))
    return frames, extra, sorted(sampling)


def save_episode(path, **arrays):
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, **arrays)
    temp.replace(path)


def encode():
    import torch
    from PIL import __version__ as pillow_version

    gate20 = load_gate20()
    manifest = json.loads((CACHE / "manifest.json").read_text())
    scaler = json.loads((CACHE / "action_scaler.json").read_text())
    assert manifest["source"] == SOURCE and manifest["lance_version"] == VERSION
    dataset = mirror()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata = gate20.load_model()
    model.to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    bn = model.projector.net[1]
    prior = [tensor.clone() for tensor in (bn.running_mean, bn.running_var, bn.num_batches_tracked)]
    source_mean, source_scale = np.array(scaler["mean"]), np.array(scaler["scale"])
    table = jpeg_tables()
    cache_dir = CACHE / "episodes"
    cache_dir.mkdir(exist_ok=True)

    def embed(rgb):
        parts = []
        with torch.inference_mode():
            for start in range(0, len(rgb), 48):
                batch = torch.from_numpy(rgb[start:start + 48]).to(device).permute(0, 3, 1, 2)
                batch = (batch / 255 - mean) / std
                latent = model.encode({"pixels": batch[:, None]})["emb"][:, 0]
                assert latent.shape == (len(batch), 192) and torch.isfinite(latent).all()
                parts.append(latent.cpu().numpy())
        return np.concatenate(parts)

    least_free = gate20.free_bytes(CACHE)
    episodes = manifest["episodes"]
    for offset in range(0, len(episodes), 8):
        batch = sorted(episodes[offset:offset + 8], key=lambda ep: ep["row"])
        todo = [ep for ep in batch if not (cache_dir / f"{ep['id']}.npz").exists()]
        if not todo:
            continue
        rows = np.concatenate([np.arange(ep["row"], ep["row"] + ep["length"]) for ep in todo])
        replay = dataset.take(rows, columns=["episode_idx", "step_idx", "action", "pixels", "state", "proprio"])
        cursor = 0
        for ep in todo:
            length = ep["length"]
            view = replay.slice(cursor, length).combine_chunks()
            cursor += length
            step = view["step_idx"].to_numpy()
            assert np.all(view["episode_idx"].to_numpy() == ep["id"]) and np.array_equal(step, np.arange(length))
            action, state, proprio = (vector(view[name].chunk(0)) for name in ("action", "state", "proprio"))
            assert np.isfinite(state).all() and np.isfinite(proprio).all() and not np.isinf(action).any()
            assert np.array_equal(proprio, state[:, [0, 1, 5, 6]])
            first, stop = ep["crop"]
            jpeg_rows = set(range(first, stop)) if ep["split"] == "test" else set()
            rgb, extra, sampling = decode_frames(view["pixels"].to_pylist(), table, jpeg_rows)
            z = embed(rgb)
            recoded = embed(np.stack(extra)) if extra else np.empty((0, 192), dtype=np.float32)
            original = z[first:stop] if extra else recoded
            # Compare the same FP32 embeddings before rounding the durable cache to FP16.
            jpg_motion = {f"distance_{lag}": np.linalg.norm(original[lag:] - original[:-lag], axis=1)
                          for lag in (1, 5)}
            sample_pixels = []
            for t in (first, first + 1, min(first + 5, stop - 1)):
                image = rgb[t].astype(np.int16)
                blue = (image[:, :, 2] - image[:, :, 0] > 55) & (image[:, :, 2] - image[:, :, 1] > 35)
                y, x = np.where(blue)
                center = [float(v.mean() * 512 / 224) for v in (x, y)] if len(x) else [-1.0, -1.0]
                sample_pixels.append(center)
            save_episode(cache_dir / f"{ep['id']}.npz", z=z.astype(np.float16),
                         step_idx=step, episode_idx=np.full(length, ep["id"], dtype=np.int32),
                         action=action, action_scaled=((action - source_mean) / source_scale).astype(np.float32),
                         state=state, proprio=proprio, jpeg_z=recoded.astype(np.float16),
                         jpeg_shift=np.linalg.norm(recoded - original, axis=1), **jpg_motion,
                         sampling=sampling, rgb_range=[rgb.min(), rgb.max()], agent_pixels=sample_pixels)
        least_free = min(least_free, gate20.free_bytes(CACHE))
        print(f"Encoded through {min(offset + 8, len(episodes))}/{len(episodes)} manifest entries", flush=True)
    current = (bn.running_mean, bn.running_var, bn.num_batches_tracked)
    assert all(torch.equal(before, after) for before, after in zip(prior, current))
    update_result(cache={"path": str(CACHE), "checkpoint": metadata, "pillow": pillow_version,
                         "jpeg_quality": 95, "min_free_bytes": least_free,
                         "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"})


def angle_wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def pose_loss(prediction, target):
    xy = np.square(prediction[..., :4] - target[..., :4]).reshape(*prediction.shape[:-1], 2, 2).sum(-1)
    theta = np.square(angle_wrap(prediction[..., 4] - target[..., 4]))
    return np.concatenate((xy, theta[..., None]), axis=-1)


def block_loss(components):
    return components[..., 1] / 400 + components[..., 2] / (np.pi / 9) ** 2


def physical_loss(components):
    return components[..., 0] / 400 + block_loss(components)


def episode_means(values, episode, mask):
    return np.array([values[(episode == e) & mask].mean(axis=0) for e in np.unique(episode[mask])])


def paired_skill(model, reference, episode, mask):
    losses = episode_means(np.column_stack((model, reference)), episode, mask)
    if len(losses) == 0 or losses[:, 1].mean() <= 0:
        return {"skill": None, "ci95": None}
    point = 1 - losses[:, 0].mean() / losses[:, 1].mean()
    draws = rng(1904).integers(len(losses), size=(2000, len(losses)))
    values = losses[draws].mean(axis=1)
    valid = values[:, 1] > 0
    interval = np.quantile(1 - values[valid, 0] / values[valid, 1], [0.025, 0.975]) if valid.all() else None
    return {"skill": float(point), "ci95": interval.tolist() if interval is not None else None}


def comparison(losses, episode, masks):
    result = {}
    for name, mask in masks.items():
        entries = {"anchors": int(mask.sum()), "episodes": len(np.unique(episode[mask])), "losses": {}, "skill": {}}
        for key, values in losses.items():
            entries["losses"][key] = float(episode_means(values, episode, mask).mean()) if mask.any() else None
        for key in ("teacher", "free"):
            if key in losses:
                entries["skill"][key] = {ref: paired_skill(losses[key], losses[ref], episode, mask)
                                         for ref in ("persistence", "climatology")}
        result[name] = entries
    return result


def crop_data(entries, stride=1, key="z"):
    x, y, ids = [], [], []
    for ep, item in entries:
        first, stop = ep["crop"]
        values = item[key] if key == "jpeg_z" else item[key][first:stop:stride]
        pose = item["state"][first:stop:stride, :5]
        x.append(values)
        y.append(pose)
        ids.append(np.full(len(pose), ep["id"]))
    return np.concatenate(x).astype(np.float64), np.concatenate(y).astype(np.float64), np.concatenate(ids)


def ridge(fit, val):
    x, pose, _ = crop_data(fit, 5)
    xv, yv, ev = crop_data(val)
    center, scale = x.mean(axis=0), x.std(axis=0)
    assert (scale > 0).all()
    x = (x - center) / scale
    targets = np.column_stack((pose[:, :4], np.sin(pose[:, 4]), np.cos(pose[:, 4])))
    intercept = targets.mean(axis=0)
    gram = x.T @ x
    rhs = x.T @ (targets - intercept)
    models, losses = {}, {}

    def decode(z, weights):
        prediction = ((z - center) / scale) @ weights + intercept
        return np.concatenate((prediction[..., :4], np.arctan2(prediction[..., 4], prediction[..., 5])[..., None]), axis=-1)

    for alpha in (0.01, 0.1, 1, 10):
        models[alpha] = np.linalg.solve(gram + alpha * np.eye(len(center)), rhs)
        loss = physical_loss(pose_loss(decode(xv, models[alpha]), yv))
        losses[alpha] = float(episode_means(loss, ev, np.ones(len(ev), dtype=bool)).mean())
    alpha = min(losses, key=losses.get)
    return lambda z: decode(z, models[alpha]), {
        "alpha": alpha, "validation_loss": losses, "fit_frames": len(x), "validation_frames": len(xv),
        "center": center, "scale": scale, "intercept": intercept, "weights": models[alpha],
    }


def pose_floor(decode, data):
    x, y, ep = data
    loss = pose_loss(decode(x), y)
    rms = np.sqrt(episode_means(loss, ep, np.ones(len(ep), dtype=bool)).mean(axis=0))
    return {"frames": len(x), "episodes": len(np.unique(ep)), "agent_xy_px": float(rms[0]),
            "block_xy_px": float(rms[1]), "block_angle_deg": float(np.rad2deg(rms[2]))}


def contexts(entries, *, all_windows=False):
    latents, action, state, episodes, anchors = [], [], [], [], []
    steps = 1 if all_windows else 15
    for ep, item in entries:
        first, stop = ep["crop"]
        t = np.arange(first + 10, stop - STRIDE) if all_windows else np.array(ep["anchors"])
        observations = t[:, None] + STRIDE * np.arange(-2, steps + 1)
        commands = observations[:, :-1, None] + np.arange(STRIDE)
        a = item["action_scaled"][commands].reshape(len(t), steps + 2, 10)
        assert np.isfinite(a).all() and (commands[:, 2, 0] == t).all()
        latents.append(item["z"][observations])
        state.append(item["state"][observations, :5])
        action.append(a)
        episodes.extend([ep["id"]] * len(t))
        anchors.extend(t.tolist())
    return (np.concatenate(latents).astype(np.float32), np.concatenate(action),
            np.concatenate(state).astype(np.float64), np.array(episodes), np.array(anchors))


def controller_check(entries):
    """Check action units on sections away from the block and room boundaries."""
    errors = {name: [] for name in ("relative", "absolute", "previous_row", "next_row")}
    for _, item in entries:
        state, action = (item[key].astype(np.float64) for key in ("state", "action"))
        start, end = state[1:-2], state[2:-1]
        xy, next_xy = start[:, :2], end[:, :2]
        away_from_block = (np.linalg.norm(start[:, :2] - start[:, 2:4], axis=1) > 100) & (
            np.linalg.norm(end[:, :2] - end[:, 2:4], axis=1) > 100)
        bounds = np.concatenate((xy, next_xy), axis=1)
        isolated = away_from_block & ((bounds > 25) & (bounds < 487)).all(axis=1)
        targets = {"relative": xy + 100 * action[1:-2], "absolute": action[1:-2],
                   "previous_row": xy + 100 * action[:-3], "next_row": xy + 100 * action[2:-1]}
        for name, target in targets.items():
            position, velocity = xy.copy(), start[:, 5:7].copy()
            for _ in range(10):
                velocity += (100 * (target - position) - 20 * velocity) * 0.01
                position += velocity * 0.01
            position_error = np.linalg.norm(position - next_xy, axis=1)
            velocity_error = np.linalg.norm(velocity - end[:, 5:7], axis=1)
            errors[name].append(np.column_stack((position_error, velocity_error))[isolated])
    relative = np.concatenate(errors["relative"])
    return {
        "transitions": len(relative), "relative_below_0_001_px": int((relative[:, 0] < 1e-3).sum()),
        "median_errors_xy_px_and_velocity_px_per_s": {
            name: np.median(np.concatenate(parts), axis=0).tolist() for name, parts in errors.items()
        },
    }


def check_examples(entries):
    from einops import rearrange

    action, ranges, pixel_errors, flipped_errors, transposed_errors, sampling = [], [], [], [], [], set()
    examples = []
    for ep, item in entries:
        first, stop = ep["crop"]
        relative = item["action"].astype(np.float64) * 100
        xy = item["state"][:, :2].astype(np.float64)
        action.append(xy + relative)
        sampling.update(item["sampling"].tolist())
        ranges.append(item["rgb_range"])
        idx = [first, first + 1, min(first + 5, stop - 1)]
        pixels = item["agent_pixels"]
        good = (pixels >= 0).all(axis=1)
        p, target = pixels[good], xy[idx][good]
        pixel_errors.extend(np.linalg.norm(p - target, axis=-1).tolist())
        flipped_errors.extend(np.linalg.norm(p - np.column_stack((target[:, 0], 512 - target[:, 1])), axis=-1).tolist())
        transposed_errors.extend(np.linalg.norm(p - target[:, ::-1], axis=-1).tolist())
        if len(examples) < 3:
            examples.append({"episode": ep["id"], "steps": idx, "agent_xy": xy[idx].tolist(),
                             "jpeg_agent_xy": pixels.tolist(), "relative_action": item["action"][idx].tolist(),
                             "reconstructed_target_xy": (xy + relative)[idx].tolist()})
    ep, item = entries[0]
    t = ep["anchors"][0]
    raw = item["action_scaled"][t - 10:t + 5]
    official = rearrange(raw, "(t skip) a -> t (skip a)", skip=5)
    _, built, _, _, _ = contexts(entries[:1])
    assert np.array_equal(official, built[0, :3])
    action = np.concatenate(action)
    return {"rgb_range": [int(np.min(ranges)), int(np.max(ranges))], "jpeg_sampling_codes": sorted(sampling),
            "jpeg_all_quantization_tables_match_quality_95": True,
            "agent_pixel_centroid_comparisons": len(pixel_errors),
            "median_pixel_agent_error": float(np.median(pixel_errors)) if pixel_errors else None,
            "median_y_flipped_agent_error": float(np.median(flipped_errors)) if pixel_errors else None,
            "median_xy_transposed_agent_error": float(np.median(transposed_errors)) if pixel_errors else None,
            "action_controller": controller_check(entries),
            "reconstructed_target_bounds": [action.min(axis=0).tolist(), action.max(axis=0).tolist()],
            "action_block_exact": True, "action_block_example_episode": ep["id"],
            "action_block_example_start": t, "action_block_example": official.tolist(), "rows_inspected": examples}


def forecasts(context, actions):
    import torch

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_gate20().load_model()
    model.to(device)
    output_teacher, output_free = [], []
    with torch.inference_mode():
        for start in range(0, len(context), 32):
            z = torch.as_tensor(context[start:start + 32], device=device)
            a = torch.as_tensor(actions[start:start + 32], device=device)
            current = z[:, :3]
            teacher, free = [], []
            for t in range(z.shape[1] - 3):
                cond = model.action_encoder(a[:, :t + 3])[:, -3:]
                teacher.append(model.predict(z[:, t:t + 3], cond)[:, -1])
                predicted = model.predict(current, cond)[:, -1:]
                free.append(predicted[:, 0])
                current = torch.cat((current[:, 1:], predicted), dim=1)
            output_teacher.append(torch.stack(teacher, dim=1).cpu().numpy())
            output_free.append(torch.stack(free, dim=1).cpu().numpy())
    teacher, free = np.concatenate(output_teacher), np.concatenate(output_free)
    assert teacher.dtype == free.dtype == np.float32
    return teacher, free


def forecast_scores(decode, truth, state, teacher, free, ep, climate, masks):
    result = {}
    persistence = truth[:, 2]
    state_persistence = state[:, 2]
    decoded_persistence = decode(persistence)
    for i, h in enumerate(HORIZONS):
        t = h + 2
        z, pose = truth[:, t], state[:, t]
        tf, fr = teacher[:, h - 1], free[:, h - 1]
        reference = climate[i]
        latent = {name: np.square(value - z).mean(axis=-1) for name, value in
                  (("teacher", tf), ("free", fr), ("persistence", persistence))}
        latent["climatology"] = np.square(reference[None, :, :] - z[:, None, :]).mean(axis=(1, 2))
        components = {"teacher": pose_loss(decode(tf), pose), "free": pose_loss(decode(fr), pose),
                      "persistence": pose_loss(decoded_persistence, pose), "true_state_persistence": pose_loss(state_persistence, pose),
                      "observed_latent_floor": pose_loss(decode(z), pose)}
        climate_pose = np.broadcast_to(decode(reference), (len(z), len(reference), 5))
        components["climatology"] = pose_loss(climate_pose, pose[:, None]).mean(axis=1)
        norms = {name: np.linalg.norm(array, axis=1) for name, array in (("observed", z), ("teacher", tf), ("free", fr))}
        result[h] = {
            "latent_mse": comparison(latent, ep, masks),
            "physical_loss": comparison({name: physical_loss(loss) for name, loss in components.items()}, ep, masks),
            "block_loss": comparison({name: block_loss(loss) for name, loss in components.items()}, ep, masks),
            "norms": {name: {"mean": float(episode_means(values, ep, masks["all"]).mean()),
                              "p05_p50_p95": np.quantile(values, [0.05, 0.5, 0.95]).tolist()}
                      for name, values in norms.items()},
        }
    return result


def motion_scores(decode, context, state, eps, masks):
    measured = state[:, 3] - state[:, 2]
    recovered = decode(context[:, 3]) - decode(context[:, 2])
    decoded = block_loss(pose_loss(recovered, measured))
    zero = block_loss(pose_loss(np.zeros_like(measured), measured))
    return {name: {"anchors": int(mask.sum()), "episodes": len(np.unique(eps[mask])),
                   "decoded_loss": float(episode_means(decoded, eps, mask).mean()) if mask.any() else None,
                   "zero_loss": float(episode_means(zero, eps, mask).mean()) if mask.any() else None,
                   **paired_skill(decoded, zero, eps, mask)} for name, mask in masks.items()}


def jpeg_scores(decode, entries, context, state, eps, masks):
    jpeg = crop_data(entries, key="jpeg_z")
    original = crop_data(entries)
    motion_context = np.concatenate([item["jpeg_z"][np.array(ep["anchors"])[:, None] - ep["crop"][0] + [0, 5]]
                                     for ep, item in entries]).astype(np.float32)
    altered = context.copy()
    altered[:, 2:4] = motion_context

    def stats(key):
        samples = np.concatenate([item[key].astype(np.float64) for _, item in entries])
        return {"mean": float(samples.mean()), "rms": float(np.sqrt(np.square(samples).mean())),
                "p05_p50_p95": np.quantile(samples, [0.05, 0.5, 0.95]).tolist(), "max": float(samples.max()),
                "samples": len(samples)}

    shift, adjacent, five = (stats(key) for key in ("jpeg_shift", "distance_1", "distance_5"))
    return {"shift_l2": shift, "adjacent_displacement_l2": adjacent, "five_step_displacement_l2": five,
            "mean_shift_over_adjacent": shift["mean"] / adjacent["mean"],
            "mean_shift_over_five_step": shift["mean"] / five["mean"],
            "original_floor": pose_floor(decode, original), "reencoded_floor": pose_floor(decode, jpeg),
            "reencoded_motion": motion_scores(decode, altered, state, eps, masks)}


def conditional_spread(fit, z, a, ep, teacher, jpeg):
    fz, fa, _, fit_ep, _ = contexts(fit, all_windows=True)
    query_context, bank_context = z[:, :3].reshape(len(z), -1), fz[:, :3].reshape(len(fz), -1)
    query_action, bank_action = a[:, 2], fa[:, 2]

    def squared_dist(query, bank):
        query, bank = query.astype(np.float64), bank.astype(np.float64)
        return np.maximum(np.square(query).sum(1)[:, None] + np.square(bank).sum(1) - 2 * (query @ bank.T), 0)

    mask = np.ones(len(ep), dtype=bool)

    def rms(square):
        return float(np.sqrt(episode_means(square, ep, mask).mean()))

    def describe(indices):
        neighbors = fz[indices, 3].astype(np.float64)
        spread = np.square(neighbors - neighbors.mean(axis=1, keepdims=True)).sum(-1).mean(-1)
        context_distance = np.square(query_context[:, None] - bank_context[indices]).sum(-1)
        action_distance = np.square(query_action[:, None] - bank_action[indices]).sum(-1)
        return {"rms_radius": rms(spread), "rms_context_distance": rms(context_distance.mean(1)),
                "rms_action_distance": rms(action_distance.mean(1)),
                "mean_distinct_fit_episodes": float(np.mean([len(np.unique(fit_ep[ix])) for ix in indices]))}

    selections = {name: [] for name in ("joint_euclidean", "one_per_episode", "equal_block_weight")}
    for start in range(0, len(ep), 128):
        window = slice(start, start + 128)
        latent_distance = squared_dist(query_context[window], bank_context)
        action_distance = squared_dist(query_action[window], bank_action)
        order = np.argsort(latent_distance + action_distance, axis=1)
        distinct = np.array([row[np.sort(np.unique(fit_ep[row], return_index=True)[1])[:10]] for row in order])
        equal = np.argsort(latent_distance / query_context.shape[1] + action_distance / query_action.shape[1], axis=1)
        selections["joint_euclidean"].append(order[:, :10].copy())
        selections["one_per_episode"].append(distinct)
        selections["equal_block_weight"].append(equal[:, :10].copy())
    one_step = rms(np.square(z[:, 3] - z[:, 2]).sum(-1))
    error = rms(np.square(teacher[:, 0] - z[:, 3]).sum(-1))
    noise = jpeg["shift_l2"]["rms"]
    result = {"neighbors": 10, "fit_windows": len(fz), "fit_episodes": len(np.unique(fit_ep)),
              "test_windows": len(z), "test_episodes": len(np.unique(ep)), "jpeg_rms_l2": noise,
              "observed_five_step_rms_l2": one_step, "official_one_step_rmse_l2": error}
    for name, indices in selections.items():
        row = describe(np.concatenate(indices))
        row.update({"over_jpeg": row["rms_radius"] / noise, "over_one_step_motion": row["rms_radius"] / one_step,
                    "over_predictor_error": row["rms_radius"] / error})
        result[name] = row
    return result


def verdicts(input_pass, floor, motion, scores):
    def scored(checks, support, confidence=False):
        if not input_pass or support < 12 or any(skill["skill"] is None for skill, _ in checks):
            return "INCONCLUSIVE"
        if any(skill["skill"] < limit or (limit == 0 and skill["skill"] == 0) for skill, limit in checks):
            return "FAIL"
        if confidence and any(skill["ci95"] is None or skill["ci95"][0] <= 0 for skill, limit in checks if limit > 0):
            return "INCONCLUSIVE"
        return "PASS"

    def forecast_verdict(h, method, confidence):
        row = scores[h]
        aggregate = [(value, 0.1) for loss in ("latent_mse", "physical_loss")
                     for value in row[loss]["all"]["skill"][method].values()]
        moving = row["physical_loss" if h == 1 else "block_loss"]["moving"]
        return scored(aggregate + [(moving["skill"][method]["persistence"], 0)], moving["episodes"], confidence)

    moving = motion["moving"]
    representation = scored([(moving, 0.1)], moving["episodes"], confidence=True)
    if input_pass and any(floor[key] > 10 for key in ("agent_xy_px", "block_xy_px", "block_angle_deg")):
        representation = "FAIL"
    return {"input_mirror": "PASS" if input_pass else "INCONCLUSIVE", "input_official_archive": "INCONCLUSIVE",
            "representation": representation, "teacher_one_step": forecast_verdict(1, "teacher", False),
            "free_h5": forecast_verdict(5, "free", True), "free_h10": forecast_verdict(10, "free", True),
            "free_h15_if_claimed": forecast_verdict(15, "free", True), "latent_norm_stability": "INCONCLUSIVE (descriptive axis)"}


def analyze():
    manifest = json.loads((CACHE / "manifest.json").read_text())
    entries = []
    for ep in manifest["episodes"]:
        with np.load(CACHE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as data:
            item = dict(data.items())
        assert np.isfinite(item["z"]).all() and item["z"].shape == (ep["length"], 192)
        assert (item["episode_idx"] == ep["id"]).all() and np.array_equal(item["step_idx"], np.arange(ep["length"]))
        entries.append((ep, item))
    fit, val, test = ([entry for entry in entries if entry[0]["split"] == split] for split in ("fit", "val", "test"))
    checks = check_examples(entries)
    decode, probe = ridge(fit, val)
    save_episode(CACHE / "probe.npz", **{key: probe.pop(key) for key in ("center", "scale", "intercept", "weights")})
    z, a, state, ep, _ = contexts(test)
    delta = state[:, 3] - state[:, 2]
    moving = (np.linalg.norm(delta[:, 2:4], axis=1) >= 5) | (np.abs(angle_wrap(delta[:, 4])) >= np.deg2rad(5))
    masks = {"all": np.ones(len(ep), dtype=bool), "moving": moving, "static": ~moving}
    floor = pose_floor(decode, crop_data(test))
    motion = motion_scores(decode, z, state, ep, masks)
    jpeg = jpeg_scores(decode, test, z, state, ep, masks)
    update_result(checks=checks, probe=probe, representation={"static": floor, "motion": motion}, jpeg=jpeg)
    print("Probe", probe, floor, motion, flush=True)
    print("JPEG", jpeg, flush=True)
    climate_rng = rng(1903)
    reference_ids, reference = [], []
    for h in HORIZONS:
        indexes = climate_rng.choice(len(fit), 16, replace=False)
        samples = []
        ids = []
        for idx in indexes:
            chosen, item = fit[idx]
            endpoint = int(climate_rng.choice(chosen["anchors"])) + h * STRIDE
            samples.append(item["z"][endpoint])
            ids.append([chosen["id"], endpoint])
        reference_ids.append(ids)
        reference.append(np.array(samples, dtype=np.float32))
    teacher, free = forecasts(z, a)
    checks["finite_forecasts"] = bool(np.isfinite(teacher).all() and np.isfinite(free).all())
    checks["one_step_fp32_agreement"] = bool(np.allclose(teacher[:, 0], free[:, 0], atol=1e-5, rtol=1e-4))
    checks["one_step_max_abs_difference"] = float(np.abs(teacher[:, 0] - free[:, 0]).max())
    controller = checks["action_controller"]
    input_pass = (checks["finite_forecasts"] and checks["one_step_fp32_agreement"] and len(np.unique(ep)) == 32
                  and len(np.unique(ep[moving])) >= 12 and checks["median_pixel_agent_error"] is not None
                  and checks["median_pixel_agent_error"] < checks["median_y_flipped_agent_error"]
                  and checks["median_pixel_agent_error"] < checks["median_xy_transposed_agent_error"]
                  and controller["transitions"] > 0 and controller["relative_below_0_001_px"] == controller["transitions"])
    scores = forecast_scores(decode, z, state, teacher, free, ep, reference, masks)
    gates = verdicts(input_pass, floor, motion, scores)
    altered_gates = verdicts(input_pass, jpeg["reencoded_floor"], jpeg["reencoded_motion"], scores)
    jpeg["representation_original"] = gates["representation"]
    jpeg["representation_reencoded"] = altered_gates["representation"]
    update_result(checks=checks, climatology=dict(zip(HORIZONS, reference_ids)), forecasts=scores, verdicts=gates, jpeg=jpeg)
    print("Verdicts", gates, flush=True)
    anchors_spread = conditional_spread(fit, z, a, ep, teacher, jpeg)
    test_z, test_a, _, test_ep, _ = contexts(test, all_windows=True)
    one_step, _ = forecasts(test_z, test_a)
    all_spread = conditional_spread(fit, test_z, test_a, test_ep, one_step, jpeg)
    spread = {"all_crop_windows": all_spread, "registered_anchors": anchors_spread}
    update_result(conditional_spread=spread)
    print("Conditional spread", spread, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "encode", "analyze"))
    args = parser.parse_args()
    {"prepare": prepare, "encode": encode, "analyze": analyze}[args.stage]()


if __name__ == "__main__":
    main()
