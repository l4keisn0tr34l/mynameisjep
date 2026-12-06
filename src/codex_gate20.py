"""Frozen LeWM representation transfer on the local Diffusion Policy PushT replay."""

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
EXT = Path.home() / "ext_repos"
REPLAY = ROOT / "data/pusht_raw/pusht/pusht_cchi_v7_replay.zarr"
CACHE = EXT / "lewm_cache" / "gate20_pusht_latents_fp16.npy"
CHECKPOINT = EXT / "lewm_pusht_ckpt"
REPORT = ROOT / "docs/codex/gate20.md"
FRAME_COUNT, WIDTH, EPISODE_COUNT = 25_650, 192, 206
MIN_FREE = 2 * 1024 ** 3
TARGETS = ("agent_xy_px", "block_xy_px", "block_angle_deg")
SHA256 = "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"


def save_result(name, result):
    path = ROOT / "results" / f"gate20_{name}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def append_report(section):
    with REPORT.open("a") as report:
        report.write(f"\n{section}\n")


def free_bytes(path, reserve=0):
    free = shutil.disk_usage(path).free
    if free - reserve < MIN_FREE:
        raise RuntimeError(f"2 GiB disk floor: {free:,} free bytes and {reserve:,} bytes to reserve")
    return free


def read_chunks(directory):
    """Stream the Brief 19a Blosc-decoded Zarr v2 chunks in replay order."""
    info = json.loads((directory / ".zarray").read_bytes())
    shape, chunks = tuple(info["shape"]), tuple(info["chunks"])
    dtype = np.dtype(info["dtype"])
    assert info["zarr_format"] == 2 and info["order"] == "C"
    assert info["compressor"]["id"] == "blosc" and info["filters"] is None
    assert shape[1:] == chunks[1:]
    count = math.ceil(shape[0] / chunks[0])
    expected_bytes = math.prod(chunks) * dtype.itemsize
    assert len(list(directory.glob("[0-9]*"))) == count

    blosc = ctypes.CDLL("libblosc.so.1")
    decompress = blosc.blosc_decompress_ctx
    decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    decompress.restype = ctypes.c_int
    for index in range(count):
        key = ".".join(map(str, (index,) + (0,) * (len(shape) - 1)))
        compressed = (directory / key).read_bytes()
        raw = np.empty(chunks, dtype=dtype)
        assert decompress(compressed, raw.ctypes.data, expected_bytes, 1) == expected_bytes, key
        rows = raw[:min(chunks[0], shape[0] - index * chunks[0])]
        assert np.isfinite(rows).all(), key
        yield rows


def load_model():
    from transformers import ViTConfig, ViTModel
    import einops
    import transformers

    sys.path.insert(0, str(EXT / "LeWorldModel"))
    from jepa import JEPA
    from module import ARPredictor, Embedder, MLP

    weights_path = CHECKPOINT / "weights.pt"
    with weights_path.open("rb") as weights_file:
        checksum = hashlib.file_digest(weights_file, "sha256").hexdigest()
    assert checksum == SHA256, f"checkpoint checksum mismatch: {checksum}"
    config = json.loads((CHECKPOINT / "config.json").read_bytes())
    encoder_config = config["encoder"]
    assert encoder_config["size"] == "tiny" and encoder_config["pretrained"] is False
    vit_config = ViTConfig(
        image_size=encoder_config["image_size"], patch_size=encoder_config["patch_size"],
        hidden_size=WIDTH, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
    )
    encoder = ViTModel(
        vit_config, add_pooling_layer=False, use_mask_token=encoder_config["use_mask_token"],
    )

    def kwargs(name):
        return {key: val for key, val in config[name].items() if key != "_target_"}

    def projector(name):
        options = kwargs(name)
        assert options.pop("norm_fn") == {"_target_": "torch.nn.BatchNorm1d", "_partial_": True}
        return MLP(**options, norm_fn=nn.BatchNorm1d)

    model = JEPA(
        encoder, ARPredictor(**kwargs("predictor")), Embedder(**kwargs("action_encoder")),
        projector("projector"), projector("pred_proj"),
    )
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    matched = model.load_state_dict(weights, strict=True)
    assert set(model.state_dict()) == set(weights)
    model.requires_grad_(False).eval()
    assert not any(module.training for module in model.modules())
    metadata = {
        "sha256": checksum, "checkpoint_tensors": len(weights),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "missing_keys": matched.missing_keys, "unexpected_keys": matched.unexpected_keys,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "einops": einops.__version__, "numpy": np.__version__,
        "vit_attention": vit_config._attn_implementation,
        "vit_layer_norm_eps": vit_config.layer_norm_eps,
    }
    return model, metadata


@torch.inference_mode()
def encode(device):
    model, metadata = load_model()
    save_result("checkpoint", metadata)
    append_report(
        "## Strict checkpoint load\n\n"
        f"Strict CPU load matched all {metadata['checkpoint_tensors']} tensors "
        f"({metadata['parameters']:,} trainable-size parameters before freezing), with zero missing "
        "or unexpected keys and zero state-dict renames. The Hub `LeWM` and `Predictor` config targets "
        "map to checkout classes `JEPA` and `ARPredictor`. `Embedder` and both `MLP` heads also "
        "use the checkout source. The HF ViT uses no pooler or mask token. All modules are frozen "
        "and in eval mode, including both BatchNorm heads. "
        f"Versions were PyTorch {metadata['torch']}, Transformers {metadata['transformers']}, "
        f"einops {metadata['einops']} and NumPy {metadata['numpy']}."
    )
    print("Strict load passed", metadata, flush=True)

    model.to(device)
    bn = model.projector.net[1]
    before = [tensor.clone() for tensor in (bn.running_mean, bn.running_var, bn.num_batches_tracked)]
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def encode_batch(rgb):
        rgb = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2)
        rgb = (rgb / 255 - mean) / std
        rgb = F.interpolate(rgb, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        return model.encode({"pixels": rgb[:, None]})["emb"][:, 0]

    CACHE.parent.mkdir(exist_ok=True)
    least_free = free_bytes(CACHE.parent, FRAME_COUNT * WIDTH * 2 + 4096)
    temp = CACHE.with_suffix(".partial.npy")
    stored = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=(FRAME_COUNT, WIDTH))
    written = 0
    rgb_min, rgb_max = 255., 0.
    start = time.monotonic()
    for index, chunk in enumerate(read_chunks(REPLAY / "data/img")):
        assert chunk.shape[1:] == (96, 96, 3) and chunk.dtype == np.float32
        rgb_min, rgb_max = min(rgb_min, float(chunk.min())), max(rgb_max, float(chunk.max()))
        assert 0 <= rgb_min <= rgb_max <= 255
        if index == 0:
            smoke = encode_batch(chunk[:2])
            assert smoke.shape == (2, WIDTH) and torch.isfinite(smoke).all()
            print(f"Finite {tuple(smoke.shape)} smoke on {device}", flush=True)
        for batch in np.array_split(chunk, math.ceil(len(chunk) / 64)):
            latent = encode_batch(batch)
            assert latent.shape == (len(batch), WIDTH) and torch.isfinite(latent).all()
            stored[written:written + len(batch)] = latent.numpy(force=True)
            written += len(batch)
        least_free = min(least_free, free_bytes(CACHE.parent))
        if (index + 1) % 20 == 0 or written == FRAME_COUNT:
            stored.flush()
            print(f"Encoded {written:,}/{FRAME_COUNT:,} frames in {time.monotonic() - start:.1f}s", flush=True)

    assert written == FRAME_COUNT and np.isfinite(stored).all()
    assert all(torch.equal(a, b) for a, b in zip(before, (bn.running_mean, bn.running_var, bn.num_batches_tracked)))
    stored.flush()
    del stored
    temp.replace(CACHE)
    metadata = {
        "frames": written, "width": WIDTH, "dtype": "float16", "bytes": CACHE.stat().st_size,
        "cache": str(CACHE), "input_rgb_range": [rgb_min, rgb_max],
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "elapsed_seconds": time.monotonic() - start, "least_free_bytes": least_free,
        "finite_embeddings": True, "projector_batchnorm_unchanged": True,
    }
    save_result("encoding", metadata)
    append_report(
        "## Replay encoding\n\n"
        f"Encoded all {written:,} RGB frames into finite {WIDTH}-dimensional latents in "
        f"{metadata['elapsed_seconds']:.1f} s on {metadata['device']}. The decoded RGB range was "
        f"{rgb_min:g}–{rgb_max:g}. The projector's BatchNorm mean, variance and batch counter "
        f"were unchanged. The external FP16 cache is `{CACHE}` ({metadata['bytes']:,} bytes). "
        f"Minimum observed free space during encoding was {least_free / 1024**3:.2f} GiB."
    )


def replay_labels():
    ends = np.concatenate(list(read_chunks(REPLAY / "meta/episode_ends")))
    lengths = np.diff(ends, prepend=0)
    assert ends.shape == (EPISODE_COUNT,) and ends[-1] == FRAME_COUNT and (lengths > 0).all()
    state = np.concatenate(list(read_chunks(REPLAY / "data/state"))).astype(np.float64)
    assert state.shape == (FRAME_COUNT, 5) and ((0 <= state[:, :4]) & (state[:, :4] <= 512)).all()
    labels = np.column_stack((state[:, :4], np.sin(state[:, 4]), np.cos(state[:, 4])))
    episodes = np.random.Generator(np.random.PCG64(2001)).permutation(EPISODE_COUNT)
    groups = dict(zip(("fit", "val", "test"), np.split(episodes, [144, 175])))
    frame_episode = np.repeat(np.arange(EPISODE_COUNT), lengths)
    rows = {name: np.flatnonzero(np.isin(frame_episode, ids)) for name, ids in groups.items()}
    assert np.array_equal(np.sort(np.concatenate(list(rows.values()))), np.arange(FRAME_COUNT))
    return labels, groups, rows


def physical_errors(prediction, target):
    xy = np.linalg.norm((prediction[:, :4] - target[:, :4]).reshape(-1, 2, 2), axis=-1)
    angle = np.arctan2(prediction[:, 4], prediction[:, 5]) - np.arctan2(target[:, 4], target[:, 5])
    wrapped_deg = (np.rad2deg(angle) + 180) % 360 - 180
    return np.column_stack((xy, wrapped_deg))


def rmse(prediction, target):
    values = np.sqrt(np.square(physical_errors(prediction, target)).mean(axis=0))
    return dict(zip(TARGETS, values.tolist()))


def validation_loss(prediction, target):
    return float(np.square(physical_errors(prediction, target) / 20).sum(axis=1).mean())


def ridge(x, labels, rows):
    train_x, train_y = x[rows["fit"]], labels[rows["fit"]]
    # Fit-standardized input is zero-mean, so centering the targets gives an unpenalized intercept.
    intercept = train_y.mean(axis=0)
    gram = train_x.T @ train_x
    rhs = train_x.T @ (train_y - intercept)
    validation = {}
    models = {}
    for alpha in (0.01, 0.1, 1, 10):
        models[alpha] = np.linalg.solve(gram + alpha * np.eye(WIDTH), rhs)
        prediction = x[rows["val"]] @ models[alpha] + intercept
        validation[alpha] = validation_loss(prediction, labels[rows["val"]])
    alpha = min(validation, key=validation.get)
    return x[rows["test"]] @ models[alpha] + intercept, {"alpha": alpha, "validation_loss": validation}


def mlp(x, labels, rows, device, hidden, epochs):
    torch.manual_seed(2001)
    dimensions = (WIDTH, *hidden, labels.shape[1])
    layers = []
    for width, next_width in zip(dimensions, dimensions[1:]):
        layers.extend((nn.Linear(width, next_width), nn.GELU()))
    model = nn.Sequential(*layers[:-1]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=1e-5)
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    fit, val, test = (x[rows[name]] for name in ("fit", "val", "test"))
    fit_y, val_y = labels[rows["fit"]], labels[rows["val"]]
    mean, scale = fit_y.mean(axis=0), fit_y.std(axis=0)
    train_y = torch.as_tensor((fit_y - mean) / scale, device=device, dtype=torch.float32)
    best_loss = math.inf
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(fit), device=device).split(512):
            optim.zero_grad(set_to_none=True)
            F.mse_loss(model(fit[ids]), train_y[ids]).backward()
            optim.step()
        schedule.step()
        with torch.no_grad():
            val_pred = model(val).cpu().numpy() * scale + mean
        loss = validation_loss(val_pred, val_y)
        assert math.isfinite(loss), f"nonfinite probe loss at epoch {epoch}"
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best = {key: weight.detach().clone() for key, weight in model.state_dict().items()}
        if epoch % 40 == 0:
            free_bytes(ROOT)
            print(f"MLP {hidden} epoch {epoch}/{epochs}, best validation loss {best_loss:.5f}", flush=True)
    model.load_state_dict(best)
    with torch.no_grad():
        prediction = model(test).cpu().numpy() * scale + mean
    return prediction, {"hidden": list(hidden), "epochs": epochs, "best_epoch": best_epoch, "validation_loss": best_loss}


@torch.inference_mode()
def nearest(z, query_rows, bank_rows, device):
    bank = torch.as_tensor(z[bank_rows], dtype=torch.float32, device=device)
    query = torch.as_tensor(z[query_rows], dtype=torch.float32, device=device)
    matches = [torch.cdist(chunk, bank).min(dim=1) for chunk in query.split(512)]
    distance = torch.cat([match.values for match in matches]).cpu().numpy()
    index = torch.cat([match.indices for match in matches]).cpu().numpy()
    return distance, bank_rows[index]


def distribution(values):
    result = {"count": len(values), "mean": float(values.mean()), "std": float(values.std())}
    for percentile in (5, 50, 95):
        result[f"p{percentile:02}"] = float(np.percentile(values, percentile))
    return result


def describe(z, rows, device):
    rng = np.random.Generator(np.random.PCG64(2002))
    bank = rng.choice(rows["fit"], size=2_000, replace=False)
    fit_query = np.setdiff1d(rows["fit"], bank)
    assert not np.intersect1d(bank, rows["test"]).size
    fit_nn, _ = nearest(z, fit_query, bank, device)
    test_nn, test_neighbors = nearest(z, rows["test"], bank, device)
    cov = np.cov(z.astype(np.float64), rowvar=False)
    spectrum = np.linalg.eigvalsh(cov).clip(min=0)
    probability = spectrum[spectrum > 0] / spectrum.sum()
    per_dim = z.std(axis=0, dtype=np.float64)
    result = {
        "per_dimension_std": per_dim.tolist(), "std_summary": distribution(per_dim),
        "effective_rank": float(np.exp(-(probability * np.log(probability)).sum())),
        "bank_seed": 2002, "bank_count": len(bank), "bank_split": "fit",
        "fit_unbanked_euclidean_1nn": distribution(fit_nn),
        "test_disjoint_episode_euclidean_1nn": distribution(test_nn),
    }
    save_result("latents", result)
    stats = result["std_summary"]
    lines = [
        "## Latent reference", "",
        f"Across all {len(z):,} frames, effective rank was {result['effective_rank']:.2f}/{WIDTH}. "
        f"The 192 population standard deviations were {per_dim.min():.4f}–{per_dim.max():.4f} "
        f"(median {stats['p50']:.4f}). The JSON lists all dimensions.", "",
        "| Query against the 2,000 fit-frame bank | Frames | Mean | Std | P05 | P50 | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("Fit frames outside the bank", "fit_unbanked_euclidean_1nn"),
                       ("Test frames from disjoint episodes", "test_disjoint_episode_euclidean_1nn")):
        d = result[key]
        lines.append(f"| {label} | {d['count']:,} | {d['mean']:.4f} | {d['std']:.4f} | "
                     f"{d['p05']:.4f} | {d['p50']:.4f} | {d['p95']:.4f} |")
    append_report("\n".join(lines))
    return bank, test_neighbors


def metric_line(label, values):
    return f"| {label} | " + " | ".join(f"{values[key]:.3f}" for key in TARGETS) + " |"


def analyze(device):
    z = np.load(CACHE, allow_pickle=False)
    assert z.shape == (FRAME_COUNT, WIDTH) and z.dtype == np.float16 and np.isfinite(z).all()
    labels, groups, rows = replay_labels()
    x = z.astype(np.float64)
    fit_x = x[rows["fit"]]
    scale = fit_x.std(axis=0)
    assert (scale > 0).all()
    x = (x - fit_x.mean(axis=0)) / scale
    split = {name: {"episode_ids": ids.tolist(), "frames": len(rows[name])} for name, ids in groups.items()}
    test = labels[rows["test"]]
    mean = np.broadcast_to(labels[rows["fit"]].mean(axis=0), test.shape)
    pred, info = ridge(x, labels, rows)
    results = {"split_seed": 2001, "split": split, "mean_test_rmse": rmse(mean, test),
               "ridge": {**info, "test_rmse": rmse(pred, test)}}
    save_result("probes", results)
    print("Ridge", results["ridge"], flush=True)
    pred, info = mlp(x, labels, rows, device, (256, 256), 160)
    results["mlp"] = {**info, "test_rmse": rmse(pred, test)}
    winners = {key: min(("ridge", "mlp"), key=lambda name: results[name]["test_rmse"][key]) for key in TARGETS}
    best = {key: results[name]["test_rmse"][key] for key, name in winners.items()}
    failed = [key for key, value in best.items() if value > 10]
    results.update({"lowest_test_rmse": best, "lowest_test_rmse_probe": winners, "failed_targets": failed})
    save_result("probes", results)
    count = ", ".join(f"{name} {len(grp)} episodes / {len(rows[name]):,} frames" for name, grp in groups.items())
    lines = [
        "## Registered probes", "", f"Split sizes were {count}.", "",
        "| Model | Agent XY RMSE (px) | Block XY RMSE (px) | Block orientation RMSE (°) |",
        "|---|---:|---:|---:|",
        metric_line("Fit mean", results["mean_test_rmse"]),
        metric_line(f"Ridge (alpha {results['ridge']['alpha']})", results["ridge"]["test_rmse"]),
        metric_line(f"MLP (epoch {results['mlp']['best_epoch']})", results["mlp"]["test_rmse"]),
    ]
    append_report("\n".join(lines))
    bank, neighbors = describe(z, rows, device)
    if failed:
        print("Running failure controls for", failed, flush=True)
        random = np.random.Generator(np.random.PCG64(2003)).choice(bank, size=len(test), replace=True)
        control = {}
        for name, ids in (("latent_1nn", neighbors), ("random_bank_frame", random)):
            error = physical_errors(labels[ids], test)
            near = (error[:, 1] <= 10) & (np.abs(error[:, 2]) <= 10)
            control[name] = {"test_rmse": rmse(labels[ids], test), "block_pose_within_both_thresholds": float(near.mean())}
        controls = {"same_render": control, "random_control_seed": 2003}
        save_result("controls", controls)
        pred, info = mlp(x, labels, rows, device, (512, 512, 512), 240)
        controls["stronger_mlp"] = {**info, "test_rmse": rmse(pred, test)}
        save_result("controls", controls)
        lines = [
            "## Failure controls", "",
            "| Control | Agent XY RMSE (px) | Block XY RMSE (px) | Block orientation RMSE (°) |",
            "|---|---:|---:|---:|",
            metric_line(f"Stronger MLP (epoch {info['best_epoch']})", controls["stronger_mlp"]["test_rmse"]),
            metric_line("Same-render latent 1-NN", control["latent_1nn"]["test_rmse"]),
            metric_line("Random frame from the same bank", control["random_bank_frame"]["test_rmse"]), "",
            f"The latent neighbor was within both block thresholds on "
            f"{control['latent_1nn']['block_pose_within_both_thresholds']:.1%} of test frames. "
            f"Random bank frames met both thresholds on {control['random_bank_frame']['block_pose_within_both_thresholds']:.1%}.",
        ]
        append_report("\n".join(lines))
    return "FAILED (" + ", ".join(failed) + ")" if failed else "GATE PASSED"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", "encode", "analyze"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        free_bytes(ROOT)
        if args.stage in ("all", "encode"):
            encode(device)
        if args.stage in ("all", "analyze"):
            verdict = analyze(device)
            save_result("verdict", {"verdict": verdict})
            append_report(f"## Verdict\n\n**{verdict}**")
            print(verdict, flush=True)
    except Exception as failure:
        verdict = f"INCONCLUSIVE ({type(failure).__name__}: {failure})"
        append_report(f"## Run stopped\n\n**{verdict}**")
        save_result("verdict", {"verdict": verdict})
        raise


if __name__ == "__main__":
    main()
