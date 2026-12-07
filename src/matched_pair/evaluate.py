"""Fit frozen readouts and select checkpoints on named validation episodes."""
from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..diamond_probe import CONTEXT, RESET_LEAD, Tracker, endpoint, model_rgb, track_stack
from .data import Corpus, LAWS, file_hash, rgb_tensor
from .models import DEFAULT_DIAMOND, Dynamics, diamond_modules, optimizer_groups
from .train import Config, optimizer, run_lock, save_atomic, setup, synchronize, torch_stream


LEADS = (8, 16)
READOUT_STEPS = 10_000
READOUT_SEED = 32051


class RGBReadout(nn.Module):
    def __init__(self):
        super().__init__()
        modules = []
        for c_in, c_out in zip((16, 64, 32), (64, 32, 16)):
            modules.extend((nn.Upsample(scale_factor=2, mode="nearest"),
                            nn.Conv2d(c_in, c_out, 3, padding=1), nn.SiLU()))
        self.net = nn.Sequential(*modules, nn.Conv2d(16, 3, 3, padding=1), nn.Tanh())

    def forward(self, latents):
        return self.net(latents)


def coordinate_readout(count):
    return nn.Sequential(nn.Flatten(), nn.Linear(16 * 8 * 8, 128), nn.SiLU(), nn.Linear(128, count * 3))


def load_dynamics(path, corpus, law, diamond, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    run = state["signature"]
    blocks, inner, source = diamond_modules(diamond)
    if run["corpus"] != corpus.digest or run["law"] != law or run["smoke"] or run["diamond"] != source:
        raise ValueError(f"Checkpoint provenance differs from data or DIAMOND source: {path}")
    model = Dynamics(run["architecture"], len(corpus.actions), blocks, inner)
    model.load_state_dict(state["dynamics"])
    return model.to(device).eval().requires_grad_(False), run, state["updates"]


def training_frames(corpus, generator, step, batch):
    # Uniform over real frames, including the final observation of each train game.
    endpoints = np.cumsum([entry["decisions"] + 1 for _, entry in corpus.entries])
    indices = np.random.default_rng(generator + step).integers(endpoints[-1], size=batch)
    episodes = np.searchsorted(endpoints, indices, side="right")
    starts = np.concatenate(([0], endpoints[:-1]))
    return np.stack([corpus.episode(int(episode))["rgb"][i - starts[episode]] for i, episode in zip(indices, episodes)])


def readout_step(corpus, dynamics, decoder, objects, tracker, opt, step, batch, device):
    raw = training_frames(corpus, READOUT_SEED, step, batch)
    images = rgb_tensor(raw).to(device)
    with torch.no_grad():
        latents = dynamics.encode(images[:, None])[:, 0]
    opt.zero_grad(set_to_none=True)
    rgb_loss = F.mse_loss(decoder(latents), images)
    # Targets come from the frozen tracker on real training RGB only.
    locations = np.stack([tracker.points(frame) for frame in raw])
    visible = torch.from_numpy(np.isfinite(locations).all(-1)).to(device)
    xy = torch.from_numpy(np.nan_to_num((locations - 32) / 32).astype(np.float32)).to(device)
    coords = objects(latents).reshape(len(images), len(tracker.names), 3)
    object_loss = F.binary_cross_entropy_with_logits(coords[..., 2], visible.float())
    object_loss += ((coords[..., :2] - xy).square() * visible[..., None]).sum() / (2 * visible.sum()).clamp_min(1)
    (rgb_loss + object_loss).backward()
    opt.step()
    return rgb_loss.item(), object_loss.item()


def fit_readouts(args, corpus, tracker, dynamics, device, checkpoint_hash, *, profile=False):
    if not dynamics.latent:
        raise ValueError("Readout fitting requires a latent checkpoint")
    torch.random.default_generator.manual_seed(READOUT_SEED)
    decoder, objects = RGBReadout().to(device), coordinate_readout(len(tracker.names)).to(device)
    opt = optimizer(optimizer_groups(decoder, 3e-4) + optimizer_groups(objects, 3e-4))
    if profile:
        readout_step(corpus, dynamics, decoder, objects, tracker, opt, 0, 64, device)
        synchronize(device)
        started = time.perf_counter()
        losses = readout_step(corpus, dynamics, decoder, objects, tracker, opt, 1, 64, device)
        synchronize(device)
        return dict(batch=64, readout_seconds=time.perf_counter() - started, readout_losses=losses)
    target = args.output / "readout.pt"
    signature = dict(checkpoint=checkpoint_hash, corpus=corpus.digest, tracker=file_hash(args.palette),
                     seed=READOUT_SEED, device=str(device), steps=READOUT_STEPS, batch=64)
    with run_lock(args.output):
        start = 0
        if args.resume:
            state = torch.load(target, map_location="cpu", weights_only=True)
            if state["signature"] != signature:
                raise ValueError("Readout provenance changed")
            start = state["step"]
            decoder.load_state_dict(state["rgb"])
            objects.load_state_dict(state["objects"])
            opt.load_state_dict(state["optimizer"])
        elif target.exists():
            raise ValueError("Readout output exists. Use --resume or a new directory.")
        for step in range(start + 1, READOUT_STEPS + 1):
            loss = readout_step(corpus, dynamics, decoder, objects, tracker, opt, step, 64, device)
            if step == 1 or step % 250 == 0:
                print(f"readout step {step} RGB MSE {loss[0]:.6f}, object loss {loss[1]:.6f}", flush=True)
            if step % 250 == 0 or step == READOUT_STEPS:
                save_atomic(target, dict(signature=signature, step=step, rgb=decoder.state_dict(),
                                         objects=objects.state_dict(), optimizer=opt.state_dict()))
    return target


def load_readouts(path, checkpoint, corpus, palette, tracker, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(checkpoint=file_hash(checkpoint), corpus=corpus.digest, tracker=file_hash(palette))
    if state["step"] != READOUT_STEPS or any(state["signature"][k] != v for k, v in expected.items()):
        raise ValueError(f"Readout is incomplete or belongs to different inputs: {path}")
    decoder, objects = RGBReadout(), coordinate_readout(len(tracker.names))
    decoder.load_state_dict(state["rgb"])
    objects.load_state_dict(state["objects"])
    return tuple(model.to(device).eval().requires_grad_(False) for model in (decoder, objects))


def validation_windows(corpus, path, law):
    fixtures = json.loads(path.read_text())
    if fixtures["corpus_sha256"] != corpus.digest or fixtures["law"] != law:
        raise ValueError("Validation fixture list belongs to a different corpus or law")
    records = fixtures["anchors"]
    if len(records) != 128 or len({row["episode_id"] for row in records}) != 128:
        raise ValueError("Validation requires the same 128 independent episode anchors for each checkpoint")
    indices = {entry["id"]: index for index, (_, entry) in enumerate(corpus.entries)}
    for row in records:
        start = row["start"]
        data = corpus.episode(indices[row["episode_id"]])
        if type(start) is not int or start < 0:
            raise ValueError(f"Invalid validation anchor: {row}")
        stop = start + 4 + 32 - 1
        if stop > len(data["actions"]):
            raise ValueError(f"Invalid validation anchor: {row}")
        for boundary in ("terminated", "truncated", "life_loss"):
            if data[boundary][max(0, start - 1):stop].any():
                raise ValueError(f"Validation window touches a boundary: {row}")
        yield data["rgb"][start:stop + 1], data["actions"][start:stop]


def sample_transition(model, history, commands, index, lead, start, device, *, steps=3, churn=0.0):
    offset = lead - 1
    actions = commands[offset:offset + CONTEXT].expand(len(history), -1).contiguous()
    rng = torch_stream(32050, f"validation/{index}/{start}", lead, device)
    return model.sample(history, actions, rng, steps=steps, churn=churn)


@torch.inference_mode()
def fixed_rollout(model, decoder, frames, actions, index, device, leads=LEADS, members=8, chunk=4, churn=0.0):
    history = model.encode(rgb_tensor(np.array(frames[:CONTEXT]))[None].to(device))
    commands = torch.from_numpy(np.array(actions, dtype=np.int64)).to(device)
    members_rgb = []
    for start in range(0, members, chunk):
        count = min(chunk, members - start)
        current = history.expand(count, -1, -1, -1, -1).contiguous()
        predictions = []
        for lead in range(1, max(leads) + 1):
            nxt = sample_transition(model, current, commands, index, lead, start, device, churn=churn)
            if lead in leads:
                predictions.append((decoder(nxt) if decoder is not None else nxt).cpu().numpy())
            current = torch.cat((current[:, 1:], nxt[:, None]), dim=1)
        members_rgb.append(np.stack(predictions, axis=1))
    return np.concatenate(members_rgb)


@torch.inference_mode()
def validation_score(corpus, path, law, model, readouts, tracker, device):
    rows, floor_rows, growth_rows, coordinate_rows = [], [], [], []
    decoder, objects = readouts if readouts is not None else (None, None)
    for index, (frames, actions) in enumerate(validation_windows(corpus, path, law)):
        predicted = fixed_rollout(model, decoder, frames, actions, index, device)
        target_rgb = np.array(frames[np.asarray(LEADS) + CONTEXT - 1])
        truth = rgb_tensor(target_rgb)
        scored = endpoint(predicted, truth.numpy(), tracker)
        physical = scored["obj_member"].mean(0)
        rows.append([physical, scored["pixel_member"].mean(0)])
        if decoder is not None:
            latent_truth = model.encode(truth[None].to(device))[0]
            oracle = decoder(latent_truth).cpu().numpy()
            scored = endpoint(oracle[None], truth.numpy(), tracker)
            floor_physical = scored["obj_member"][0]
            floor_rows.append([floor_physical, scored["pixel_member"][0]])
            growth_rows.append(physical - floor_physical)
            coords = objects(latent_truth).reshape(len(LEADS), len(tracker.names), 3).cpu().numpy()
            found = np.where(coords[..., 2, None] >= 0, 32 + 32 * coords[..., :2], np.nan)
            expected = np.stack([tracker.points(frame) for frame in target_rgb])
            coordinate_rows.append(np.square(tracker.encode(found) - tracker.encode(expected)).sum(-1))
    physical, pixel = np.mean(rows, axis=0).tolist()
    result = dict(leads=LEADS, nfe_per_anchor=max(LEADS) * 8 * 3, anchors=len(rows),
                  physical_member_mean=physical, pixel_member_mean=pixel, selection_score=sum(physical))
    if floor_rows:
        floor_physical, floor_pixel = np.mean(floor_rows, axis=0).tolist()
        growth = np.mean(growth_rows, axis=0)
        result.update(readout_floor_physical_mean=floor_physical, readout_floor_pixel_mean=floor_pixel,
                      physical_growth_over_floor=growth.tolist(),
                      physical_growth_over_floor_h16_minus_h8=float(growth[1] - growth[0]),
                      oracle_physical_member_mean=floor_physical, oracle_pixel_member_mean=floor_pixel)
        result["coordinate_oracle_physical_mean"] = np.mean(coordinate_rows, axis=0).tolist()
    return result


@torch.inference_mode()
def sampler_disagreement(model, decoder, frames, actions, tracker, index, device, members):
    real = model.encode(rgb_tensor(np.array(frames[:RESET_LEAD + CONTEXT - 1]))[None].to(device))
    commands = torch.from_numpy(np.array(actions, dtype=np.int64)).to(device)
    generated = real[:, :CONTEXT].expand(members, -1, -1, -1, -1).contiguous()
    for lead in range(1, RESET_LEAD):
        nxt = sample_transition(model, generated, commands, index, lead, 0, device)
        generated = torch.cat((generated[:, 1:], nxt[:, None]), dim=1)
    real = real[:, -CONTEXT:].expand_as(generated).contiguous()
    scores = {}
    for name, history in (("truth", real), ("generated", generated)):
        # Recreate the stream on each call so both Euler grids start from identical noise.
        k3 = sample_transition(model, history, commands, index, RESET_LEAD, 0, device)
        k20 = sample_transition(model, history, commands, index, RESET_LEAD, 0, device, steps=20)
        rgb = torch.stack((decoder(k3), decoder(k20))).cpu().numpy()
        coords = track_stack(model_rgb(rgb), tracker)
        points = tracker.encode(coords)
        scores[name] = dict(
            latent_mse=(k3 - k20).square().mean().item(),
            pixel_mse=np.square((rgb[0] - rgb[1]) * 0.5).mean(),
            physical_mse=np.square(points[0] - points[1]).sum(-1).mean(),
            visibility=np.isfinite(coords).all(-1).mean(axis=1),
        )
    return scores


def sampler_check(args, corpus, tracker, device):
    model, _, step = load_dynamics(args.checkpoint, corpus, args.law, args.diamond, device)
    if not model.latent:
        raise ValueError("Sampler check requires a latent checkpoint")
    decoder, _ = load_readouts(args.readout, args.checkpoint, corpus, args.palette, tracker, device)
    members = 4
    windows = islice(validation_windows(corpus, args.anchors, args.law), 32)
    rows = [sampler_disagreement(model, decoder, frames, actions, tracker, index, device, members)
            for index, (frames, actions) in enumerate(windows)]
    scores = {}
    for context in ("truth", "generated"):
        scores[context] = {f"{metric}_rms": float(np.sqrt(np.mean([row[context][f"{metric}_mse"] for row in rows])))
                           for metric in ("physical", "pixel", "latent")}
        scores[context]["visibility_by_k"] = np.mean([row[context]["visibility"] for row in rows], axis=0).tolist()
    result = dict(law=args.law, step=step, lead=RESET_LEAD, anchors=len(rows), members=members, order="Euler",
                  k=[3, 20], rho=7, churn=0, same_initial_noise=True, object_order=tracker.names, scores=scores,
                  nfe_per_anchor=members * (3 * (RESET_LEAD - 1) + 2 * (3 + 20)),
                  corpus_sha256=corpus.digest, anchors_sha256=file_hash(args.anchors),
                  checkpoint_sha256=file_hash(args.checkpoint), readout_sha256=file_hash(args.readout),
                  palette_sha256=file_hash(args.palette))
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


def select(args, corpus, tracker, device):
    candidates = json.loads(args.candidates.read_text())
    if len(candidates) != 8:
        raise ValueError("Expected all eight scheduled checkpoint candidates")
    if args.output.exists():
        raise ValueError("Choose a new selection output file")
    records, identity = [], None
    for candidate in candidates:
        root = args.candidates.resolve().parent
        path = root / candidate["checkpoint"]
        dynamics, run, step = load_dynamics(path, corpus, args.law, args.diamond, device)
        if identity is None:
            identity = run
        if run != identity or step not in range(50_000, 400_001, 50_000) or any(r["step"] == step for r in records):
            raise ValueError("Candidates must be the eight scheduled snapshots from one training cell")
        readouts = None
        if dynamics.latent:
            readouts = load_readouts(root / candidate["readout"], path, corpus, args.palette, tracker, device)
        started = time.perf_counter()
        stats = validation_score(corpus, args.anchors, args.law, dynamics, readouts, tracker, device)
        records.append(dict(checkpoint=str(path), step=step, seconds=time.perf_counter() - started, **stats))
        print(json.dumps(records[-1], allow_nan=False), flush=True)
    best = min(records, key=lambda record: (record["selection_score"], record["step"]))
    result = dict(selected=best["checkpoint"], selected_step=best["step"], candidates=sorted(records, key=lambda r: r["step"]),
                  law=args.law, corpus_sha256=corpus.digest, anchors_sha256=file_hash(args.anchors),
                  palette_sha256=file_hash(args.palette), sampler=dict(steps=3, order="Euler", rho=7, churn=0))
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


def profile(args, corpus, tracker, dynamics, device, checkpoint_hash):
    episode, start = corpus.dynamics_starts[0]
    data = corpus.episode(int(episode))
    frames, actions = data["rgb"][start:start + 6], data["actions"][start:start + 5]
    fixed_rollout(dynamics, None, frames, actions, 0, device, leads=(2,))
    synchronize(device)
    started = time.perf_counter()
    fixed_rollout(dynamics, None, frames, actions, 0, device, leads=(2,))
    synchronize(device)
    result = dict(rollout_seconds=time.perf_counter() - started, rollout_nfe=2 * 8 * 3, rollout_members=8, rollout_leads=2)
    if dynamics.latent:
        result.update(fit_readouts(args, corpus, tracker, dynamics, device, checkpoint_hash, profile=True))
    print(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("readout", "select", "profile", "sampler-check"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--law", choices=LAWS, required=True)
    parser.add_argument("--palette", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--diamond", type=Path, default=DEFAULT_DIAMOND)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--readout", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage == "select" and not all((args.anchors, args.candidates, args.output)):
        parser.error("select requires --anchors, --candidates and --output")
    if args.stage == "sampler-check" and not all((args.checkpoint, args.readout, args.anchors, args.output)):
        parser.error("sampler-check requires --checkpoint, --readout, --anchors and --output")
    if args.stage != "select" and not args.checkpoint:
        parser.error("readout and profile require --checkpoint")
    if args.stage == "readout" and not args.output:
        parser.error("readout requires --output")
    device = torch.device(args.device)
    tracker = Tracker(json.loads(args.palette.read_text()), "Breakout")
    setup(device, READOUT_SEED, Config(precision="fp32"))
    corpus = Corpus(args.manifest, args.law, "validation" if args.stage in ("select", "sampler-check") else "train")
    if args.stage == "select":
        select(args, corpus, tracker, device)
    elif args.stage == "sampler-check":
        sampler_check(args, corpus, tracker, device)
    else:
        dynamics, _, _ = load_dynamics(args.checkpoint, corpus, args.law, args.diamond, device)
        entry = fit_readouts if args.stage == "readout" else profile
        entry(args, corpus, tracker, dynamics, device, file_hash(args.checkpoint))


if __name__ == "__main__":
    main()
