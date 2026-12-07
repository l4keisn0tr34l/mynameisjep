"""Read-only corpus access by full-game episode, with separate split indexes."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ARRAYS = ("rgb", "actions", "reward", "terminated", "truncated", "life_loss")
LAWS = ("fixed", "random")
SPLITS = ("train", "validation", "test")
SEQ = 19
BURN = 4


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def rgb_tensor(array):
    return torch.from_numpy(array).movedim(-1, -3).contiguous().float().div_(127.5).sub_(1)


class Corpus:
    def __init__(self, manifest, law, split="train"):
        path = Path(manifest).resolve()
        self.root = path.parent
        self.digest = file_hash(path)
        spec = json.loads(path.read_text())
        if spec["format"] != 1 or spec["game"] != "Breakout" or spec["root_seed"] != 32050:
            raise ValueError("Expected version 1 Breakout corpus, collection root 32050")
        self.actions = spec["actions"]
        if self.actions != ["NOOP", "FIRE", "RIGHT", "LEFT"]:
            raise ValueError("Unexpected minimal Breakout action order")
        self.entries = []
        self.verified = set()
        self.cache = OrderedDict()
        known_paths = set()
        for partition in LAWS:
            ids, seeds = set(), set()
            for name in SPLITS:
                entries = spec["partitions"][partition][name]
                if not entries:
                    raise ValueError(f"Missing {partition}/{name} episodes")
                for entry in entries:
                    directory = (self.root / entry["path"]).resolve()
                    if (directory in known_paths or entry["id"] in ids or entry["seed"] in seeds
                            or not directory.is_relative_to(self.root)):
                        raise ValueError("Duplicate corpus path, episode ID or reset seed, or path outside corpus")
                    known_paths.add(directory)
                    ids.add(entry["id"])
                    seeds.add(entry["seed"])
                    if partition == law and name == split:
                        self.entries.append((directory, entry))
        self.dynamics_starts, self.auxiliary_starts = self.index_starts()

    def episode(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        directory, entry = self.entries[index]
        files = {name: directory / f"{name}.npy" for name in ARRAYS}
        if index not in self.verified:
            for name, path in files.items():
                if file_hash(path) != entry["sha256"][name]:
                    raise ValueError(f"Corpus checksum mismatch: {path}")
            self.verified.add(index)
        arrays = {name: np.load(path, mmap_mode="r", allow_pickle=False) for name, path in files.items()}
        n = entry["decisions"]
        if arrays["rgb"].shape != (n + 1, 64, 64, 3) or arrays["rgb"].dtype != np.uint8:
            raise ValueError(f"Invalid RGB8 observations in {directory}")
        if any(arrays[name].shape != (n,) for name in ARRAYS[1:]):
            raise ValueError(f"Transition fields disagree with decision count in {directory}")
        actions = arrays["actions"]
        if actions.dtype.kind not in "iu" or np.any((actions < 0) | (actions >= len(self.actions))):
            raise ValueError(f"Invalid action indices in {directory}")
        if arrays["reward"].dtype.kind not in "iuf" or not np.isfinite(arrays["reward"]).all():
            raise ValueError(f"Invalid raw rewards in {directory}")
        if any(arrays[name].dtype != np.bool_ for name in ARRAYS[3:]):
            raise ValueError(f"Boundary flags must be boolean in {directory}")
        finished = arrays["terminated"] | arrays["truncated"]
        if not finished[-1] or finished[:-1].any():
            raise ValueError(f"Expected one complete full game in {directory}")
        self.cache[index] = arrays
        if len(self.cache) > 32:
            self.cache.popitem(last=False)
        return arrays

    def index_starts(self):
        dynamics, auxiliary = [], []
        for episode in range(len(self.entries)):
            record = self.episode(episode)
            boundary = record["terminated"] | record["truncated"] | record["life_loss"]
            # Six observations, five actions. Exclude the incoming life-loss frame too.
            prefix = np.concatenate(([0], boundary.cumsum(dtype=np.int64)))
            for start in range(len(boundary) - 4):
                if prefix[start + 5] == prefix[max(0, start - 1)]:
                    dynamics.append((episode, start))
            segment_start = 0
            for boundary_step in np.flatnonzero(boundary):
                stop = int(boundary_step) + 1
                supervised_stop = stop - int(record["truncated"][stop - 1])
                auxiliary.extend((episode, start, stop) for start in range(segment_start, supervised_stop - BURN))
                segment_start = stop
        return np.asarray(dynamics, dtype=np.int64).reshape(-1, 2), np.asarray(auxiliary, dtype=np.int64).reshape(-1, 3)

    def dynamics(self, indices):
        frames, actions = [], []
        for episode, start in self.dynamics_starts[indices]:
            data = self.episode(int(episode))
            frames.append(data["rgb"][start:start + 6])
            actions.append(data["actions"][start:start + 5])
        return rgb_tensor(np.stack(frames)), torch.from_numpy(np.asarray(actions, dtype=np.int64))

    def auxiliary(self, indices):
        b = len(indices)
        frames = np.zeros((b, SEQ + 1, 64, 64, 3), dtype=np.uint8)
        actions, reward, end = (np.zeros((b, SEQ), dtype=np.int64) for _ in range(3))
        mask = np.zeros((b, SEQ), dtype=np.bool_)
        for i, (episode, start, stop) in enumerate(self.auxiliary_starts[indices]):
            data = self.episode(int(episode))
            n = min(SEQ, stop - start)
            take = slice(start, start + n)
            frames[i, :n + 1] = data["rgb"][start:start + n + 1]
            actions[i, :n] = data["actions"][take]
            reward[i, :n] = np.sign(data["reward"][take]).astype(np.int64) + 1
            end[i, :n] = data["terminated"][take] | data["life_loss"][take]
            mask[i, BURN:n] = ~data["truncated"][start + BURN:start + n]
        return (rgb_tensor(frames), *map(torch.from_numpy, (actions, reward, end, mask)))


class RandomReplay:
    actions = ["NOOP", "FIRE", "RIGHT", "LEFT"]
    digest = "synthetic-rgb-v1"

    def __init__(self):
        rng = np.random.default_rng(32050)
        self.frames = rng.integers(256, size=(12, SEQ + 1, 64, 64, 3), dtype=np.uint8)
        self.commands = rng.integers(4, size=(12, SEQ), dtype=np.int64)
        self.rewards = rng.integers(3, size=(12, SEQ), dtype=np.int64)
        self.dynamics_starts = self.auxiliary_starts = np.arange(len(self.frames))
        self.mask = np.ones((12, SEQ), dtype=np.bool_)
        self.mask[:, :BURN] = False
        self.mask[::2, -2:] = False

    def dynamics(self, indices):
        return rgb_tensor(self.frames[indices, :6]), torch.from_numpy(self.commands[indices, :5])

    def auxiliary(self, indices):
        ends = np.zeros((len(indices), SEQ), dtype=np.int64)
        ends[:, -1] = 1
        return (rgb_tensor(self.frames[indices]), *map(torch.from_numpy, (
            self.commands[indices], self.rewards[indices], ends, self.mask[indices]
        )))
