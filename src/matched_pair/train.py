"""Train one offline matched-pair cell. The smoke entry point is CPU-only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import Corpus, LAWS, RandomReplay
from .models import DEFAULT_DIAMOND, Dynamics, RewardEnd, diamond_modules, optimizer_groups


@dataclass(frozen=True)
class Config:
    updates: int = 400_000
    windows: int = 16
    micro_windows: int = 2
    aux_sequences: int = 32
    micro_aux: int = 2
    aux_every: int = 4
    warmup: int = 1000
    aux_warmup: int = 100
    checkpoint_every: int = 50_000
    latest_every: int = 1000
    log_every: int = 100
    precision: str = "bf16"
    cpu_threads: int = 2

    @classmethod
    def load(cls, path):
        config = cls(**json.loads(path.read_text())) if path else cls()
        for name, value in vars(config).items():
            if name != "precision" and (type(value) is not int or value < 1):
                raise ValueError(f"Expected positive integer for {name}")
        if config.precision not in ("fp32", "bf16"):
            raise ValueError("Precision must be fp32 or bf16")
        return config


def keyed_seed(seed, purpose, step):
    return int.from_bytes(hashlib.blake2b(f"{seed}/{purpose}/{step}".encode(), digest_size=8).digest(), "little")


def torch_stream(seed, purpose, step, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(keyed_seed(seed, purpose, step))
    return generator


def setup(device, seed, config):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.random.default_generator.manual_seed(keyed_seed(seed, "initialization", 0))
    torch.use_deterministic_algorithms(True)
    if device.type == "cpu":
        torch.set_num_threads(config.cpu_threads)
        if config.precision != "fp32":
            raise ValueError("Set precision to fp32 for CPU training")
    elif device.type == "cuda":
        with torch.cuda.device(device):
            if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
                raise ValueError("BF16 unsupported. Use a separately named FP32 run for both compared cells.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    else:
        raise ValueError("Use cpu or cuda[:index]")


def autocast(device, config):
    return torch.autocast(device.type, dtype=torch.bfloat16) if config.precision == "bf16" else nullcontext()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def optimizer(groups):
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, foreach=False)


def warmup(opt, update, steps):
    for group in opt.param_groups:
        group["lr"] = group["peak_lr"] * min(update / steps, 1.0)


def noise_for(dynamics, n, seed, update, device):
    side = 8 if dynamics.latent else 64
    c = dynamics.channels
    for lead in range(2):
        sigma = torch.randn(n, device=device, generator=torch_stream(seed, f"sigma/{lead}", update, device))
        sigma = (sigma * 1.2 - 0.4).exp().clamp_(0.002, 20)
        eps = torch.randn((n, c, side, side), device=device,
                          generator=torch_stream(seed, f"noise/{lead}", update, device))
        offset = torch.randn((n, c, 1, 1), device=device,
                             generator=torch_stream(seed, f"offset/{lead}", update, device))
        yield sigma, eps, offset


def save_atomic(path, state):
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def grad_norm(gradients):
    return torch.stack([grad.square().sum() for grad in gradients]).sum().sqrt()


class Trainer:
    def __init__(self, architecture, law, seed, device, config, replay, diamond, smoke=False):
        setup(device, seed, config)
        blocks, inner, source_hash = diamond_modules(diamond)
        self.device, self.config, self.seed, self.replay, self.smoke = device, config, seed, replay, smoke
        if len(replay.dynamics_starts) == 0 or len(replay.auxiliary_starts) == 0:
            raise ValueError("Training split needs both eligible paired windows and auxiliary sequences")
        self.dynamics = Dynamics(architecture, len(replay.actions), blocks, inner, smoke).to(device)
        self.aux = RewardEnd(self.dynamics, len(replay.actions), blocks, smoke).to(device)
        self.encoder_params = list(self.dynamics.encoder.parameters()) if self.dynamics.latent else []
        groups = optimizer_groups(self.dynamics.net, 1e-4)
        if self.encoder_params:
            groups += optimizer_groups(self.dynamics.encoder, 3e-5)
        self.opt = optimizer(groups)
        self.aux_opt = optimizer(optimizer_groups(self.aux, 1e-4))
        self.updates = self.switches = self.aux_updates = 0
        self.batch_hash = "0" * 64
        self.signature = dict(
            format=1, architecture=architecture, law=law, seed=seed, device=str(device), config=vars(config),
            corpus=replay.digest, diamond=source_hash, smoke=smoke,
            torch=str(torch.__version__), numpy=np.__version__,
        )

    def indices(self, purpose, update, n, size):
        return np.random.default_rng(keyed_seed(self.seed, purpose, update)).integers(n, size=size)

    def dynamics_backprop(self, batch, update, switched, audit):
        cfg = self.config
        noise = tuple(noise_for(self.dynamics, cfg.windows, self.seed, update, self.device))
        loss_sum = torch.zeros((), device=self.device)
        clamp_sums = torch.zeros((2, 2), device=self.device)
        for start in range(0, cfg.windows, cfg.micro_windows):
            take = slice(start, start + cfg.micro_windows)
            frames, actions = (tensor[take].to(self.device) for tensor in batch)
            sampled_noise = tuple(tuple(tensor[take] for tensor in transition) for transition in noise)
            weight = len(frames) / cfg.windows
            with autocast(self.device, cfg):
                loss, enc, den = self.dynamics.paired_loss(frames, actions, sampled_noise, switched, audit=audit)
            (weight * loss).backward()
            loss_sum += weight * loss.detach()
            if self.dynamics.latent:
                encoder_mean_square = sum(moment * count for moment, count in enc) / sum(count for _, count in enc)
                clamp_sums += weight * torch.stack([encoder_mean_square, torch.stack(den).mean(0)])
        return loss_sum, clamp_sums

    def aux_backprop(self, batch):
        cfg = self.config
        valid = int(batch[-1].sum())
        assert valid
        totals = torch.zeros(2, device=self.device)
        for start in range(0, cfg.aux_sequences, cfg.micro_aux):
            take = slice(start, start + cfg.micro_aux)
            frames, actions, rewards, ends, mask = (tensor[take].to(self.device) for tensor in batch)
            with autocast(self.device, cfg):
                logits = self.aux(self.dynamics.encode(frames), actions)
            reward_loss = F.cross_entropy(logits[..., :3].flatten(0, 1), rewards.flatten(), reduction="none")
            end_loss = F.cross_entropy(logits[..., 3:].flatten(0, 1), ends.flatten(), reduction="none")
            losses = torch.stack([reward_loss, end_loss]).mul(mask.flatten()).sum(-1) / valid
            losses.sum().backward()
            totals += losses.detach()
        return totals

    def step(self, measure=False, observe=True):
        cfg = self.config
        update = self.updates + 1
        with_aux = update % cfg.aux_every == 0
        switch = self.dynamics.latent and np.random.default_rng(keyed_seed(self.seed, "switch", update)).random() < 0.5
        if measure:
            synchronize(self.device)
        started = time.perf_counter()
        indices = self.indices("dynamics-batch", update, len(self.replay.dynamics_starts), cfg.windows)
        batch = self.replay.dynamics(indices)
        self.batch_hash = hashlib.sha256(bytes.fromhex(self.batch_hash) + indices.astype("<i8").tobytes()).hexdigest()
        aux_batch = None
        aux_data_seconds = 0.0
        if with_aux:
            aux_started = time.perf_counter()
            aux_indices = self.indices("aux-batch", self.aux_updates + 1,
                                       len(self.replay.auxiliary_starts), cfg.aux_sequences)
            aux_batch = self.replay.auxiliary(aux_indices)
            aux_data_seconds = time.perf_counter() - aux_started
        data_seconds = time.perf_counter() - started

        self.opt.zero_grad(set_to_none=True)
        dynamics_loss, clamp_sums = self.dynamics_backprop(batch, update, switch, audit=self.smoke or measure)
        dyn_grad = aux_grad = None
        if measure and self.encoder_params:
            before = [p.grad.detach().clone() for p in self.encoder_params]
            dyn_grad = grad_norm(before)
        aux_loss = None
        aux_seconds = 0.0
        if with_aux:
            if measure:
                synchronize(self.device)
            aux_started = time.perf_counter()
            self.aux_opt.zero_grad(set_to_none=True)
            aux_loss = self.aux_backprop(aux_batch)
            if measure and self.encoder_params:
                aux_grad = grad_norm([p.grad.detach() - old for p, old in zip(self.encoder_params, before)])
            torch.nn.utils.clip_grad_norm_(self.aux.parameters(), 100, error_if_nonfinite=True)
            self.aux_updates += 1
            warmup(self.aux_opt, self.aux_updates, cfg.aux_warmup)
            self.aux_opt.step()
            if measure:
                synchronize(self.device)
                aux_seconds = time.perf_counter() - aux_started + aux_data_seconds
        torch.nn.utils.clip_grad_norm_(self.dynamics.parameters(), 1, error_if_nonfinite=True)
        warmup(self.opt, update, cfg.warmup)
        self.opt.step()
        self.updates = update
        self.switches += int(switch)
        if measure:
            synchronize(self.device)
        elapsed = time.perf_counter() - started
        if observe:
            aux_values = None if aux_loss is None else aux_loss.tolist()
            return {
                "step": update, "loss": dynamics_loss.item(), "aux_loss_reward_end": aux_values,
                "switch": bool(switch), "switched_total": self.switches, "aux_updates": self.aux_updates,
                "encoder_clamp_rms_and_denoiser_clamp_rms": clamp_sums.sqrt().tolist() if self.dynamics.latent else None,
                "encoder_grad_norm_dynamics": dyn_grad.item() if dyn_grad is not None else None,
                "encoder_grad_norm_aux": aux_grad.item() if aux_grad is not None else None,
                "data_seconds": data_seconds, "step_seconds": elapsed, "aux_incremental_seconds": aux_seconds,
            }

    def state(self):
        return dict(signature=self.signature, updates=self.updates, switches=self.switches,
                    aux_updates=self.aux_updates, batch_hash=self.batch_hash, dynamics=self.dynamics.state_dict(),
                    aux=self.aux.state_dict(), optimizer=self.opt.state_dict(), aux_optimizer=self.aux_opt.state_dict())

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if self.signature != state["signature"]:
            raise ValueError("Checkpoint inputs differ from this run")
        self.dynamics.load_state_dict(state["dynamics"])
        self.aux.load_state_dict(state["aux"])
        self.opt.load_state_dict(state["optimizer"])
        self.aux_opt.load_state_dict(state["aux_optimizer"])
        self.updates, self.switches, self.aux_updates = (state[key] for key in ("updates", "switches", "aux_updates"))
        self.batch_hash = state["batch_hash"]


def run_cell(trainer, output, until, resume, profile=False):
    cfg = trainer.config
    latest = output / "latest.pt"
    with run_lock(output):
        if resume:
            trainer.restore(latest)
        elif latest.exists() or any(output.glob("step-*.pt")):
            raise ValueError("Output already contains a run. Use --resume or choose a new output directory.")
        if not trainer.updates < until <= cfg.updates:
            raise ValueError("End update must follow the checkpoint and be within the configured budget.")
        timed = []
        next_profile_update = trainer.updates + 51
        for step in range(trainer.updates + 1, until + 1):
            measuring = profile and step >= next_profile_update
            if step == next_profile_update and measuring and trainer.device.type == "cuda":
                synchronize(trainer.device)
                torch.cuda.reset_peak_memory_stats(trainer.device)
            log = step in (1, until) or step % cfg.log_every == 0
            row = trainer.step(measure=measuring, observe=log or measuring)
            if log:
                print(json.dumps(row, allow_nan=False), flush=True)
            if measuring:
                timed.append(row)
            if step % cfg.checkpoint_every == 0:
                save_atomic(output / f"step-{step:06d}.pt", trainer.state())
            if step % cfg.latest_every == 0 or step == until:
                save_atomic(latest, trainer.state())
        if profile:
            profile_report(trainer, timed)
    return row


def profile_report(trainer, timed):
    plain = [r for r in timed if r["aux_loss_reward_end"] is None]
    auxiliary = [r for r in timed if r["aux_loss_reward_end"] is not None]
    mean = lambda rows, field: float(np.mean([row[field] for row in rows]))
    report = dict(
        profile_updates=len(timed), plain_updates=len(plain), auxiliary_updates=len(auxiliary),
        plain_seconds=mean(plain, "step_seconds"), with_aux_seconds=mean(auxiliary, "step_seconds"),
        aux_incremental_seconds=mean(auxiliary, "aux_incremental_seconds"),
        mean_data_stall_seconds=mean(timed, "data_seconds"),
        plain_transitions_per_second=2 * trainer.config.windows / mean(plain, "step_seconds"),
        transitions_per_second=2 * trainer.config.windows / mean(timed, "step_seconds"),
        switched_updates=sum(r["switch"] for r in timed),
        latent_stop_grad_checked_transitions=2 * trainer.config.windows * len(timed) if trainer.encoder_params else 0,
        first_middle_last=[timed[i] for i in (0, len(timed) // 2, -1)],
    )
    if trainer.encoder_params:
        report["mean_encoder_grad_dynamics"] = mean(timed, "encoder_grad_norm_dynamics")
        report["mean_encoder_grad_aux"] = mean(auxiliary, "encoder_grad_norm_aux")
    if trainer.device.type == "cuda":
        report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(trainer.device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(trainer.device))
    print(json.dumps(report, allow_nan=False), flush=True)


def run_smoke(diamond):
    config = replace(Config(), updates=20, windows=2, micro_windows=1, aux_sequences=2, micro_aux=1,
                     warmup=2, aux_warmup=2, log_every=10, precision="fp32")
    device = torch.device("cpu")
    replay = RandomReplay()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="matched-pair-smoke-") as tmp:
        hashes = set()
        for architecture in ("pixel", "latent"):
            before = time.perf_counter()
            create = lambda: Trainer(architecture, "fixed", 0, device, config, replay, diamond, smoke=True)
            directory = Path(tmp) / architecture
            run_cell(create(), directory, 10, resume=False)
            trainer = create()
            row = run_cell(trainer, directory, 20, resume=True)
            assert trainer.aux_updates == 5 and trainer.updates == 20
            if architecture == "latent":
                assert 0 < trainer.switches < trainer.updates
            frames, commands = replay.dynamics([0])
            with torch.inference_mode():
                history = trainer.dynamics.encode(frames[:, :4])
                sample = trainer.dynamics.sample(history, commands[:, :4], torch_stream(0, "smoke-rollout", 1, device))
                assert sample.shape == history[:, 0].shape and torch.isfinite(sample).all()
                assert sample.abs().max() <= (3 if architecture == "latent" else 1)
            hashes.add(trainer.batch_hash)
            print(f"smoke {architecture}: {trainer.updates} steps, {trainer.aux_updates} aux, "
                  f"{trainer.switches} switched, final loss {row['loss']:.6f}, "
                  f"resumed at 10, K=3 sample {tuple(sample.shape)}, {time.perf_counter() - before:.2f}s", flush=True)
        assert len(hashes) == 1
    print(f"smoke passed on CPU in {time.perf_counter() - started:.2f}s, matched batch order {hashes.pop()[:12]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--architecture", choices=("pixel", "latent"))
    parser.add_argument("--law", choices=LAWS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--diamond", type=Path, default=DEFAULT_DIAMOND)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--until", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile", action="store_true", help="50 warmup and 200 timed updates on fresh replay")
    args = parser.parse_args()
    if args.smoke:
        if args.device != "cpu" or args.profile or args.resume:
            parser.error("--smoke uses only CPU, its own temporary checkpoints, and built-in settings")
        run_smoke(args.diamond)
        return
    if not all((args.architecture, args.law, args.manifest, args.output)):
        parser.error("Training requires --architecture, --law, --manifest and --output")
    cfg = Config.load(args.config)
    if args.profile and (args.resume or args.until not in (None, 250) or cfg.aux_every != 4):
        parser.error("--profile requires a fresh run to update 250 and auxiliary frequency four")
    device = torch.device(args.device)
    replay = Corpus(args.manifest, args.law)
    trainer = Trainer(args.architecture, args.law, args.seed, device, cfg, replay, args.diamond)
    until = args.until if args.until is not None else (250 if args.profile else cfg.updates)
    run_cell(trainer, args.output, until, args.resume, args.profile)
    print(f"completed {trainer.updates} updates, ordered window digest {trainer.batch_hash}", flush=True)


if __name__ == "__main__":
    main()
