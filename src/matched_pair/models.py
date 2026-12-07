"""Offline EDM objectives built from the local DIAMOND model blocks."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import importlib
import sys
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_DIAMOND = Path("~/ext_repos/foundations/diamond")


def diamond_modules(root):
    """Load the native model modules without importing DIAMOND's online trainer."""
    model_dir = Path(root).expanduser().resolve() / "src/models"
    files = ["blocks.py", "diffusion/inner_model.py"]
    digest = hashlib.sha256(b"".join((model_dir / file).read_bytes() for file in files)).hexdigest()
    package = f"_matched_pair_diamond_{digest}"
    for name, path in ((package, model_dir), (f"{package}.diffusion", model_dir / "diffusion")):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
    return (
        importlib.import_module(f"{package}.blocks"),
        importlib.import_module(f"{package}.diffusion.inner_model"),
        digest,
    )


def clamp(z):
    return 3 * torch.tanh(z / 3)


class FrameEncoder(nn.Module):
    def __init__(self, blocks, smoke):
        super().__init__()
        widths = [8, 8, 8, 16] if smoke else [32, 32, 32, 16]
        self.stem = blocks.Conv3x3(3, widths[0])
        self.stages = nn.Sequential(*[
            nn.Sequential(
                blocks.SmallResBlock(c_in, c_out),
                nn.MaxPool2d(2) if i < 3 else nn.Identity(),
            )
            for i, (c_in, c_out) in enumerate(zip([widths[0], *widths[:-1]], widths))
        ])

    def forward(self, rgb, stats=None):
        raw = self.stages(self.stem(rgb.flatten(0, 1))).float()
        encoded = clamp(raw)
        if stats is not None:
            stats.append((clamp_rms(raw, encoded), len(raw)))
        return encoded.unflatten(0, rgb.shape[:2])


@torch.no_grad()
def clamp_rms(before, after):
    return torch.stack([before.float().square().mean(), after.float().square().mean()])


class Dynamics(nn.Module):
    def __init__(self, architecture, actions, blocks, inner, smoke=False):
        super().__init__()
        self.latent = architecture == "latent"
        self.channels = 16 if self.latent else 3
        self.sigma_data = 1.0 if self.latent else 0.5
        self.offset = 0.0 if self.latent else 0.3
        self.encoder = FrameEncoder(blocks, smoke) if self.latent else None
        widths = [16] if self.latent else [8, 8]
        if not smoke:
            widths = [160] if self.latent else [64] * 4
        depths = [1] * len(widths) if smoke or self.latent else [2] * 4
        self.net = inner.InnerModel(inner.InnerModelConfig(
            self.channels, 4, 32 if smoke else 256, depths, widths, [False] * len(widths), actions
        ))
        if self.latent:
            for block in self.net.unet.mid_blocks.resblocks:
                block.attn = nn.Identity()
            nn.init.zeros_(self.net.conv_out.bias)

    def encode(self, frames, stats=None):
        return self.encoder(frames, stats) if self.latent else frames

    def coefficients(self, sigma):
        effective = (sigma.float().square() + self.offset**2).sqrt()
        denom = effective.square() + self.sigma_data**2
        skip = self.sigma_data**2 / denom
        scale, skip, out = (x[:, None, None, None] for x in (denom.rsqrt(), skip, effective * skip.sqrt()))
        return scale, skip, out, effective.log() / 4

    def residual(self, noisy, history, actions, coefficients):
        scale, _, _, noise = coefficients
        return self.net(noisy * scale, noise, history.flatten(1, 2) / self.sigma_data, actions).float()

    def clean(self, noisy, pred, coefficients, stats=None):
        _, skip, out, _ = coefficients
        raw = noisy * skip + pred * out
        if self.latent:
            clean = clamp(raw)
            if stats is not None:
                stats.append(clamp_rms(raw, clean))
            return clean
        return raw.clamp(-1, 1).add(1).div(2).mul(255).byte().float().div(255).mul(2).sub(1)

    def training_transition(self, history, actions, target, sigma, eps, offset, stats, audit):
        target = target.detach().float()
        noisy = (target + sigma[:, None, None, None] * eps + self.offset * offset).detach()
        coefs = self.coefficients(sigma)
        _, skip, out, _ = coefs
        residual_target = (target - skip * noisy) / out
        if audit:
            assert not target.requires_grad and not noisy.requires_grad and not residual_target.requires_grad
        prediction = self.residual(noisy, history, actions, coefs)
        loss = F.mse_loss(prediction, residual_target)
        with torch.no_grad():
            clean = self.clean(noisy, prediction, coefs, stats) if self.latent else None
        return loss, clean

    def paired_loss(self, frames, actions, noise, switched, audit=False):
        encoder_stats, denoiser_stats = [], []
        history = self.encode(frames[:, :4], encoder_stats)
        with torch.no_grad():
            targets = self.encode(frames[:, 4:], encoder_stats)
        first, estimate = self.training_transition(
            history, actions[:, :4], targets[:, 0], *noise[0], denoiser_stats, audit,
        )
        newest = estimate[:, None].detach() if switched else self.encode(frames[:, 4:5], encoder_stats)
        if audit and self.latent:
            assert history.requires_grad and newest.requires_grad == (not switched)
        history = torch.cat((history[:, 1:], newest), dim=1)
        second, _ = self.training_transition(
            history, actions[:, 1:], targets[:, 1], *noise[1], denoiser_stats, audit,
        )
        return (first + second) / 2, encoder_stats, denoiser_stats

    @torch.no_grad()
    def sample(self, history, actions, generator, *, steps=3, churn=0.0):
        """One committed transition. DIAMOND uses standard Gaussian initialization."""
        if steps < 1:
            raise ValueError("Euler sampling requires at least one denoiser step")
        schedule = torch.linspace(0, 1, steps, device=history.device, dtype=torch.float32)
        sigmas = (5**(1 / 7) + schedule * (0.002**(1 / 7) - 5**(1 / 7)))**7
        sigmas = torch.cat((sigmas, sigmas.new_zeros(1)))
        x = torch.randn(history[:, -1].shape, device=history.device, generator=generator)
        gamma = min(churn / steps, 2**0.5 - 1)
        for i, (sigma, following) in enumerate(zip(sigmas[:-1], sigmas[1:])):
            sigma_hat = sigma * (1 + gamma)
            if gamma:
                eps = torch.randn(x.shape, device=x.device, generator=generator)
                x = x + eps * (sigma_hat.square() - sigma.square()).sqrt()
            coefficients = self.coefficients(sigma_hat.expand(len(x)))
            residual = self.residual(x, history, actions, coefficients)
            clean = self.clean(x, residual, coefficients)
            x = clean if i == steps - 1 else x + (x - clean) / sigma_hat * (following - sigma_hat)
        return x


class RewardEnd(nn.Module):
    def __init__(self, dynamics, actions, blocks, smoke=False):
        super().__init__()
        width = 8 if smoke else 32
        cond = 16 if smoke else 128
        hidden = 16 if smoke else 512
        depth = 1 if smoke else 2
        self.stem = blocks.Conv3x3(2 * dynamics.channels, width)
        self.actions = nn.Embedding(actions, cond)
        self.stages = nn.ModuleList([
            blocks.ResBlocks([width] * depth, [width] * depth, cond, False) for _ in range(4)
        ])
        self.mid = blocks.ResBlocks([width] * 2, [width] * 2, cond, True)
        self.downs = nn.ModuleList([nn.Identity()] + [
            nn.Identity() if dynamics.latent else blocks.Downsample(width) for _ in range(3)
        ])
        self.lstm = nn.LSTM(width * 8 * 8, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 5, bias=False))
        for name, parameter in self.lstm.named_parameters():
            if name.startswith("weight_ih"):
                nn.init.xavier_uniform_(parameter)
            elif name.startswith("weight_hh"):
                nn.init.orthogonal_(parameter)
            else:
                nn.init.zeros_(parameter)
                if name.startswith("bias_ih"):
                    with torch.no_grad():
                        parameter[hidden:2 * hidden].fill_(1)

    def forward(self, frames, actions):
        pairs = torch.cat((frames[:, :-1], frames[:, 1:]), dim=2).flatten(0, 1)
        cond = self.actions(actions.flatten())
        x = self.stem(pairs)
        for blocks, down in zip(self.stages, self.downs):
            x, _ = blocks(down(x), cond)
        x, _ = self.mid(x, cond)
        # Keep the recurrent operation FP32 in both precision policies.
        recurrent_precision = torch.autocast("cuda", enabled=False) if x.is_cuda else nullcontext()
        with recurrent_precision:
            x, _ = self.lstm(x.float().reshape(*actions.shape, -1))
        return self.head(x).float()


def optimizer_groups(module, lr):
    eligible = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.LSTM, nn.LSTMCell)
    decay, no_decay = [], []
    for layer in module.modules():
        for name, parameter in layer.named_parameters(recurse=False):
            group = decay if isinstance(layer, eligible) and name.startswith("weight") else no_decay
            group.append(parameter)
    return [
        {"params": params, "lr": lr, "peak_lr": lr, "weight_decay": weight_decay}
        for params, weight_decay in ((decay, 1e-2), (no_decay, 0.0)) if params
    ]
