"""Analytic VRAM and throughput estimates. Uses tensor shapes and no GPU."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from .models import DEFAULT_DIAMOND, Dynamics, RewardEnd, diamond_modules
from .train import Config


class ShapeCosts:
    """Count dominant forward operations from meta tensors without executing kernels."""
    def __init__(self, attention):
        self.attention = attention
        self.reset()

    def reset(self):
        self.ops = self.values = self.attention_values = 0

    def hook(self, layer, inputs, output):
        if isinstance(layer, nn.Conv2d):
            self.ops += 2 * output.numel() * (layer.in_channels // layer.groups) * layer.kernel_size[0] * layer.kernel_size[1]
        elif isinstance(layer, nn.Linear):
            self.ops += 2 * output.numel() * layer.in_features
        elif isinstance(layer, nn.LSTM):
            output = output[0]
            self.ops += 8 * output.numel() * (layer.input_size + layer.hidden_size)
        elif isinstance(layer, self.attention):
            b, c, h, w = output.shape
            length = h * w
            self.ops += 4 * b * c * length**2
            self.attention_values += b * layer.n_head * length**2
        else:
            return
        self.values += output.numel()


def counts(architecture, cfg, blocks, inner):
    model = Dynamics(architecture, 4, blocks, inner)
    head = RewardEnd(model, 4, blocks)
    n_params = sum(p.numel() for module in (model, head) for p in module.parameters())
    model.to("meta")
    head.to("meta")
    costs = ShapeCosts(blocks.SelfAttention2d)
    for module in (model, head):
        for layer in module.modules():
            layer.register_forward_hook(costs.hook)

    def tensor(*shape, dtype=torch.float32):
        return torch.empty(shape, device="meta", dtype=dtype)

    n = min(cfg.micro_windows, cfg.windows)
    side = 8 if model.latent else 64
    eps = tensor(n, model.channels, side, side)
    one = (tensor(n), eps, tensor(n, model.channels, 1, 1))
    model.paired_loss(tensor(n, 6, 3, 64, 64), tensor(n, 5, dtype=torch.long), (one, one), switched=False)
    dynamics = (costs.ops, costs.values, costs.attention_values)
    costs.reset()
    n = min(cfg.micro_aux, cfg.aux_sequences)
    head(model.encode(tensor(n, 20, 3, 64, 64)), tensor(n, 19, dtype=torch.long))
    return n_params, dynamics, (costs.ops, costs.values, costs.attention_values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diamond", type=Path, default=DEFAULT_DIAMOND)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--effective-tflops", type=float, default=10.0,
                        help="Assumed delivered tensor throughput for model math")
    parser.add_argument("--effective-gb-s", type=float, default=200.0,
                        help="Assumed delivered bandwidth for model traffic")
    parser.add_argument("--activation-factor", type=float, default=3.0,
                        help="Assumed retained values per counted forward activation")
    parser.add_argument("--workspace-gib", type=float, default=1.0,
                        help="Assumed kernel workspace, staging and allocator overhead")
    args = parser.parse_args()
    if min(args.effective_tflops, args.effective_gb_s, args.activation_factor) <= 0 or args.workspace_gib < 0:
        parser.error("Throughput and activation factor must be positive, workspace must be nonnegative.")

    torch.set_num_threads(2)
    config = Config.load(args.config)
    blocks, inner, _ = diamond_modules(args.diamond)
    value_bytes = 2 if config.precision == "bf16" else 4
    print("Analytic projection only. No hardware measurements.")
    print("State bytes = 16P (FP32 weights, gradients, two Adam moments).")
    print("Microbatch activation bytes A = activation_factor × dtype_bytes × forward values "
          "+ 8 × attention matrix values.")
    print("Peak GiB ≈ (16P + 4P scratch + max(A_dyn,A_aux)) / 2^30 + workspace_GiB.")
    print("Training FLOP estimate F = 3 × counted forward FLOPs × effective_batch / microbatch.")
    print("Traffic proxy B = 2 × activation bytes × effective_batch / microbatch + 28P.")
    print("Seconds per update ≈ max(F / effective_FLOP/s, B / effective_byte/s).")
    print("Plain steps/s = 1 / T_dyn. Mixed steps/s = 1 / (T_dyn + T_aux / aux_every).")
    print("Cell hours = (updates × T_dyn + floor(updates / aux_every) × T_aux) / 3600 "
          "+ validation and readout hours.")
    print(f"Assumed {args.effective_tflops:g} effective TFLOP/s, {args.effective_gb_s:g} GB/s, "
          f"activation factor {args.activation_factor:g}, workspace {args.workspace_gib:g} GiB.")
    with torch.no_grad():
        for architecture in ("pixel", "latent"):
            p, dyn, auxiliary = counts(architecture, config, blocks, inner)
            def estimate(count, micro, batch):
                ops, volume, attention = count
                activation = args.activation_factor * value_bytes * volume + 8 * attention
                flops = 3 * ops * batch / micro
                traffic = 2 * activation * batch / micro + 28 * p
                seconds = max(flops / (args.effective_tflops * 1e12), traffic / (args.effective_gb_s * 1e9))
                return activation, flops, seconds

            a_dyn, f_dyn, t_dyn = estimate(dyn, min(config.micro_windows, config.windows), config.windows)
            a_aux, f_aux, t_aux = estimate(auxiliary, min(config.micro_aux, config.aux_sequences), config.aux_sequences)
            peak = (20 * p + max(a_dyn, a_aux)) / 2**30 + args.workspace_gib
            hours = (config.updates * t_dyn + (config.updates // config.aux_every) * t_aux) / 3600
            print(f"{architecture} params={p:,}, dyn/aux TFLOP={f_dyn / 1e12:.3f}/{f_aux / 1e12:.3f}, "
                  f"peak≈{peak:.2f} GiB, plain≈{1 / t_dyn:.2f} steps/s, "
                  f"mixed≈{1 / (t_dyn + t_aux / config.aux_every):.2f} steps/s, "
                  f"train-only≈{hours:.1f} h/cell")
    print("Costs omit explicit launch overhead, synchronization, data stall, validation and readouts. "
          "The estimator does not certify fit. The PC profile determines fit and rental cost.")


if __name__ == "__main__":
    main()
