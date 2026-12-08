"""Matched generative heads on frozen official-LeWM latents (docs/16): FM (x-pred flow matching) and SF (Dreamer-4-style shortcut forcing).
Same architecture (heads.Flow + step-size embedding), same init (official predictor weights, new pathways zero-initialised so step 0 == official deterministic predictor),
same optimiser/budget. usage: python src/sf_train.py {fm|sf} --updates 100000 --out NAME [--seed 0]  -> CK/NAME_last.pt
Deviations from Dreamer 4 (stated): no per-frame signal levels / context corruption (tau_ctx); context length 3 residual-conditioned (LeWM backbone); K_max=64; 25% bootstrap rows."""
import argparse, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent)); import heads as H
dev, D, S, CK = H.dev, H.D, H.S, H.CK; KMAX = 64; DMIN = 1.0 / KMAX; PBOOT = 0.25
class FlowSF(H.Flow):
    def __init__(self, scale):
        super().__init__(scale); self.dnet = nn.Sequential(nn.Linear(16, D), nn.SiLU(), nn.Linear(D, D))
    def demb(self, d):
        f = torch.arange(8, device=d.device); ang = d[:, None, None] * (2 ** f) * np.pi * 8; ang = ang[:, 0]    # (B,8); x8 so 1/64..1 differ at several frequencies
        return self.dnet(torch.cat((ang.sin(), ang.cos()), -1))
    def forward(self, zc, a, rnoisy, tau, d):
        r_clean = (zc[:, 1:] - zc[:, :-1]) / self.scale; rin = torch.cat((r_clean, rnoisy[:, None]), 1)
        t = torch.cat((torch.ones(len(tau), 2, device=tau.device), tau[:, None]), 1)
        cond = self.act(a) + self.temb(t) + self.demb(d)[:, None]
        o = self.pred(zc + self.rin(rin), cond); return (self.out(o[:, -1]) - zc[:, -1]) / self.scale   # official head predicts the next latent; x-pred of the normalised residual = (that - z_last)/scale, so step 0 == official predictor
    @torch.no_grad()
    def sample(self, zc, a, K, noise, d_input=None):
        x = noise; B = len(x)
        for i in range(K):
            tau = torch.full((B,), i / K, device=x.device); d = torch.full((B,), (1.0 / K) if d_input is None else d_input, device=x.device)
            xh = self(zc, a, x, tau, d); x = x + (xh - x) / (K - i)
        return zc[:, -1] + x * self.scale
def build(scale, init_official=None):
    m = FlowSF(scale).to(dev)
    if init_official is not None:
        sd = torch.load(init_official, map_location=dev); own = m.state_dict(); n = 0
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape: own[k] = v.to(dev); n += 1
        m.load_state_dict(own); print("official tensors loaded:", n, "of", len(sd), flush=True)
    for mod in (m.rin, m.dnet[-1], m.tau[-1]): nn.init.zeros_(mod.weight); nn.init.zeros_(mod.bias)   # new pathways start at zero -> step 0 == official deterministic predictor
    return m
def loss_fn(m, z, a, mode):
    B = len(z); r = (z[:, 3] - z[:, 2]) / m.scale; z0 = torch.randn(B, D, device=dev); w = lambda t: 0.9 * t + 0.1
    if mode == "fm":
        tau = torch.rand(B, device=dev); x = (1 - tau[:, None]) * z0 + tau[:, None] * r; d = torch.full((B,), DMIN, device=dev)
        return (((m(z[:, :3], a, x, tau, d) - r) ** 2).mean(1) * w(tau)).mean()
    j = torch.randint(0, int(math.log2(KMAX)) + 1, (B,), device=dev); d = 0.5 ** j.float(); d = torch.where(torch.rand(B, device=dev) < PBOOT, d, torch.full((B,), DMIN, device=dev))
    tau = torch.floor(torch.rand(B, device=dev) * (1.0 / d).round()) * d; x = (1 - tau[:, None]) * z0 + tau[:, None] * r
    flow = d <= DMIN * 1.0001; h = (d / 2).clamp_min(1e-3)
    with torch.no_grad():
        m.eval(); xh1 = m(z[:, :3], a, x, tau, h); b1 = (xh1 - x) / (1 - tau[:, None]); x1 = x + b1 * h[:, None]
        xh2 = m(z[:, :3], a, x1, tau + h, h); b2 = (xh2 - x1) / (1 - (tau + h)[:, None]); tgt = (b1 + b2) / 2; m.train()
    xh = m(z[:, :3], a, x, tau, d)
    l_flow = ((xh - r) ** 2).mean(1); l_boot = ((1 - tau) ** 2) * ((((xh - x) / (1 - tau[:, None]) - tgt) ** 2).mean(1))
    return (torch.where(flow, l_flow, l_boot) * w(tau)).mean()
def train(mode, updates, out, seed=0, init="official_init.pt", lr=5e-5, bs=128):
    torch.manual_seed(seed); g = torch.Generator(device=dev).manual_seed(seed + 1); tr, va = H.Data("train"), H.Data("val"); scale = H.residual_scale(tr)
    m = build(scale, CK / init if (CK / init).exists() else None); m.train(); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3); t0 = time.time()
    def val():
        m.eval(); gv = torch.Generator(device=dev).manual_seed(123); L = {}
        with torch.no_grad():
            for _ in range(10):
                z, a = va.batch(256, gv); r = (z[:, 3] - z[:, 2]) / m.scale
                for K in ((4,) if mode == "fm" else (1, 4)):
                    s = m.sample(z[:, :3], a, K, torch.randn(len(z), D, device=dev, generator=gv)); L.setdefault(K, []).append((((s - z[:, 3]) / m.scale) ** 2).mean().item())
        m.train(); return {k: float(np.mean(v)) for k, v in L.items()}
    for it in range(updates):
        for gp in opt.param_groups: gp["lr"] = lr * 0.5 * (1 + np.cos(np.pi * it / updates))
        z, a = tr.batch(bs, g); loss = loss_fn(m, z, a, mode); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if (it + 1) % 1000 == 0 or it + 1 == updates: print(f"{mode} it {it+1} loss {loss.item():.4f} val_sample_mse {val()} {time.time()-t0:.0f}s", flush=True)
        if (it + 1) % 10000 == 0: torch.save({"model": m.state_dict(), "it": it + 1, "kind": mode, "scale": scale.cpu()}, CK / f"{out}_ckpt.pt")
    torch.save({"model": m.state_dict(), "it": updates, "kind": mode, "scale": scale.cpu(), "last": True}, CK / f"{out}_last.pt")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--updates", type=int, default=100000); ap.add_argument("--out", default=None); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    train(a.mode, a.updates, a.out or f"{a.mode}_matched", a.seed)
