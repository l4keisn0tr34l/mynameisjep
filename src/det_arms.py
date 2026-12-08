"""Deterministic comparators for docs/16, on the official LeWM backbone and the same frozen latents.
 e4 : one ensemble member = official init, K=1 teacher forcing, episode-bootstrap resample of training episodes, lr 2e-4, 5k updates, seed s.
 hg : deterministic + heteroscedastic Gaussian head (per-dim log-variance from the predictor features), Gaussian NLL, official init, lr 5e-5, 10k updates.
usage: python src/det_arms.py e4 --seed S | hg  -> CK/e4_s{S}_last.pt | CK/hg_last.pt"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent)); import heads as H
dev, D, S, CK = H.dev, H.D, H.S, H.CK
class HGDet(H.Det):
    def __init__(self):
        super().__init__(); self.lv = nn.Linear(D, D); nn.init.zeros_(self.lv.weight); nn.init.constant_(self.lv.bias, float(np.log(0.01)))
    def forward(self, z, a, with_lv=False):
        o = self.pred(z, self.act(a)); B, T, _ = o.shape; mu = self.proj(o.reshape(B * T, D)).reshape(B, T, D)
        return (mu, self.lv(o)) if with_lv else mu
def load_official(model):
    sd = torch.load(CK / "official_init.pt", map_location=dev); own = model.state_dict()
    for k, v in sd.items():
        kk = "proj." + k[4:] if k.startswith("out.") else k          # Flow naming (pred., act., out.) -> Det naming (pred., act., proj.)
        assert kk in own and own[kk].shape == v.shape, kk; own[kk] = v.to(dev)
    model.load_state_dict(own); return model
def train(kind, seed, updates, lr, out):
    torch.manual_seed(seed); g = torch.Generator(device=dev).manual_seed(seed + 1); tr, va = H.Data("train"), H.Data("val")
    model = load_official(HGDet() if kind == "hg" else H.Det()).to(dev).train(); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3); t0 = time.time()
    if kind == "e4":     # episode bootstrap
        rng = np.random.default_rng(seed); sp = [(o, L) for o, L in tr.spans if L - 3 * S > 0]; pick = rng.integers(0, len(sp), len(sp))
        rows = torch.as_tensor(np.concatenate([np.arange(sp[i][0], sp[i][0] + sp[i][1] - 3 * S) for i in pick]), device=dev)
        def batch(B):
            r = rows[torch.randint(len(rows), (B,), device=dev, generator=g)]; fr = r[:, None] + S * torch.arange(4, device=dev); z = tr.Z[fr]
            a = tr.A[(r[:, None, None] + S * torch.arange(3, device=dev)[None, :, None] + torch.arange(S, device=dev)).reshape(B, 3, S)].reshape(B, 3, 2 * S); return z, a
    else: batch = lambda B: tr.batch(B, g)
    def val():
        model.eval(); L = []; gv = torch.Generator(device=dev).manual_seed(123)
        with torch.no_grad():
            for _ in range(10):
                z, a = va.batch(256, gv); L.append(((model(z[:, :3], a)[:, -1] - z[:, 3]) ** 2).mean().item())
        model.train(); return float(np.mean(L))
    for it in range(updates):
        for gp in opt.param_groups: gp["lr"] = lr * 0.5 * (1 + np.cos(np.pi * it / updates))
        z, a = batch(128)
        if kind == "hg":
            mu, lv = model(z[:, :3], a, with_lv=True); loss = (0.5 * (lv + (mu - z[:, 1:]) ** 2 / lv.exp())).mean()
        else: loss = ((model(z[:, :3], a) - z[:, 1:]) ** 2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (it + 1) % 1000 == 0 or it + 1 == updates: print(f"{out} it {it+1} loss {loss.item():.4f} val_mse(last pos) {val():.5f} {time.time()-t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "it": updates, "kind": "det" if kind == "e4" else "hg", "last": True}, CK / f"{out}_last.pt")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("kind"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--updates", type=int, default=None); a = ap.parse_args()
    if a.kind == "e4": train("e4", a.seed, a.updates or 5000, 2e-4, f"e4_s{a.seed}")
    else: train("hg", a.seed, a.updates or 10000, 5e-5, "hg")
