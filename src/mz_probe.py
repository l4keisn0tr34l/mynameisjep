"""Inference-only test of the Mori-Zwanzig view (docs/24): are the official model's teacher-forced one-step residuals (a) temporally correlated (coloured, not white) and
(b) predictable from information OUTSIDE its 3-frame window (memory)? Residual r_j = f(z_{j-3..j-1}) - z_j, j = 3..17. Regressions fit on test2, evaluated on test4."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); import r4_score as R
_, fo = R.load_arm("O"); f = fo[0]
def resid(name):
    z, a, st, ep = R.get_set(name); zt, at = torch.as_tensor(z, device=R.dev), torch.as_tensor(a, device=R.dev); out = []
    with torch.inference_mode():
        for j in range(3, 18): out.append(torch.cat([f(zt[s:s + 128, j - 3:j], at[s:s + 128, j - 3:j]) for s in range(0, len(z), 128)]).cpu().numpy() - z[:, j])
    return np.stack(out, 1), z, ep          # (N,15,192)
r2_, z2, ep2 = resid("test2"); r4_, z4, ep4 = resid("test4")
res = {}
# (a) colour: cosine between de-biased residuals at lag L within an anchor vs across random anchors
def cos(a, b): return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
r = r4_ - r2_.mean(0, keepdims=True); rg = np.random.default_rng(0); perm = rg.permutation(len(r))
res["lag_cosine_same_anchor"] = {L: float(cos(r[:, :-L], r[:, L:]).mean()) for L in (1, 2, 3, 5, 8)}
res["lag_cosine_other_anchor"] = {L: float(cos(r[:, :-L], r[perm, L:]).mean()) for L in (1, 2, 3, 5, 8)}
# (b) memory: predict r_j from features outside the window: [r_{j-1}, z_{j-4}] (ridge), fit on test2, R^2 on test4 (pooled over j=4..17)
def feats(rr, z):
    X, Y = [], []
    for j in range(4, 18):
        X.append(np.concatenate([rr[:, j - 4], z[:, j - 4]], 1)); Y.append(rr[:, j - 3])
    return np.concatenate(X), np.concatenate(Y)
Xtr, Ytr = feats(r2_ - r2_.mean(0, keepdims=True), z2); Xte, Yte = feats(r, z4); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
for lam in (1.0, 10.0, 100.0, 1000.0):
    W = np.linalg.solve(Xtr.T @ Xtr + lam * len(Xtr) / 1000 * np.eye(Xtr.shape[1]), Xtr.T @ (Ytr - Ytr.mean(0)))
    P = Xte @ W + Ytr.mean(0); res[f"memory_R2_lam{lam}"] = float(1 - ((Yte - P) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum())
# control: same regression but with features INSIDE the window (z_{j-3}) replacing the outside ones -> what the model could already use
def feats_in(rr, z):
    X, Y = [], []
    for j in range(4, 18): X.append(z[:, j - 3]); Y.append(rr[:, j - 3])
    return np.concatenate(X), np.concatenate(Y)
Xtr, Ytr = feats_in(r2_ - r2_.mean(0, keepdims=True), z2); Xte, Yte = feats_in(r, z4); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
W = np.linalg.solve(Xtr.T @ Xtr + 10.0 * len(Xtr) / 1000 * np.eye(192), Xtr.T @ (Ytr - Ytr.mean(0))); P = Xte @ W + Ytr.mean(0)
res["control_inside_window_R2"] = float(1 - ((Yte - P) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum())
res["bias_share_of_residual_energy"] = float((r2_.mean(0) ** 2).sum() / (r2_ ** 2).sum(-1).mean(0).sum())
json.dump(res, open(ROOT / "results/mz_probe.json", "w"), indent=1); print(json.dumps(res, indent=1))
# (c) incremental memory: inside-window features [z_{j-3}, z_{j-2}, z_{j-1}] vs inside + outside [r_{j-1}, z_{j-4}]
def F(rr, z, outside):
    X, Y = [], []
    for j in range(4, 18):
        parts = [z[:, j - 3], z[:, j - 2], z[:, j - 1]] + ([rr[:, j - 4], z[:, j - 4]] if outside else []); X.append(np.concatenate(parts, 1)); Y.append(rr[:, j - 3])
    return np.concatenate(X), np.concatenate(Y)
for outside in (False, True):
    Xtr, Ytr = F(r2_ - r2_.mean(0, keepdims=True), z2, outside); Xte, Yte = F(r, z4, outside); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    best = -9
    for lam in (10.0, 100.0, 1000.0):
        W = np.linalg.solve(Xtr.T @ Xtr + lam * len(Xtr) / 1000 * np.eye(Xtr.shape[1]), Xtr.T @ (Ytr - Ytr.mean(0))); P = Xte @ W + Ytr.mean(0); best = max(best, float(1 - ((Yte - P) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum()))
    res[f"R2_{'inside_plus_outside' if outside else 'inside_only'}"] = best
json.dump(res, open(ROOT / "results/mz_probe.json", "w"), indent=1); print({k: res[k] for k in res if k.startswith("R2_")})
