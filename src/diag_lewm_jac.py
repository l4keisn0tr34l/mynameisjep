"""D1/D2 diagnostics on frozen LeWM latents (see docs/11_prereg_lewm_jacobian.md)."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / "ext_repos/lewm_cache/gate21"
OUT = ROOT / "results/diag_lewm_jac.json"
H = 15
HS = (1, 2, 5, 8, 10, 15)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"src/{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    g21 = load("codex_gate21")
    manifest = json.loads((CACHE / "manifest.json").read_text())
    entries = []
    for ep in manifest["episodes"]:
        with np.load(CACHE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as d:
            entries.append((ep, dict(d.items())))
    z, a, state, epi, _ = g21.contexts(entries)   # z: (N, 18, 192), a: (N, 17, 10)
    is_test = np.array([next(e["split"] for e, _ in entries if e["id"] == i) == "test" for i in epi])
    print("anchors", len(z), "test", is_test.sum(), flush=True)
    dev = torch.device("cuda")
    model, _ = load("codex_gate20").load_model(); model.to(dev)
    try:  # forward-mode AD needs the math attention path
        torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass
    torch.set_float32_matmul_precision("highest")
    zt = torch.as_tensor(z, device=dev); at = torch.as_tensor(a, device=dev)
    N = len(z)

    def G(s, act_slots):          # s: (B,3,192) -> (B,192); act_slots: (B,3,10) raw scaled blocks aligned with s
        cond = model.action_encoder(act_slots)
        return model.predict(s, cond)[:, -1]

    def acts(t, idx):             # actions aligned with context ending at transition t (0-based): blocks t..t+2
        return at[idx][:, t:t + 3]

    # --- free-running and teacher-forced, plus refresh variants
    def rollout(idx, refresh=None):
        cur = zt[idx][:, :3].clone(); outs = []
        for t in range(H):
            if refresh is not None and t > 0 and t % refresh == 0:
                cur = zt[idx][:, t:t + 3].clone()
            p = G(cur, acts(t, idx)); outs.append(p)
            cur = torch.cat((cur[:, 1:], p[:, None]), 1)
        return torch.stack(outs, 1)            # (B,H,192): predictions of z_{3+t}.. index offset 3
    res = {"n_anchors": N, "n_test": int(is_test.sum())}
    B = 64
    free, tf, refr = [], [], {m: [] for m in (1, 2, 3, 5)}
    jvp_full, jvp_last, jv_sv = [], [], []
    from torch.func import jvp
    for st in range(0, N, B):
        idx = torch.arange(st, min(N, st + B), device=dev)
        with torch.inference_mode():
            f = rollout(idx)
            tfb = torch.stack([G(zt[idx][:, t:t + 3], acts(t, idx)) for t in range(H)], 1)
            for m in refr: refr[m].append(rollout(idx, m).cpu())
        truth = zt[idx][:, 3:3 + H]
        free.append((f - truth).cpu()); tf.append((tfb - truth).cpu())
        # linearized recursion with JVP at TRUE contexts
        delta_full = torch.zeros(len(idx), H + 3, 192, device=dev)       # slots 0..2 = seed (0)
        delta_last = torch.zeros_like(delta_full)
        eps = (tfb - truth)
        for t in range(H):
            s = zt[idx][:, t:t + 3].float(); ac = acts(t, idx)
            for name, dl in (("full", delta_full), ("last", delta_last)):
                tan = dl[:, t:t + 3].clone()
                if name == "last": tan[:, :2] = 0
                with torch.enable_grad():
                    _, jv = jvp(lambda x: G(x, ac), (s,), (tan,))
                dl[:, t + 3] = jv.detach() + eps[:, t]
        jvp_full.append(delta_full[:, 3:].cpu()); jvp_last.append(delta_last[:, 3:].cpu())
        if st == 0: print("batch0 done", flush=True)
    free = torch.cat(free).numpy(); tf = torch.cat(tf).numpy()
    full = torch.cat(jvp_full).numpy(); last = torch.cat(jvp_last).numpy()
    refr_err = {m: (torch.cat(v).numpy() - np.concatenate([z[:, 3:3 + H]]) ) for m, v in refr.items()}
    ep_ids = np.unique(epi)
    np.savez_compressed(Path.home()/'ext_repos/lewm_cache/diag_jac.npz', free=free, tf=tf, full=full, last=last, epi=epi, is_test=is_test, state=state)

    def boot(per_anchor, mask, seed=0):    # episode-level bootstrap of the mean
        r = np.random.default_rng(seed); eps_ = np.unique(epi[mask])
        means = np.array([per_anchor[mask & (epi == e)].mean() for e in eps_])
        bs = [means[r.integers(0, len(means), len(means))].mean() for _ in range(1000)]
        return float(means.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    out = {}
    for label, mask in (("all", np.ones(N, bool)), ("test", is_test)):
        rows = {}
        for h in HS:
            k = h - 1
            d = free[:, k]; df, dl_ = full[:, k], last[:, k]
            n = lambda x: np.linalg.norm(x, axis=-1)
            rho_f = n(d - df) / np.maximum(n(d), 1e-9); rho_l = n(d - dl_) / np.maximum(n(d), 1e-9)
            rows[h] = {
                "free_mse": float((d[mask] ** 2).mean()), "tf_mse": float((tf[mask][:, k] ** 2).mean()),
                "rho_full_median": float(np.median(rho_f[mask])), "rho_full_rms": float(np.sqrt((n(d - df)[mask] ** 2).mean() / (n(d)[mask] ** 2).mean())),
                "rho_last_median": float(np.median(rho_l[mask])), "rho_last_rms": float(np.sqrt((n(d - dl_)[mask] ** 2).mean() / (n(d)[mask] ** 2).mean())),
                "energy_ratio_full": float((n(df)[mask] ** 2).mean() / (n(d)[mask] ** 2).mean()),
                "energy_ratio_last": float((n(dl_)[mask] ** 2).mean() / (n(d)[mask] ** 2).mean()),
                "injected_sum_eps2": float((tf[mask][:, :h] ** 2).sum(-1).mean(0).sum()), "free_err2": float((n(d)[mask] ** 2).mean()),
                "refresh_mse": {m: float((refr_err[m][mask][:, k] ** 2).mean()) for m in refr_err},
            }
        out[label] = rows
    res["results"] = out
    OUT.write_text(json.dumps(res, indent=1))
    for lab in out:
        print(lab)
        for h, r in out[lab].items():
            print(h, {k: (round(v, 4) if not isinstance(v, dict) else {m: round(x, 4) for m, x in v.items()}) for k, v in r.items()})


if __name__ == "__main__":
    main()
