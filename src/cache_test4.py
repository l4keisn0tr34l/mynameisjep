"""[test4: fresh replication set for amendment 3; also excludes test2] [test4 variant of cache_pool.py] Fresh HELD-OUT test set: 400 episodes excluding the gate-21 slice AND the pool (train/val); PCG64 seed 3501; saves raw actions too (for simulator replay). Rule fixed before running. Original docstring: Encode a LARGER pool of mirror episodes with the frozen official LeWM encoder (training data for heads on frozen latents).
Pool rule (fixed before running): eligible = length>=86, EXCLUDING the 96 gate-21 slice episodes; PCG64 seed 2101 permutation; first N_POOL kept;
last N_VAL of them are validation; the original 32 gate-21 test episodes stay the only test set. Reuses codex_gate21 readers (same JPEG/preprocessing path)."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path.home() / "ext_repos/lewm_cache/test4"
N_POOL, N_VAL = 400, 0


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"src/{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    import torch
    g21, g20 = load("codex_gate21"), load("codex_gate20")
    OUT.mkdir(parents=True, exist_ok=True)
    slice_ids = {ep["id"] for ep in json.loads((g21.CACHE / "manifest.json").read_text())["episodes"]} | {ep["id"] for ep in json.loads((Path.home() / "ext_repos/lewm_cache/pool/manifest.json").read_text())["episodes"]} | {ep["id"] for ep in json.loads((Path.home() / "ext_repos/lewm_cache/test2/manifest.json").read_text())["episodes"]} | {ep["id"] for ep in json.loads((Path.home() / "ext_repos/lewm_cache/test3/manifest.json").read_text())["episodes"]}
    scaler = json.loads((g21.CACHE / "action_scaler.json").read_text())
    ds = g21.mirror()
    t = ds.to_table(columns=["episode_idx", "step_idx"]); e = t["episode_idx"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(e) != 0) + 1, len(e)]; lengths = np.diff(starts); ids = e[starts[:-1]]
    elig = [(int(i), int(s), int(l)) for i, s, l in zip(ids, starts[:-1], lengths) if l >= 86 and int(i) not in slice_ids]
    order = np.random.Generator(np.random.PCG64(3501)).permutation(len(elig))[:N_POOL]
    pool = [elig[i] for i in order]
    (OUT / "manifest.json").write_text(json.dumps({"seed": 3501, "n_eligible_excl_slice": len(elig), "episodes": [
        {"id": i, "row": s, "length": l, "split": "test4"} for k, (i, s, l) in enumerate(pool)]}))
    model, _ = g20.load_model(); dev = torch.device("cuda"); model.to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    table = g21.jpeg_tables(); sm, ss = np.array(scaler["mean"]), np.array(scaler["scale"])
    def embed(rgb):
        out = []
        with torch.inference_mode():
            for a in range(0, len(rgb), 64):
                b = torch.from_numpy(rgb[a:a + 64]).to(dev).permute(0, 3, 1, 2); b = (b / 255 - mean) / std
                z = model.encode({"pixels": b[:, None]})["emb"][:, 0]; assert torch.isfinite(z).all(); out.append(z.cpu().numpy())
        return np.concatenate(out)
    CH = 100
    for c in range(0, len(pool), CH):
        fn = OUT / f"chunk_{c // CH:03d}.npz"
        if fn.exists(): continue
        zs, acts, sts, eps, stp, raw = [], [], [], [], [], []
        for k in range(c, min(c + CH, len(pool)), 8):
            batch = sorted(pool[k:min(k + 8, c + CH, len(pool))], key=lambda x: x[1])
            rows = np.concatenate([np.arange(s, s + l) for _, s, l in batch])
            rep = ds.take(rows, columns=["episode_idx", "step_idx", "action", "pixels", "state"]); cur = 0
            for i, s, l in batch:
                v = rep.slice(cur, l).combine_chunks(); cur += l
                assert np.all(v["episode_idx"].to_numpy() == i)
                rgb, _, _ = g21.decode_frames(v["pixels"].to_pylist(), table, set())
                zs.append(embed(rgb).astype(np.float16)); a = g21.vector(v["action"].chunk(0)); acts.append(((a - sm) / ss).astype(np.float32)); raw.append(a.astype(np.float32))
                sts.append(g21.vector(v["state"].chunk(0)).astype(np.float32)); eps.append(np.full(l, i, np.int32)); stp.append(np.arange(l, dtype=np.int32))
        np.savez(fn.with_suffix(".tmp.npz"), z=np.concatenate(zs), action_scaled=np.concatenate(acts), action=np.concatenate(raw), state=np.concatenate(sts), episode=np.concatenate(eps), step=np.concatenate(stp))
        fn.with_suffix(".tmp.npz").replace(fn)
        print("chunk", c // CH, "done", flush=True)

if __name__ == "__main__":
    main()
