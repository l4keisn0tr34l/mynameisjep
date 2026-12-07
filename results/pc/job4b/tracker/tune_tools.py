# Tuning diagnostics on calibration games 1-16 ONLY (JOB_4b). Run with the DIAMOND venv python.
import sys, json, glob, numpy as np, importlib.util
sys.path.insert(0, '/home/aarnav/ext_repos/diamond_job/diamond/src')
import os; spec = importlib.util.spec_from_file_location('dp', os.environ.get('PROBE', 'src/diamond_probe.py')); dp = importlib.util.module_from_spec(spec); spec.loader.exec_module(dp)
def ramp(bg, fg, f0, f1, step):
    bg, fg = np.array(bg, float), np.array(fg, float)
    return [[int(round(v)) for v in bg + f*(fg-bg)] for f in np.arange(f0, f1+1e-9, step)]
def load(root, game, n=16):
    return [np.load(p) for p in sorted(glob.glob(f'{root}/{game}/cal/*.npz'))[:n]]
def stats(pal, game, shards, ram_cols=None):
    tr = dp.Tracker(pal, game); names = tr.names; K = len(names)
    vis = np.zeros(K); N = 0; jumps = [[] for _ in range(K)]; multi = np.zeros(K)
    allpts = []
    for z in shards:
        o = z['obs']; pts = np.stack([tr.points(f) for f in o]); allpts.append(pts)
        v = np.isfinite(pts).all(-1); vis += v.sum(0); N += len(o)
        for k in range(K):
            d = np.linalg.norm(np.diff(pts[:, k], axis=0), axis=-1); jumps[k] += list(d[np.isfinite(d)])
    out = {n: {'visible_frac': float(vis[k]/N), 'jump_q50_q99_max': [float(x) for x in np.quantile(jumps[k], [.5, .99, 1])] if jumps[k] else None} for k, n in enumerate(names)}
    return out, allpts
