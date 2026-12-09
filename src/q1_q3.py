"""Q1 (rho = mean D / mean E on early-contact anchors, rule as JOB_7) and Q3 (per-anchor Spearman of predicted spread vs simulator divergence D). DESCRIPTIVE: replay gate failed on test2 (docs/05).
E = official block excess over the E-readout floor per anchor (r4_test2_O_h{h}.npz); D = ref_ensemble mean over 32 draws per anchor."""
import json, numpy as np
R = "results/"; an = np.load("docs/pc_jobs/job11_data/test2_episodes.npz")["anchors"]; rp = np.load(R + "pc/job11/step1_replay.npz"); faith = rp["err"][:, 2] <= 8.0
def rank(x): return np.argsort(np.argsort(x)).astype(float)
def sp(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1])
out = {"rho": {}, "q3": {}}; O = {h: np.load(R + f"r4_test2_O_h{h}.npz") for h in (5, 10, 15)}; epi = O[15]["epi"]; assert (an[:, 0] == epi).all()
ue = np.unique(epi); idx = {u: np.flatnonzero(epi == u) for u in ue}; rng = np.random.default_rng(0); boots = [np.concatenate([idx[u] for u in rng.choice(ue, len(ue))]) for _ in range(500)]
def ci(f): v = np.array([f(b) for b in boots]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
for sg in ("0.5", "1.0", "2.0"):
    d = np.load(R + f"pc/job11/ref_ensemble_sigma{sg}.npz"); early = d["early"].astype(bool); out["rho"][sg] = {}
    for hi, h in enumerate((5, 10, 15)):
        D = d["D"][:, :, hi].mean(1); E = O[h]["err_mean"] - O[h]["floor"]
        f = lambda rows: D[rows][early[rows]].mean() / E[rows][early[rows]].mean()
        out["rho"][sg][f"h{h}"] = {"rho_early": float(f(np.arange(len(D)))), "ci95": ci(f), "meanD_early": float(D[early].mean()), "meanE_early": float(E[early].mean()), "rho_all": float(D.mean() / E.mean())}
d = np.load(R + "pc/job11/ref_ensemble_sigma1.0.npz"); D15 = d["D"][:, :, 2].mean(1); E15 = O[15]["err_mean"] - O[15]["floor"]
out["q3"]["spearman_error_vs_D15"] = {"all": sp(E15, D15), "ci95": ci(lambda r: sp(E15[r], D15[r])), "faithful_subset": sp(E15[faith], D15[faith])}
import glob
for arm in ("E4", "HG", "FM4", "SF1", "SF4", "OS", "PP"):
    try: z = np.load(R + f"r4_test2_{arm}_h15.npz")
    except FileNotFoundError: continue
    s = z["spread_block"]; out["q3"][arm] = {"spearman_spread_vs_D15": sp(s, D15), "ci95": ci(lambda r: sp(s[r], D15[r])), "faithful_subset": sp(s[faith], D15[faith]), "spearman_spread_vs_error": sp(s, np.linalg.norm(0 * s + z["err_mean"], axis=0) if False else z["err_mean"])}
json.dump(out, open(R + "q1_q3.json", "w"), indent=1); print(json.dumps(out, indent=1))
