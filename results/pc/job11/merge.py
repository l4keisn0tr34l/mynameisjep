"""Merge JOB_11 parts: step-1 gate (writes step1_gate.json), then ref/pert/D npz per sigma and summaries."""
import json, sys, os, time, numpy as np
OUT = "results/pc/job11"; NP = 3; mode = sys.argv[1]
z = np.load("docs/pc_jobs/job11_data/test2_episodes.npz"); anchors = z["anchors"]; NA = len(anchors)
if mode == "gate":
    ref = np.zeros((NA, 3, 2)); true = np.zeros((NA, 3, 2)); early = np.zeros(NA, bool)
    for p in range(NP):
        d = np.load(f"{OUT}/part{p}_step1.npz"); ref[d["idx"]], true[d["idx"]], early[d["idx"]] = d["ref"], d["true"], d["early"]
    err = np.linalg.norm(ref - true, axis=2); g = {"n_anchors": NA, "n_early": int(early.sum()), "frac_early": float(early.mean())}
    for nm, m in (("all", np.ones(NA, bool)), ("early", early), ("late", ~early)):
        g[nm] = {f"h{h}": {"mean": float(err[m, j].mean()), "median": float(np.median(err[m, j])), "p90": float(np.quantile(err[m, j], 0.9))} for j, h in enumerate((5, 10, 15))}
    g["PASS"] = bool(g["all"]["h15"]["mean"] <= 2.5 and g["all"]["h15"]["p90"] <= 8.0)
    np.savez(f"{OUT}/step1_replay.npz", ref=ref, recorded=true, early=early, anchors=anchors, err=err); json.dump(g, open(f"{OUT}/step1_gate.json", "w"), indent=1); print(json.dumps(g, indent=1))
else:
    s1 = np.load(f"{OUT}/step1_replay.npz"); ref, early = s1["ref"], s1["early"]; summ = {}
    for mult in (0.5, 1.0, 2.0):
        pert = np.zeros((NA, 32, 3, 2), np.float32)
        for p in range(NP): d = np.load(f"{OUT}/part{p}_sigma{mult}.npz"); pert[d["idx"]] = d["pert_xy"]
        D = np.linalg.norm(pert - ref[:, None].astype(np.float32), axis=3)
        np.savez_compressed(f"{OUT}/ref_ensemble_sigma{mult}.npz", ref_xy=ref, pert_xy=pert, D=D, anchors=anchors, early=early, seeds=np.arange(71000, 71032), sigma_xy=2.5 * mult, sigma_angle=0.04 * mult)
        Da = D.mean(1); summ[f"sigma_x{mult}"] = {nm: {f"h{h}": float(Da[m, j].mean()) for j, h in enumerate((5, 10, 15))} for nm, m in (("all", np.ones(NA, bool)), ("early", early))}
    json.dump(summ, open(f"{OUT}/step2_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))
