# Brief 2 for Codex: discriminating test of the errors-in-variables hypothesis on the REAL toy testbed
Read docs/05_report.md, src/ctxlen.py (L=2 deterministic predictor, encoder Enc, probe, free-run eval at h=1,4,8,16,32).
Hypothesis H*: free-run error growth is set by (latent target/context noise) relative to per-step motion.
Experiment (CPU only, each job <10 min, run jobs in parallel with OMP_NUM_THREADS=1, 3 seeds, 3000 steps):
 A) Controlled noise: train as ctxlen.py but add i.i.d. Gaussian noise of std s in {0, 0.1, 0.2, 0.4} (latent units) to the TARGET latent only (keep eval clean). Does free-run error at h8/h16/h32 rise with s as H* predicts, and does error-at-h8 / probe-floor stay ~constant?
 B) Replica correction: encode two independently augmented views of each frame (pixel noise sigma 0.02 + small random shift of 1 px) as replicas; estimate target-noise covariance from replica differences; apply a simple errors-in-variables fix (e.g. regress on the replica-mean target, or subtract estimated noise variance in a ridge/Deming-style loss) and compare to uncorrected at the same noisy-target settings.
Report a table (mean±sd over seeds) in docs/codex/exp8.md, raw JSON in results/EIV_*.json, code in src/codex_eiv.py. Write results incrementally; do not run git; stop and save before any limit. State plainly if H* is not supported.
