# 21. A coherent proposal after Arsh's critique (2026-12-09, late) [proposal, not yet tested]

## What changed my mind
- Arsh: 'generative present + deterministic predictor' is a band-aid. He is right in a precise sense: it is the latent-ODE model class (VAE posterior over the initial state, deterministic dynamics; Rubanova et al. 2019). Not new, and it cannot represent genuine randomness.
- Inference-only probe (src/bias_probe.py, results/bias_probe.json, test2, 3160 anchors): the official encoder's precision about the PRESENT block position (readout error ~2.9 px) is unrelated to how sensitive the future is (partial Spearman with simulator divergence D at h=15: -0.03 [-0.09, 0.03]). So the encoder is not worse where the future is fragile; a roughly uniform small uncertainty about the present is amplified by the dynamics. The present is not the problem; the persistence and amplification of uncertainty is.

## The single principle
The randomness of a world has two time-scales: PERSISTENT unknowns (exact state, contact geometry, friction, things the camera cannot pin down; drawn once per rollout) and FRESH randomness (new each step). Their effects are identical one step ahead and diverge with horizon.
Toy proof: x_{t+1} = x_t + v. Persistent v ~ N(0, s^2) gives Var(x_h - x_0) = h^2 s^2; fresh v_t iid N(0, s^2) gives h s^2; the one-step distributions are identical. Hence a model trained only one step ahead (teacher forcing, as in diffusion/flow/shortcut-forcing world models) cannot identify which kind of uncertainty it faces, and will misallocate it at long horizon. (Caveat: unknowns inferable from the context window are not uncertain; the statement concerns what the window cannot reveal.)

## The model (one network, one objective)
JEPA world model trained end to end (encoder + predictor + SIGReg), whose predictor takes two noise inputs:
- c: a low-dimensional persistent code, drawn once per rollout (a 'hypothesis about what the camera cannot pin down');
- eta_t: fresh per-step noise, implemented by a few-step generative sampler (shortcut forcing fits here).
Trained with a multi-step proper score (energy score of the rolled-out future embeddings, several samples), the only kind of objective that can separate the two. Shortcut forcing earns a real role: sampling must happen inside the training loop, so a 1-4 step sampler is what makes multi-step proper-score training affordable.
SVUT (today's result) is the training-free special case: c = present-state nudges along the model's most sensitive directions; it already beats a trained 4-model ensemble by 14% on test4.

## Testable predictions (simulator knobs)
P1 deterministic PushT: the trained model puts its spread into c; removing eta at inference costs little, removing c costs a lot.
P2 PushT with random pushes: eta matters; removing it hurts.
P3 occlusion / hidden friction: c carries it.
P4 one-step-trained per-step generative models (incl. Dreamer-4-style shortcut forcing) are miscalibrated at long horizon in P1/P3, with spread growing too slowly; multi-step training fixes it.
Measured with energy score vs simulator truth and with the simulator's own decomposition into initial-state vs intrinsic randomness.

## Prior art to check before committing (honest)
Static + dynamic latents in video VAEs (DSAE, Li & Mandt 2018); latent ODEs (Rubanova 2019); hidden-parameter MDPs (Doshi-Velez 2016); FGN (Google 2025, low-dimensional learned noise trained with CRPS); Diffusion Forcing (Chen 2024) and Dreamer 4 (noised context); Branch-JEPA / MDN-VJEPA / Quantum-JEPA (stochastic JEPA predictors trained with energy scores). The model pieces exist; the claimed new parts are the identifiability argument, multi-step proper-score training of an end-to-end JEPA made affordable by a few-step sampler, and the simulator-verified test of where the model puts its uncertainty.

## CORRECTION (same night): the 'toy proof' above is wrong as a general claim
By the chain rule, a per-step model conditioned on the FULL history, if exact, reproduces the exact joint distribution of the future; one-step training is not unidentifiable in principle. The argument holds only for unknowns the finite context window cannot carry (LeWM uses 3 frames) and for imperfect conditionals. The proposal in this file is withdrawn as stated; see docs/22.
