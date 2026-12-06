# Gate 3 · separating Euler bias from network error

## Task A · exact interior posterior and Gate 2 Euler sampler

Let \(v=p_1-p_0\) be the last physical displacement of one ball and \(r=\|v\|\). A ball qualifies when the current position is farther than \(r+10^{-6}\) from every wall. The preceding move ended away from a wall, so it revealed the speed and heading. Every possible next move also stays inside the walls. With \(S\) the diagonal matrix of Gate 2's coordinate standard deviations, the next normalized displacement \(x_1\) equals \(d=S^{-1}v\) with probability \(1-q\). With probability \(q=0.05\), it equals \(a(\theta)=rS^{-1}(\cos\theta,\sin\theta)\) for a uniform angle. Given both balls' contexts, the kick laws and Gaussian noises factor over balls.

Gate 2 uses \(z_\tau=(1-\tau)\epsilon+\tau x_1\) with \(\epsilon\sim\mathcal N(0,I)\). Define \(L(x)=\exp[-\|z_\tau-\tau x\|^2/(2(1-\tau)^2)]\) and let \(\langle\cdot\rangle\) denote the uniform angular average. Bayes' rule gives the Bayes-optimal x-prediction for the training MSE,

\[
m_\tau(z)=\frac{(1-q)L(d)d+q\langle L(a(\theta))a(\theta)\rangle}
{(1-q)L(d)+q\langle L(a(\theta))\rangle}.
\]

The implementation evaluates the angular integrals by periodic quadrature in float64, retaining Gate 2's per-coordinate scales. It passes this posterior mean to the original `codex_stoch.sample`. On its grid \(\tau_i=i/K\), the velocity is \((m_{\tau_i}(z_i)-z_i)/(1-\tau_i)\) and the Euler update is \(z_{i+1}=z_i+(m_{\tau_i}(z_i)-z_i)/(K-i)\). At \(K=1\) the sampler returns \((1-q)v\) in physical units for every noise draw, so the true speed deficit is exactly 5%. For every finite \(K\), the last update returns a posterior mean. Its physical norm is bounded by \(r\) because the posterior is supported on the circle of radius \(r\).

The CPU run recreates the normalization from each seed's 16,000 simulated training paths. It replays each Gate 2 seed's 1,024 held-out paths, offsets and Gaussian draws (16 draws per ball), and scores eligible balls. The denominator is the mean true conditional speed \(\|v\|\), which agrees with the realized next speed to float32 position precision. Estimates are averaged over the three seeds as in Gate 2. Monte Carlo standard errors condition on the selected contexts and use the within-ball variance across Gaussian draws. The available seed-1 checkpoint is evaluated on the same selected balls and noise, with its full-context h1 scores independently replayed for comparison.

```sh
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  venv/bin/python -u src/codex_gate3.py --checkpoint /tmp/jepresearch-brief3-gate1.pt
```

The interior mask retained 1,722, 1,692 and 1,687 of 2,048 ball contexts in seeds 1–3, respectively, for 81,616 Gaussian draws per \(K\). Doubling the angular grid with `--quadrature-factor 2` changed the largest per-seed estimate by \(2.3\times10^{-14}\) percentage points or less. The seed-1 checkpoint replay recovered all six full-context h1 scores in Gate 2 to the reported precision. The last two columns pair the oracle and trained denoiser on exactly the same interior contexts and draws.

| Euler steps \(K\) | Oracle interior deficit, three-seed mean (%) | MC SE (pp) | Gate 2 full-context deficit, three-seed mean (%) | Seed 1 oracle interior (%) | Seed 1 learned interior (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.00000 | 0 (exact) | 4.92 | 5.00000 | 5.19372 |
| 2 | 3.16473 | 0.02660 | 3.26 | 3.15037 | 3.22742 |
| 4 | 0.55619 | 0.00951 | 1.15 | 0.57625 | 1.29972 |
| 8 | 0.06323 | 0.00120 | 0.76 | 0.06340 | 0.78697 |
| 16 | 0.00954 | 0.00015 | 0.27 | 0.00959 | 0.20867 |
| 64 | 0.00042 | 0.000007 | −0.05 | 0.00042 | 0.00105 |

**Both mechanisms contribute.** Euler with an exact denoiser explains most of the measured deficit at \(K=1,2\) and gives the same declining trend. The oracle deficit is roughly half as large as the full-context deficit at \(K=4\), 8% as large at \(K=8\), and 4% as large at \(K=16\). With walls excluded and identical draws in seed 1, the learned denoiser adds 0.72, 0.72 and 0.20 percentage points at \(K=4,8,16\), respectively. The oracle reproduces the magnitude at \(K=1,2\). The intermediate-step gaps establish a learned denoiser contribution in the matched seed. The other two learned seeds enter through the published full-context means. Both seed-1 samplers are near zero on the interior at \(K=64\). The fixed-radius bound forces the oracle deficit to be nonnegative at every \(K\).

At \(K=1\) the oracle has zero conditional displacement variance. The true displacement covariance has trace \(r^2[1-(1-q)^2]\) because every outcome has norm \(r\) and the mean is \((1-q)v\). True speed itself is constant given the context. In a wall-free autoregressive run that extends the kick law to any fed-back radius, the \(K=1\) recurrence is \(v_h=(1-q)^h v_0\). This idealized extension gives speed ratios of 0.440 at h16 and 0.292 at h24 and permits fed-back radii below the simulator's initial speed range. For \(K>1\) the table tests h1 mean speed. Its Monte Carlo errors quantify uncertainty in that mean estimate.

## Task B · prior art and novelty

### Coarse sampling and mean shrinkage

- **Shortcut Models** gives the generic Task A mechanism in §2 and Fig. 2. Even with the correct instantaneous flow field, a large Euler step follows a direction averaged over several plausible targets and can land between modes. **Endpoint Distribution Matching** gives the complementary exact Gaussian calculation in Appendix A.5. A posterior-mean denoiser reduces marginal variance, while the exact probability-flow map preserves the target marginal variance. **Geometry-Aware Discretization Error** separately derives covariance errors with an exact score for Gaussian diffusion targets, with dependence on the sampler and schedule. [arXiv:2410.12557](https://arxiv.org/html/2410.12557), [arXiv:2611.17194](https://arxiv.org/html/2611.17194), [arXiv:2605.08392](https://arxiv.org/html/2605.08392)

### Autoregressive rollouts

- **Diagonal Distillation** is the closest prior art. It explicitly reports motion attenuation with few-step denoising in streaming autoregressive video, discusses error propagation across chunks, and finds that motion established by early chunks affects later chunks under asymmetric step budgets. Its intervention aligns noise levels across chunks and uses implicit optical-flow features to supervise motion. The measurements concern distilled video and chunk-level motion. [arXiv:2603.09488](https://arxiv.org/html/2603.09488)
- **Stochastic Video Generation with a Learned Prior** established the loss of detail from averaging plausible futures. **Self Forcing** demonstrated compounding error in few-step autoregressive diffusion and used self-generated context and sequence-level supervision to address exposure bias. **Disen-Forcing** found that drift can depress long-horizon Dynamic Degree and that conditioning all heads on a pinned first frame biases the distillation toward low-motion outputs. These are additional routes to motion degradation in rollouts. [arXiv:1802.07687](https://arxiv.org/abs/1802.07687), [arXiv:2506.08009](https://arxiv.org/html/2506.08009), [arXiv:2611.02822](https://arxiv.org/html/2611.02822)
- The world-model inference budgets are real. **Dreamer 4** uses step-size-conditioned shortcut forcing and describes high-quality sampling in two or four steps. **JEDI** lists three Euler steps in its sampling hyperparameters, with churn enabled for stochastic experiments. These settings motivate the comparison. [arXiv:2509.24527](https://arxiv.org/html/2509.24527), [arXiv:2605.13013](https://arxiv.org/html/2605.13013)

### Existing fixes

- **Stochastic samplers.** Score-based diffusion provides a stochastic reverse SDE. EDM adds optional noise during sampling via churn. How much stochasticity helps at a given step budget depends on the schedule and target, and exact-score analysis already finds regimes that favor less at smaller budgets. [arXiv:2011.13456](https://arxiv.org/abs/2011.13456), [arXiv:2206.00364](https://arxiv.org/abs/2206.00364), [arXiv:2605.08392](https://arxiv.org/html/2605.08392)
- **Distribution-level objectives.** DMD2 trains a fast student to match a target distribution. ESP uses a strictly proper energy score to train a noise-conditioned, one-step generator directly on multimodal action targets. Its controlled two-branch example includes a one-step flow baseline that concentrates between modes. For video, Diagonal Distillation and MoGAN add motion-specific objectives to few-step distillation. [arXiv:2405.14867](https://arxiv.org/abs/2405.14867), [arXiv:2610.07696](https://arxiv.org/html/2610.07696), [arXiv:2603.09488](https://arxiv.org/html/2603.09488), [arXiv:2511.21592](https://arxiv.org/abs/2511.21592)
- **Learned long steps.** Consistency models learn a direct map to the data end of a trajectory. Shortcut models learn step-size-conditioned updates by bootstrapping two shorter steps, the approach already used in Dreamer 4 and in Gate 2's comparator. [arXiv:2303.01469](https://arxiv.org/abs/2303.01469), [arXiv:2410.12557](https://arxiv.org/html/2410.12557), [arXiv:2509.24527](https://arxiv.org/html/2509.24527)
- **Noise-level shifts and time grids.** Stable Diffusion 3 applies a resolution-dependent timestep shift equivalent to a log-SNR shift. Instance-Aware Discretizations tunes few-step time allocations and tests them on latent video flow matching. These change where a fixed inference budget evaluates the field. [arXiv:2403.03206](https://arxiv.org/html/2403.03206), [arXiv:2603.17671](https://arxiv.org/html/2603.17671)

### Verdict

**The broad claim is already known, and Task A supports only a testbed-specific prediction.** Mean shrinkage under coarse integration and motion attenuation in few-step autoregressive video both have direct prior art. The new evidence here is the six-point exact-posterior control for this kick process and the matched comparison that quantifies how much the learned denoiser adds. The analytic compounding prediction applies at \(K=1\) under the stated extension of the wall-free dynamics. [arXiv:2410.12557](https://arxiv.org/html/2410.12557), [arXiv:2611.17194](https://arxiv.org/html/2611.17194), [arXiv:2603.09488](https://arxiv.org/html/2603.09488)

The open question from this comparison is whether a quantitatively calibrated one-step transition error predicts mean motion and conditional displacement variance through long rollouts at \(K>1\) in learned latent models. That requires evaluating the bias on fed-back contexts, where speeds, directions and the conditioning distribution change, and checking solver, denoiser and rollout effects at the same evaluation budget. Gate 2's late-horizon speed and Gate 3's clean-context speed estimates give different pieces of that test.
