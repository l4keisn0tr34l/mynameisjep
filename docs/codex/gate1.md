# Gate 1 · one-step sampler validation

One CPU job on seed 1. Validation uses clean two-frame contexts drawn from held-out 40-frame simulator paths, with randomized offsets so wall contacts enter the sample. The evaluator draws 32 next steps per context at 64 Euler steps.

Speed is the mean Euclidean displacement per ball. A turn exceeds 30° relative to the observed previous displacement. Contexts with undefined previous direction are excluded from the turn metric. Spread is the square root of the mean within-context unbiased variance, summed over the two displacement coordinates per ball and then averaged across balls and contexts before taking the root.

The simulator reference integrates the no-kick branch and 256 angular points for the kick branch with the original wall rules. The hidden-state conditional spread gives a lower bound on the two-frame conditional spread. A prediction from the two observed frames gives an upper bound via its squared error under the simulator law. The spread must exceed half of the upper bound to pass. The evaluator checks the reference against the unchanged simulator paths and the closed-form interior-ball speed, turn rate and spread before training.

The speed tolerance is ±3% and the permitted turn-rate ratio is [2/3, 1.5]. All three criteria must pass before Gate 2 begins.

## Attempt 1

Use 16,000 training paths to estimate a separate displacement standard deviation for each of the four position coordinates. Train a shared per-ball x-prediction network with a residual around observed motion, a motion-aligned basis, and wall distances as inputs. The training noise mixture draws half of its interpolation times uniformly and half as the square of a uniform draw to emphasize noisier states. Train for 10,000 AdamW updates with batches of 384 windows.

**PASS on the first attempt.** The held-out sample covered 8,192 contexts and 262,144 joint next-step draws.

| Metric | Sampler | Simulator reference | Gate comparison |
|---|---:|---:|---:|
| Mean speed | 0.03436692 | 0.03444027 | −0.213% relative error |
| Turn fraction | 8.70514% | 9.42805% | 0.9233× reference |
| Conditional spread | 0.01078370 | [0.01103883, 0.01169771] | 0.9219× the upper bound |

The held-out realized frames gave mean speed 0.03445469 and turn fraction 9.64355%. Training displacement standard deviations in ball/coordinate order were (0.02506410, 0.02521905) and (0.02526714, 0.02517776).

```sh
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  timeout 590s venv/bin/python -u src/codex_stoch.py --seed 1 --steps 10000 \
  --checkpoint /tmp/jepresearch-brief3-gate1.pt
```
