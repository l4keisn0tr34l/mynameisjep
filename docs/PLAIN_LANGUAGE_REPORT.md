# What we did and why: a plain-language report

*For explaining to your senior or anyone else. Numbers are real results from our logs; the technical record is in `docs/05_report.md`. Where something is a guess, it says so.*

---

## 1. The question, in one paragraph

A **world model** is an AI that imagines the future. You show it what a scene looks like now and tell it the actions you plan to take, and it predicts what will happen next. Robots and game-playing AIs use these to "think before acting".

The catch: the further ahead it imagines, the more it goes wrong. **Analogy:** a game of telephone. Each step passes on a slightly distorted message, and after many steps the message has little to do with the original.

Our research question: **what actually limits how well these models stay accurate over long imagined futures (the specific kind we study works with compressed "summaries" of images, called latents), and can we invent a new training or prediction trick that fixes it without making the model slower?**

The goal is a *new* method that is mathematically justified and tested fairly, not just a list of failures. We are not there yet. Below is honestly where we are.

---

## 2. Three ideas you need (all analogies)

- **Latent / "summary".** Instead of predicting every pixel, the model works on a compact summary of the image, like thinking about a chess position as "knight on f3" and not as a photograph of the board.
- **Probe / readout.** To check whether the model's imagined summary is *right*, we need to translate it back into real things (where is the block? where is the agent?). A probe is that translator. **Analogy:** a thermometer. If the thermometer itself is bad, you can't tell whether the patient is sick. A lot of our work was about checking the thermometer.
- **Floor.** Even a perfect model's summary read through our translator is a little off, because the translator isn't perfect. That leftover error is the *floor*. We only count error **above the floor**, otherwise we'd blame the model for the translator's mistakes.

---

## 3. What we did, in order

### Step 1: Choose something to study
We studied two kinds of models: a "summary-based" one called LeWorldModel (LeWM) playing **PushT** (a little agent pushes a T-shaped block to a target), and a pixel-based "diffusion" one (DIAMOND, and later a model from a benchmark called MMBench2). Diffusion models generate by starting from noise and refining it step by step, like a sculptor chipping away at a block.

### Step 2: Look for where long-horizon error comes from (on LeWM PushT)
Main finding: nearly all the growing error is about the **block**, specifically at moments of **contact** (when the agent touches and pushes the block). The agent's own movement is predicted fine. **Analogy:** predicting where a snooker ball goes before and after a collision. The collision is where tiny mistakes explode.

We also checked several tempting explanations and **ruled them out as the main cause**:
- "The model is in situations it never saw in training" → no relationship to the error.
- "It can't tell how fast things are moving" → it mostly can, and that doesn't track the error growth.
- "An extra check using inverse dynamics (guess the action from before/after) could warn us when the rollout is going wrong" → no, it is blind to exactly the block errors we care about.

### Step 3: Try fixes that people published ideas for (all on frozen LeWM)
We tried training the model on its own multi-step predictions (so it learns to handle its own mistakes), an alternative "flow" prediction head, groups of models averaged together, and a loss that focuses on the directions that matter for the block. **None clearly helped.** Important fairness note: the official model was actually *better* than the versions we trained ourselves, so some of those comparisons were against weaker baselines. When we later fine-tuned *from* the official model, it still gave no gain.

### Step 4: The "oracle" experiment (R2), and why we threw it out
Idea: give the model the *true* future at every step during training. If even that doesn't help, fixing errors in this way is hopeless. The model we trained for this turned out to be badly trained (it didn't even beat a simpler model at its own training goal). So **it told us nothing**. We withdrew our first reading of it. Lesson: a failed experiment is only informative if the experiment was set up well.

### Step 5: A promising correlation, then a test (R3)
We found that error measured **along the directions the translator cares about** predicts how wrong the block position ends up much better than raw error does. We checked this wasn't a fluke (a second independent translator; separating contact from non-contact moments). It held up.
But a correlation isn't a cure. We tested the cure directly (R3): train the model to be accurate specifically in those directions. **Result: no improvement** (15.8 px of block error for the control vs 16.2 for the new loss; the official untouched model scored 15.5), and the agent's accuracy got worse. So this idea is *not* a method. We wrote down the test rules **before** running it, so we couldn't move the goalposts afterwards.

### Step 6: Atari / diffusion on other testbeds (done by the second computer, the "PC agent")
We tried to measure drift on a pixel diffusion model in Atari games, and on the **MMBench2 cup-and-ball** task. Findings:
- The Atari measurement was inconclusive (our measuring tool wasn't reliable on some games).
- On cup-and-ball, the model stayed good. Its error rose until about step 32 and then **stayed flat all the way to step 256** (it stayed about half as wrong as a model given shuffled actions, so it is still following the real trajectory). We did **not** find the "telephone game" drift we were looking for in that setting.
- An early version of that experiment was untrustworthy because the translator didn't work properly on the model's generated images. We fixed it by retraining the translator on images that had gone through the same pipeline, and the conclusion didn't change.

---

## 4. What we actually know now

| Question | Answer so far |
|---|---|
| Does long-horizon error grow in LeWM on PushT? | Yes, mostly the block at contact. |
| Is it caused by the obvious suspects (unfamiliar inputs, speed blindness, etc.)? | Not that we could show. |
| Do published training tricks fix it? | Not in our tests, with caveats about baseline strength. |
| Did we find a new method? | **No.** |
| Does the diffusion model on cup-and-ball drift? | No; error levels off. |

An honest summary: we've done a lot of careful elimination, we've built trustworthy measuring tools, and we've avoided fooling ourselves (several of our own early readings were corrected). But we have not yet found something that works.

---

## 5. The open mystery, and the next step

**Is that 15-pixel contact error really the model's fault, or is it partly unavoidable?**
**Analogy:** if you nudge a snooker ball by a hair, after a collision the ball may end up somewhere quite different. If even a perfect model would be stuck with that uncertainty (because tiny unknowns in the starting position get amplified at contact), then no amount of retraining a fixed-answer model will fix it. A model that gives a *spread of possible outcomes* (which diffusion models naturally can) might be the right tool, and that would be a real, defensible direction for a new method.

To test it we'd run the actual PushT physics simulator, nudge the starting state by a tiny amount, replay the same actions and see how far the outcomes spread. We haven't done this because it needs installing a physics simulator (about 15-20 GB temporarily on the second computer) and you had asked us not to build tooling we'd later throw away. **This is your decision** (see `docs/DECISION_MEMO_2026-12-08.md`).

---

## 6. How to explain it to your senior in 30 seconds

> "We're studying why AI models that imagine the future get worse the further ahead they look. On a pushing task, almost all the drift comes from the moment the agent touches the block. We tested the main explanations and the main published fixes and none of them worked, and we made sure our measurements were trustworthy by checking the measuring tools themselves. The remaining question is whether that contact error is partly unavoidable randomness, which would point toward models that predict a range of outcomes instead of one answer. Testing that needs a physics simulator, and we're waiting on a go-ahead."

## 7. Things we're careful about (worth saying out loud)

- We write the pass/fail rules **before** running an experiment, and we publish the null results too.
- We separate "the model is bad" from "our measuring tool is bad" from "we trained it badly".
- Two AI helpers (a stronger "advisor" model and a second computer) are used to double-check each other. We questioned their conclusions too and corrected several of our own.
- Everything is in the git history, with a morning report (`docs/MORNING_REPORT.md`) and a decision memo for choosing the next step.
