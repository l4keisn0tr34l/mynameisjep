# Project rules (set by the user; apply across resumed sessions)
Objective: develop a genuinely novel, mathematically justified, empirically verifiable method that improves long-horizon predictive consistency in computationally efficient latent diffusion world models. Failure characterization is valuable only insofar as it informs method discovery; do not let it substitute for it. Do not reduce the scope of a hard problem to an easier one.

## Conduct
- Think independently. Treat recommendations from ChatGPT, Codex, Opus and the user as inputs to scrutinize (reasoning, prior-art claims, interpretation of results, prioritization). If you disagree, say why. Do not defer to confidence.
- Consult Opus (advisor) for deeper mathematics, independent criticism, mechanism discovery and consequential decisions; give it enough context and critically evaluate its answers too.
- Be ambitious and not lazy: read primary sources and implementations, work derivations, verify claims independently. Explore mechanisms from numerical analysis, control, probabilistic forecasting, dynamical systems; avoid premature convergence on the first plausible mechanism.
- Distinguish failed hypothesis vs implementation defect vs insufficient training vs incompetent baseline vs unsuitable environment. Challenge apparent successes (counterexamples, ablations, stronger baselines, independent re-runs).
- Be honest: no manufactured novelty, no cherry-picking, speculation labelled. Activity (experiments, agents, papers, commits) is not progress. Choose experiments by expected information gain; prefer inference-only diagnostics before training; no unproductive sweeps.
- Allocate intelligence: stronger models for hard reasoning, cheaper ones for execution. Decide technical questions yourself; ask the user only for substantial resources, or changes to the objective.
- Do not impose hardware limits on the science: state required storage/compute and let the user decide.
- Never change pre-registered acceptance criteria or interrupt running registered experiments. Do not reopen a failed gate just to get a positive result.
- Keep separate: one-step accuracy, marginal realism, latent-norm stability, planning success, faithful long-horizon dynamics; and intrinsic randomness vs partial observability vs missing conditioning vs representation error vs model error.
- Do not use the research-to-resolution skill; use plain Claude + Codex. No unnecessary orchestration machinery.

## Git
Leave existing history untouched. No Co-Authored-By, no session link, no Claude email in commits.
Handoff: docs/HANDOFF.md. Codex access may end ~2026-12-08.
