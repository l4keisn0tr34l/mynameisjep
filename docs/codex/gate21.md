# Gate 21 — Frozen LeWM on the PushT mirror

## Steps 0–1 — Connectivity and provenance

**Step 0 PASS.** A shell HTTPS request to `huggingface.co` returned HTTP 200. The filesystem had 6.6 GiB free at startup.

The mirror is pinned to `ef7966e5f19b8fb1368ac6dab77a6cdd57696153`. Its card lists MIT, indexed Lance and Parquet viewer shards. It identifies the official source revision as `655cd446b9929369d7d406001da85c15d1457850`, archive SHA-256 `7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318`, and converter revision `85d325cc77449c3889e52b03ee7e561cb2fc0383`. The publisher claims source validation for all numeric fields and episode boundaries, mean pixel MAE of 0.112 intensity levels on 145 frames, and exact Lance–Parquet agreement on 130 sampled rows including JPEG bytes. These are publisher claims. [Pinned mirror card](https://huggingface.co/datasets/fracapuano/lewm-pusht/blob/ef7966e5f19b8fb1368ac6dab77a6cdd57696153/README.md)

The card lists 18,685 episodes and 2,336,736 raw rows, versus roughly 20,000 episodes and 3.92 million rows in the plan's paper reference. Those are shortfalls of about 6.6% and 40.4%, respectively. The official archive's row count and action statistics require direct comparison. Mirror-only measurements are reference-distribution diagnostics with episodes held out from probe fitting. [Paper](https://arxiv.org/html/2603.19312)
