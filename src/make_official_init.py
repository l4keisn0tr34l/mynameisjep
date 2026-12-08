"""Extract the official LeWM predictor tensors in heads.Flow key names -> ~/ext_repos/lewm_cache/heads/official_init.pt (shipped to the PC)."""
import sys, importlib.util
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
def load(n):
    s = importlib.util.spec_from_file_location(n, ROOT / f"src/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
I = load("idm_check"); T = I.T; off, _ = T.load("codex_gate20").load_model(); out = {}
for k, v in off.state_dict().items():
    for a, b in (("predictor.", "pred."), ("action_encoder.", "act."), ("pred_proj.", "out.")):
        if k.startswith(a): out[b + k[len(a):]] = v.detach().cpu().clone()
torch.save(out, I.HD.CK / "official_init.pt"); print(len(out), sum(v.numel() for v in out.values()) / 1e6, "M params")
