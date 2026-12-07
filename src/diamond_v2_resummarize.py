"""Re-run the final aggregation of src/diamond_probe_v2.py with a fixed average_scores (see CHANGES.md item 4).
The probe file is left byte-identical (its sha256 is locked in the run manifests); the fix is applied at runtime.
Per-anchor scores are read from the cache, so no model work is repeated. Usage: same arguments as the probe."""
import importlib.util, sys
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("diamond_probe_v2", Path(__file__).with_name("diamond_probe_v2.py"))
dp = importlib.util.module_from_spec(spec)
sys.modules["diamond_probe_v2"] = dp
spec.loader.exec_module(dp)
original = dp.average_scores


def average_scores(rows):
    if not rows:
        return {}
    keys = list(dict.fromkeys(k for row in rows for k in row))
    full = [k for k in keys if all(k in row for row in rows)]
    partial = [k for k in keys if k not in full]
    out = original([{k: row[k] for k in full} for row in rows])
    for k in partial:  # branch_* fields: only anchors with a valid branch
        sub = [row for row in rows if k in row]
        out.update(original([{k: row[k]} for row in sub]))
    return out


dp.average_scores = average_scores
sys.argv[0] = str(Path(dp.__file__))
dp.main()
