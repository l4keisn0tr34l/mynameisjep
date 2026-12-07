"""Boxing wrapper around src/diamond_probe_v2.py (probe file untouched, sha256 locked in manifests).
Runtime patches (results/pc/job4b/CHANGES.md items 4-5):
 * average_scores handles anchors without branch_* fields (same as diamond_v2_resummarize.py);
 * Tracker.points: optional rule key "merge": k. The colour mask is dilated by a k x k kernel before connected
   components; a component's area is its count of ORIGINAL mask pixels and its centre is the centroid of those pixels.
   Without "merge" behaviour is identical to the probe. Needed because Boxing fighters are large dithered sprites
   that fragment under plain 8-connectivity."""
import importlib.util, sys
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("diamond_probe_v2", Path(__file__).with_name("diamond_probe_v2.py"))
dp = importlib.util.module_from_spec(spec)
sys.modules["diamond_probe_v2"] = dp
spec.loader.exec_module(dp)

_orig_avg = dp.average_scores


def average_scores(rows):
    if not rows:
        return {}
    keys = list(dict.fromkeys(k for row in rows for k in row))
    full = [k for k in keys if all(k in row for row in rows)]
    out = _orig_avg([{k: row[k] for k in full} for row in rows])
    for k in keys:
        if k not in full:
            out.update(_orig_avg([{k: row[k]} for row in rows if k in row]))
    return out


def points(self, frame):
    result = np.full((len(self.rules), 2), np.nan)
    for i, group in enumerate(self.rules):
        found = []
        for rule in group:
            x0, y0, x1, y1 = rule["crop"]
            rgb = frame[y0:y1, x0:x1].astype(np.float32)
            diff = rgb[:, :, None] - np.asarray(rule["colors"], dtype=np.float32)
            mask = (np.square(diff).sum(-1).min(-1) <= rule["tolerance"] ** 2).astype("uint8")
            lo, hi = rule["area"]
            k = rule.get("merge")
            if not k:
                _, _, stats, centers = self.cv2.connectedComponentsWithStats(mask, connectivity=8)
                accepted = np.flatnonzero((stats[1:, 4] >= lo) & (stats[1:, 4] <= hi)) + 1
                found += [centers[j] + (x0, y0) for j in accepted]
                continue
            dil = self.cv2.dilate(mask, np.ones((k, k), np.uint8))
            n, labels = self.cv2.connectedComponents(dil, connectivity=8)
            ys, xs = np.nonzero(mask)
            lab = labels[ys, xs]
            for j in range(1, n):
                sel = lab == j
                if lo <= sel.sum() <= hi:
                    found.append(np.array([xs[sel].mean() + x0, ys[sel].mean() + y0]))
        if len(found) == 1:
            result[i] = found[0]
    return result


dp.average_scores = average_scores
dp.Tracker.points = points
if __name__ == "__main__":
    sys.argv[0] = str(Path(dp.__file__))
    dp.main()
