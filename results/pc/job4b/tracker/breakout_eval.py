# Breakout tuning evaluator (calibration games 1-16 of the OLD root only; RAM bytes 99/101 as a diagnostic, not labels)
import sys, json, numpy as np; sys.path.insert(0, 'results/pc/job4b/tracker')
from tune_tools import *
def evaluate(pal, sh=None, verbose=True):
    sh = sh or load('results/pc/job4b', 'Breakout')
    tr = dp.Tracker(pal, 'Breakout')
    R = np.concatenate([z['ram'] for z in sh]).astype(float)
    O = np.concatenate([z['obs'] for z in sh])
    P = np.stack([tr.points(f) for f in O])            # (N,2 objects,2)
    ball = P[:, 0]; v = np.isfinite(ball).all(-1)
    # reference RAM->pixel fit from the 79%-confident v1 detections is circular; use fixed fit from v1 (documented)
    px = 0.39936257*R[:, 99] - 19.63285279; py = 0.30440418*R[:, 101] + 2.86270948
    x0, y0, x1, y1 = pal['ball']['crop']
    inplay = (R[:, 101] > 0) & (px >= x0) & (px < x1) & (py >= y0) & (py < y1)
    near = np.hypot(ball[:, 0] - px, ball[:, 1] - py) <= 3
    rec = (v & inplay & near).sum() / inplay.sum(); fp = (v & ~(inplay & near)).sum()
    out = {'inplay': int(inplay.sum()), 'recall_proxy': float(rec), 'detected_total': int(v.sum()), 'detections_not_matching_ram': int(fp),
           'paddle_visible': float(np.isfinite(P[:, 1]).all(-1).mean())}
    miss = np.nonzero(inplay & ~(v & near))[0]
    out['miss_y_hist'] = np.histogram(py[miss], bins=[0, 20, 30, 40, 50, 56, 64])[0].tolist()
    return out, miss, px, py, O
if __name__ == '__main__':
    pal = json.load(open(sys.argv[1])); out, miss, px, py, O = evaluate(pal); print(json.dumps(out))
