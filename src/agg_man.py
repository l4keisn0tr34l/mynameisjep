import json,glob,numpy as np,sys
pat=sys.argv[1] if len(sys.argv)>1 else 'results/MAN_det_s*.json'
R=[json.load(open(f)) for f in sorted(glob.glob(pat))]
print(len(R),"seeds; kNN dist of REAL held-out latents to bank:",np.mean([r['ref_knn_real'] for r in R]).round(3))
for m in ("none","knn_snap","dae","dae_half"):
    print(m)
    for h in ("1","8","16","32"):
        e=[r[m]['err'][h] for r in R]; d=[r[m]['knn_dist'][h] for r in R]
        print(f"  h{h:>2}: pos-err {np.mean(e):.3f}±{np.std(e):.3f}   knn_dist {np.mean(d):.3f}")
