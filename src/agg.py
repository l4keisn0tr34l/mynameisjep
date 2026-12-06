import json,glob,numpy as np,collections
R=collections.defaultdict(list)
for f in sorted(glob.glob('results/*_s[0-9].json')):
    if not __import__('os').path.getsize(f): continue
    r=json.load(open(f))
    if not f.split('/')[-1].startswith('TSF'):
        n=r['name']; fr=r['free']; R[n].append([fr[k] for k in('8','16','32')]+[r['tf_mean']])
    else:
        n=r['name']
        for j in ('8','4','2'):
            fr=r[j]['free']; R[f"{n}/jump{j}"].append([fr.get(k,np.nan) for k in('8','16','32')]+[np.nan])
print("method                   h8        h16       h32     teacherforced   (n seeds)  [mean±sd, position RMS; mean-pred baseline ~0.256]")
for n,v in R.items():
    v=np.array(v); m=np.nanmean(v,0); s=np.nanstd(v,0)
    print(f"{n:26s}"+"  ".join(f"{a:.3f}±{b:.3f}" for a,b in zip(m,s))+f"  ({len(v)})")
