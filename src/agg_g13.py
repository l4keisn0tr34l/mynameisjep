import json,glob,re,collections,numpy as np
R=collections.defaultdict(list)
for f in sorted(glob.glob('results/g13/*.log')):
    for line in open(f):
        if line.startswith('{') and '"evaluated"' in line:
            r=json.loads(line); n=f.split('/')[-1].rsplit('_s',1)[0]; R[(n,r['k'])].append(r)
# baseline K=3,64 from gate8 flow results (seeds 1-3): evaluate fresh via same function for apples-to-apples
print("variant   K | h24 tail %      | signed deficit %  | h24 CRPS         | one-step inflow % | per-seed pass(def<=5,tail<2,inflow<.5)")
for (n,k),v in sorted(R.items()):
    g=lambda key:np.array([ (x[key]['24']*100 if key=='tail' else x[key]) for x in v])
    tail=g('tail'); d=g('deficit_pct'); c=g('crps'); inf=np.array([x['inflow']*100 for x in v])
    ok=[(abs(a)<=5)&(b<2)&(e<.5) for a,b,e in zip(d,tail,inf)]
    print(f"{n:5s} {k:3d} | {tail.mean():5.1f}±{tail.std():4.1f} | {d.mean():6.1f}±{d.std():5.1f} | {c.mean():.4f}±{c.std():.4f} | {inf.mean():.2f}±{inf.std():.2f} | {sum(ok)}/{len(v)}")
