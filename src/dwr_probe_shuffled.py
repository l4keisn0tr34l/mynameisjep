import sys, json; sys.argv=["x","test4"]
from pathlib import Path; import numpy as np, torch
__file__="/home/paprika/jepresearch/src/dwr_probe.py"; exec(open(__file__).read().split("g = [roll_from")[0])
d=np.load(ROOT/"results/dwr_probe_test4.npz"); imp=d["imp"]
# shuffled control: residual from ANOTHER anchor at the same step (same direction distribution, not state-specific)
rg=np.random.default_rng(1); out=[]
with torch.inference_mode(): onestep=[torch.cat([f(zt[s:s+64,k:k+3],at[s:s+64,k:k+3]) for s in range(0,N,64)]).cpu().numpy() for k in range(H)]
for k in range(H):
    r=onestep[k]-z[:,3+k]; perm=rg.permutation(N); g1=roll_from(k+1) if k+1<H else z[:,2+H]
    gs=roll_from(k,first=torch.as_tensor(z[:,3+k]+r[perm],device=dev)); out.append(np.linalg.norm(dec(gs)-dec(g1),axis=-1))
sh=np.stack(out,1); print("actual/shuffled mean ratio",imp.mean()/sh.mean(),"median per-term ratio",np.median(imp/np.maximum(sh,1e-6)))
json.dump({"actual_over_shuffled_mean_ratio":float(imp.mean()/sh.mean()),"median_ratio":float(np.median(imp/np.maximum(sh,1e-6)))},open(ROOT/"results/dwr_probe_test4_shuffled.json","w"))
