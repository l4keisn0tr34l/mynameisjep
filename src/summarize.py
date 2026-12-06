import json,glob,sys
sd=sys.argv[1] if len(sys.argv)>1 else 's0'
for f in sorted(glob.glob(f'results/*_{sd}.json')):
    r=json.load(open(f)); fr=r['free']
    print(f"{r['name']:16s} real={r['probe_real']:.3f} tf={r['tf_mean']:.3f} free1={fr['1']:.3f} 8={fr['8']:.3f} 16={fr['16']:.3f} 32={fr['32']:.3f} (mean-baseline {r['mean_baseline']:.3f}) rank32={r['eff_rank']['32']:.1f}/{r['real_rank']:.1f} std32={r['lat_std']['32']:.2f}/{r['real_std']:.2f}")
