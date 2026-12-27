import pandas as pd, numpy as np
rows=[]; allrows=[]
rng=np.random.default_rng(0)
def boot(d, parts, B=4000):
    # d: per-draw differences (0/±1) with partition labels; bootstrap partitions
    P=np.unique(parts); g={p:d[parts==p] for p in P}; out=[]
    for _ in range(B):
        s=rng.choice(P,len(P)); out.append(np.concatenate([g[p] for p in s]).mean()*100)
    return np.percentile(out,[2.5,97.5])
for cfg in ['experiment','experiment_loose']:
  for ds,det in [('dfire_cvall','yolo26s'),('dfire_cvall','rfdetr-s'),('cctv_gun_cvall','rfdetr-s'),('cctv_gun_cvall','yolo26s')]:
    a=pd.read_parquet(f'detpt_{cfg}/{ds}_{det}.parquet'); b=pd.read_parquet(f'shuffle_ctrl/{cfg}/{ds}_{det}_s0.parquet')
    b=b.assign(method='shuf')
    x=pd.concat([a,b])
    if 'calls_per_1k' not in x: x['calls_per_1k']=np.nan
    x['calls_per_1k']=x['calls_per_1k'].astype(float); x['ret']=~x.infeasible.astype(bool)
    key=['partition','draw','n_cal','alpha','beta','delta']
    w=x.pivot_table(index=key,columns='method',values='ret',aggfunc='first').reset_index()
    v=x.set_index(key+['method']).violation.unstack('method').reset_index()
    c=x.set_index(key+['method']).calls_per_1k.unstack('method').reset_index()
    w=x.set_index(key+['method']).ret.unstack('method').reset_index()
    w['ds']=ds; w['det']=det
    allrows.append(w.assign(viol_shuf=v.shuf.values, calls_shuf=c.shuf.values, calls_orig=c.ours_pt.values))
    nmax=w.n_cal.max()
    for (al,be),g in w[(w.delta==0.1)&(w.n_cal==nmax)].groupby(['alpha','beta']):
        o=g.ours_pt.astype(int).values; s=g.shuf.astype(int).values; dp=g.det_pt.astype(int).values
        if (o.sum()+s.sum()+dp.sum())==0 or (o.all() and s.all() and dp.all()): continue
        rows.append(dict(ds=ds,det=det,n=nmax,alpha=al,beta=be,det_pt=dp.mean()*100,orig=o.mean()*100,shuf=s.mean()*100,
            both=int((o&s).sum()),orig_only=int((o&~s.astype(bool)).sum()),shuf_only=int((~o.astype(bool)&s.astype(bool)).sum()),
            d_orig_shuf=(o-s).mean()*100, ci=np.round(boot(o-s,g.partition.values),1), d_shuf_det=(s-dp).mean()*100,
            ci2=np.round(boot(s-dp,g.partition.values),1)))
r=pd.DataFrame(rows); pd.set_option('display.width',250); print(r.to_string())
A=pd.concat(allrows)
for (ds,det),g in A.groupby(['ds','det']):
    g1=g[g.delta==0.1]
    print(ds,det,'mean over pairs&sizes d0.1: det_pt %.1f orig %.1f shuf %.1f'%(g1.det_pt.mean()*100,g1.ours_pt.mean()*100,g1.shuf.mean()*100))
for d in [0.1,0.05,0.01]:
    g=A[A.delta==d]
    mx=g.groupby(['ds','det','n_cal','alpha','beta']).viol_shuf.mean().max()*100
    print('delta',d,'max shuffled exceedance %',round(mx,2))
r.to_csv('shuffle_table.csv',index=False)
