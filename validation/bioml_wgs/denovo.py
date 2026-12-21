import pickle, pandas as pd, numpy as np, anndata
db,full,counts=pickle.load(open('state.pkl','rb'))
obs=anndata.read_h5ad('../../data/bioml/adata.h5ad',backed='r').obs[['BioSample','Patient ID','Time point']]
donor=dict(zip(obs.BioSample,obs['Patient ID']))
tot={s:sum(v.values()) for s,v in counts.items()}
top=sorted(tot,key=tot.get,reverse=True)[:400]
top=[s for s in top if len(s)==253]
samples=sorted({k for s in top for k in counts[s]})
M=pd.DataFrame({s:counts[s] for s in top}).reindex(samples).fillna(0)
arr=np.array([list(s) for s in top])
res=[]
for i in range(len(top)):
    h=(arr[i+1:]!=arr[i]).sum(1)
    for j in np.where((h>=1)&(h<=4))[0]+i+1:
        a,b=M[top[i]],M[top[j]]
        ok=(a>=100)&(b>=100)
        if ok.sum()<8: continue
        lr=np.log(b[ok]/a[ok]); d=pd.Series([donor.get(x) for x in lr.index],index=lr.index)
        # co-occurrence: fraction of samples with a>=500 where b==0
        absent=((a>=500)&(b==0)).sum()/max((a>=500).sum(),1)
        within=lr.groupby(d).std().dropna(); 
        res.append(dict(i=i,j=j,ham=int((arr[i]!=arr[j]).sum()),n=int(ok.sum()),ndonor=d.nunique(),
            median_ratio=float(np.exp(lr.median())),sd_all=lr.std(),sd_within=within.median() if len(within) else np.nan,absent_frac=absent,
            pois_sd=float(np.sqrt(1/a[ok]+1/b[ok]).median())))
r=pd.DataFrame(res)
# candidate intragenomic pairs: never absent when partner abundant, ratio not tiny
cand=r[(r.absent_frac<0.02)&(r.median_ratio>0.05)].sort_values("n",ascending=False)
pd.set_option('display.width',200)
print(len(r),"pairs;",len(cand),"look intragenomic (co-occur always, ratio>5%)")
print(cand.head(25).to_string())
print("\nmedian within-donor sd(log ratio):",cand.sd_within.median(),"  median Poisson-only sd:",cand.pois_sd.median())
pickle.dump((r,cand,top),open('denovo.pkl','wb'))
