import pickle, numpy as np, pandas as pd
M,dn,asv,r,intra,G=pickle.load(open('groups.pkl','rb'))
rng=np.random.default_rng(0)
def stats(C_counts):
    a=C_counts[:,0:1]; B=C_counts[:,1:]
    X=np.log((B+0.5)/(a+0.5)); X=X-X.mean(0)
    S=np.cov(X.T)
    P=np.diag((1/B).mean(0)) + (1/a).mean()  # Poisson cov of ALR
    E=S-P
    ev=np.linalg.eigvalsh(E)[::-1]
    return ev, np.trace(S)/np.trace(P), X
res=[]; scores={}
for d,gs in G.items():
    for gi,g in enumerate(gs):
        if len(g)<3 or len(g)>12: continue
        cols=[asv[k] for k in g]
        sub=M.loc[dn==d,cols]
        sub=sub[cols[np.argmax(sub.sum().values)]].pipe(lambda s: sub[s>=300])
        order=sub.sum().sort_values(ascending=False).index
        sub=sub[order]; sub=sub.loc[:,(sub.mean()>=30)|(sub.columns==order[0])]
        if sub.shape[1]<3 or len(sub)<10: continue
        C=sub.values.astype(float)
        ev,od,X=stats(C)
        # null: multinomial with fixed proportions, same totals
        p=C.sum(0)/C.sum(); nulls=[]
        for _ in range(300):
            Cn=np.array([rng.multinomial(int(n),p) for n in C.sum(1)]).astype(float)
            evn,odn,_=stats(Cn); nulls.append((evn[0],odn))
        nulls=np.array(nulls)
        res.append(dict(donor=d,group=gi,k=sub.shape[1],n=len(sub),overdisp=round(od,2),null_od_95=round(np.quantile(nulls[:,1],.95),2),
                        top_excess_eig=round(ev[0],4),second=round(ev[1],4),null_top_95=round(np.quantile(nulls[:,0],.95),4),
                        rank1_frac=round(ev[0]/max(ev[ev>0].sum(),1e-9),2)))
        # PC1 score time series
        w,v=np.linalg.eigh(np.cov(X.T)); scores[(d,gi)]=pd.Series(X@v[:,-1],index=sub.index)
R=pd.DataFrame(res); pd.set_option('display.width',200); print(R.to_string())
# cross-group correlation of PC1 within donor (technical artifact check)
for d in G:
    ks=[k for k in scores if k[0]==d]
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            a,b=scores[ks[i]],scores[ks[j]]; idx=a.index.intersection(b.index)
            if len(idx)>=10: print(d,ks[i][1],ks[j][1],"n=",len(idx),"|corr PC1|=",round(abs(np.corrcoef(a[idx],b[idx])[0,1]),2))

import anndata
o=anndata.read_h5ad('../../data/bioml/adata.h5ad',backed='r').obs
tp=dict(zip(o.BioSample,o['Time point'].astype(int)))
print("\nlag-1 autocorrelation of PC1 (consecutive samples) and trend share:")
for k,s in scores.items():
    s=s.copy(); s.index=[tp[x] for x in s.index]; s=s.sort_index()
    if len(s)<15: continue
    gaps=np.diff(s.index.values)
    ac=np.corrcoef(s.values[:-1],s.values[1:])[0,1]
    sm=s.rolling(15,center=True,min_periods=5).mean()
    print(k,"n=",len(s),"median gap(days)=",np.median(gaps),"lag1 AC=",round(ac,2),"var share of 15-sample trend=",round(sm.var()/s.var(),2))
