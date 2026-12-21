import pickle, numpy as np, pandas as pd, anndata, networkx as nx
db,full,counts=pickle.load(open('state.pkl','rb'))
o=anndata.read_h5ad('../../data/bioml/adata.h5ad',backed='r').obs
donor=dict(zip(o.BioSample,o['Patient ID']))
tot={s:sum(v.values()) for s,v in counts.items()}
asv=[s for s in tot if tot[s]>=2000 and len(s)==253]
samples=sorted({k for s in asv for k in counts[s]})
M=pd.DataFrame({s:counts[s] for s in asv}).reindex(samples).fillna(0)
dn=pd.Series([donor.get(x) for x in samples],index=samples)
dense=[d for d,c in dn.value_counts().items() if c>=10]
arr=np.array([list(s) for s in asv]); print(len(asv),"ASVs >=2000 reads; dense donors",dense)
rows=[]
for i in range(len(asv)):
    h=(arr!=arr[i]).sum(1)
    for j in np.where((h>=1)&(h<=10))[0]:
        if tot[asv[j]]>tot[asv[i]] or j==i: continue  # i is dominant
        a,b=M[asv[i]],M[asv[j]]
        absent=((a>=500)&(b==0)).sum()/max((a>=500).sum(),1)
        for d in dense:
            m=(dn==d)&(a>=300)&(b>=30)
            if m.sum()<8: continue
            lr=np.log(b[m]/a[m]); pv=(1/a[m]+1/b[m]).mean()
            rows.append(dict(i=i,j=j,ham=int(h[j]),donor=d,n=int(m.sum()),ratio=float(np.exp(lr.median())),
                             absent=absent,overdisp=lr.var()/pv,sd=lr.std()))
r=pd.DataFrame(rows)
intra=r[(r.ratio>0.03)&(r.absent<0.02)&(r.overdisp<6)]
print(len(r),"pair-donor combos;",len(intra),"look intragenomic")
print(intra.sort_values('n',ascending=False).head(15).to_string())
print("overdispersion (var/Poisson var) of intragenomic-like pairs: quantiles",intra.overdisp.quantile([.1,.5,.9]).round(2).tolist())
print("for comparison, other pairs (ratio>3%):",r[(r.ratio>0.03)&~r.index.isin(intra.index)].overdisp.quantile([.1,.5,.9]).round(1).tolist())
# connected components per donor
G={}
for d,g in intra.groupby('donor'):
    gr=nx.Graph(); gr.add_edges_from(zip(g.i,g.j)); G[d]=[sorted(c) for c in nx.connected_components(gr)]
    print(d,"groups:",[len(c) for c in G[d]])
pickle.dump((M,dn,asv,r,intra,G),open('groups.pkl','wb'))
