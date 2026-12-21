import pickle, numpy as np, pandas as pd
db,full,counts=pickle.load(open('state.pkl','rb'))
c=db[db.n_contigs.astype(int)==1]
out=[]
for gid,d in c.groupby("genome"):
    groups=d.groupby("inner").oor_distance.apply(np.array)
    # log ratio of group k vs rest: d/dr log( sum exp(-d_k r) ) at r ~ ln1.5
    r0=np.log(1.5)
    def dlog(ds): w=np.exp(-ds*r0); return -(w*ds).sum()/w.sum()
    allds=np.concatenate(groups.values)
    s=max(abs(dlog(g)-dlog(allds)) for g in groups.values)
    out.append(s)
s=np.array(out)
print("complete genomes:",len(s))
print("sensitivity |d log(variant share)/d logPTR| quantiles:",np.quantile(s,[.1,.25,.5,.75,.9]).round(3))
# change in variant share going PTR 1.2 -> 1.6 (typical gut range)
dl=np.log(1.6)-np.log(1.2)
print("=> % change in variant share for PTR 1.2->1.6, median genome:",round(100*(np.exp(np.median(s)*dl)-1),1),"% ; 90th pct:",round(100*(np.exp(np.quantile(s,.9)*dl)-1),1),"%")
for frac in [0.05,0.10]:
  need=(2/((np.median(s)*0.3)**2))
  print(f"Poisson-only minor-variant reads to resolve dlogPTR=0.3 at 1 SE (median genome): ~{need:.0f}")
