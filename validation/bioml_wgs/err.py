import pickle, numpy as np
db,full,counts=pickle.load(open('state.pkl','rb'))
tot={s:sum(v.values()) for s,v in counts.items()}
top=sorted(tot,key=tot.get,reverse=True)[:30]
B="ACGT"
fr=[]
for s in top:
    nb=[]
    for i in range(len(s)):
        for b in B:
            if b!=s[i]:
                t=s[:i]+b+s[i+1:]
                if t in tot: nb.append(tot[t])
    nb=sorted(nb,reverse=True)
    fr.append((np.quantile(nb,.9)/tot[s], np.quantile(nb,.99)/tot[s]))
fr=np.array(fr)
print("top-30 ASVs: 90th-pct 1-mismatch neighbor / parent: median %.4f, q90 %.4f"%(np.median(fr[:,0]),np.quantile(fr[:,0],.9)))
print("99th-pct neighbor / parent: median %.4f"%np.median(fr[:,1]))
