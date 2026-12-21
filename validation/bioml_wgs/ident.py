import pickle, pandas as pd, numpy as np
db,full,counts=pickle.load(open('state.pkl','rb'))
r,cand,top=pickle.load(open('denovo.pkl','rb'))
idx=sorted(set(cand.i)|set(cand.j))
for k in idx[:20]:
    hits=full[full.inner==top[k]]
    names=hits.genome_name.str.split().str[:2].str.join(' ').value_counts().head(3).to_dict()
    print(k, sum(counts[top[k]].values()), names if names else "NO EXACT MATCH IN PATRIC")
# PATRIC genomes containing both ASV1 and ASV4
for a,b in [(1,4),(1,12),(18,60),(23,24)]:
    ga=set(full[full.inner==top[a]].genome); gb=set(full[full.inner==top[b]].genome)
    both=ga&gb
    print((a,b),"genomes with a:",len(ga),"with b:",len(gb),"both:",len(both), full[full.genome.isin(both)].genome_name.unique()[:3])
