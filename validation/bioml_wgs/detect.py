import pickle, pandas as pd, numpy as np, collections
db,full,counts=pickle.load(open('state.pkl','rb'))
tot={s:sum(v.values()) for s,v in counts.items()}
nsamp={s:len(v) for s,v in counts.items()}
db["reads"]=db.inner.map(lambda s: tot.get(s,0)); db["nsamp"]=db.inner.map(lambda s: nsamp.get(s,0))
g=db.groupby("genome")
rows=[]
for gid,d in g:
    u=d.drop_duplicates("inner")
    det=(u.reads>0)
    rows.append(dict(genome=gid,name=d.genome_name.iloc[0],ncopies=len(d),nvar=len(u),ndet=det.sum(),
        maxreads=u.reads.max(),minreads=u.reads.min(),complete=d.n_contigs.iloc[0]==1))
r=pd.DataFrame(rows)
print("genomes:",len(r)); print("with any detected variant:",(r.ndet>0).sum())
seen=r[r.maxreads>1000]
print("genomes w/ dominant variant >1000 reads:",len(seen),"| all variants detected:",(seen.ndet==seen.nvar).sum())
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',45)
print(seen.sort_values("maxreads",ascending=False).head(40).to_string())
pickle.dump((db,r),open('detect.pkl','wb'))
