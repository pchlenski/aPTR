import pickle, numpy as np
db,full,counts=pickle.load(open('state.pkl','rb'))
tot={s:sum(v.values()) for s,v in counts.items()}; T=sum(tot.values())
fs=set(full.inner); ds=set(db.inner)
print("total reads",T)
print("reads exactly matching ANY PATRIC ref 16S V4:", sum(v for s,v in tot.items() if s in fs)/T)
print("reads exactly matching filtered aPTR DB:", sum(v for s,v in tot.items() if s in ds)/T)
top=sorted(tot,key=tot.get,reverse=True)[:100]
print("top-100 ASVs (",sum(tot[s] for s in top)/T,"of reads ): in PATRIC",sum(s in fs for s in top)," in aPTR DB",sum(s in ds for s in top))
# global: among complete PATRIC genomes w/ >=2 copies, fraction w/ >1 distinct V4
c=full[full["genome.contigs"].astype(int)==1] if "genome.contigs" in full else full[full.n_contigs.astype(int)==1]
g=c.groupby("genome").agg(n=("inner","size"),u=("inner","nunique"))
g=g[g.n>=2]; print("complete genomes w/ >=2 16S:",len(g)," with >1 distinct V4:",(g.u>1).mean())
