import pickle, pandas as pd, numpy as np
db,full,counts=pickle.load(open('state.pkl','rb'))
db,r=pickle.load(open('detect.pkl','rb'))
def ham(a,b):
    if len(a)!=len(b): return f"len{len(a)}/{len(b)}"
    return sum(x!=y for x,y in zip(a,b))
for gid in r[r.maxreads>1000].sort_values("maxreads",ascending=False).genome:
    d=db[db.genome==gid]
    grp=d.groupby("inner").agg(copies=("md5","size"),dist=("oor_distance",lambda x: np.round(list(x),2).tolist()),reads=("reads","first"),nsamp=("nsamp","first")).sort_values("reads",ascending=False)
    dom=grp.index[0]
    print(f"\n== {gid} {d.genome_name.iloc[0]}  contigs={d.n_contigs.iloc[0]}")
    for s,row in grp.iterrows():
        exp=row.copies/grp.copies.iloc[0]; obs=row.reads/grp.reads.iloc[0]
        print(f"  copies={row.copies} dist={row.dist} reads={row.reads} nsamp={row.nsamp} obs/dom={obs:.4f} expected~{exp:.3f} ham_to_dom={ham(s,dom)}")
    # per-sample ratio for top-2 variants where both well covered
    if len(grp)>1:
        a=counts.get(grp.index[0],{}); b=counts.get(grp.index[1],{})
        ss=[k for k in a if a[k]>=200]
        if ss:
            rr=np.array([b.get(k,0)/a[k] for k in ss])
            print(f"  per-sample var2/dom over {len(ss)} samples(dom>=200): median={np.median(rr):.4f} q10={np.quantile(rr,.1):.4f} q90={np.quantile(rr,.9):.4f} frac_zero={np.mean(rr==0):.2f}")
