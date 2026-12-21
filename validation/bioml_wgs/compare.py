import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, sys
from scipy import stats
import os; sys.path.insert(0,os.path.abspath('wgs')); os.chdir('wgs')
from wgspc import donor_scores
from ptr import ptr_from_counts, meta
os.chdir('..')
M,dn,asv,r,intra,G=pickle.load(open('groups.pkl','rb'))
S=pd.read_csv('wgs/samples.tsv',sep='\t').dropna(subset=['run'])
run2bs=dict(zip(S.run,S.BioSample))
GMAP={('ao',1):'GCF_000146185.1',('an',1):'GCF_016724805.1',('ae',2):'GCF_013009555.1',('am',1):'GCF_001314995.1',('am',4):'GCF_045061065.1',('am',5):'GCF_044361425.1'}
def group_pc(d,gi):
    cols=[asv[k] for k in G[d][gi]]
    sub=M.loc[dn==d,cols]; dom=sub.sum().idxmax(); sub=sub[sub[dom]>=300]
    order=sub.sum().sort_values(ascending=False).index; sub=sub[order]
    sub=sub.loc[:,(sub.mean()>=30)|(sub.columns==order[0])]
    X=np.log((sub.iloc[:,1:].values+0.5)/(sub.iloc[:,[0]].values+0.5)); X=X-X.mean(0)
    w,v=np.linalg.eigh(np.cov(X.T)); return pd.Series(X@v[:,-1],index=sub.index), pd.DataFrame(X,index=sub.index)
os.chdir('wgs')
donors=sys.argv[1:] or ['ao','an','ae','am']
for d in donors:
    runs=list(S[S['Patient ID']==d].run); have=[r for r in runs if os.path.exists(f'counts/{r}.npz')]
    print(f"\n######## donor {d}: {len(have)}/{len(runs)} WGS samples processed")
    # WGS self-supervised scores for all species
    W={}
    for acc in meta:
        o=donor_scores(acc,have)
        if o is None: continue
        sc=o['score']; sc.index=[run2bs[x] for x in sc.index]; W[acc]=(sc,o)
        # positive control: agreement with fixed-reference PTR
        fr=pd.Series({run2bs[r]:ptr_from_counts(np.load(f'counts/{r}.npz')[acc],acc)[0] for r in have}).dropna()
        i=sc.index.intersection(fr.index)
        print(f"  WGS {meta[acc]['species']:28s} n={o['n']:3d} PC1var={o['var1']:.2f} corr(loading,ori-dist)={o['corr_load_dist']:+.2f} | score vs ref-PTR spearman={stats.spearmanr(sc[i],fr[i])[0]:+.2f}")
    for (dd,gi),acc in GMAP.items():
        if dd!=d: continue
        pc,X=group_pc(d,gi)
        print(f"  -- 16S group {d}{gi} -> {meta[acc]['species']}: {len(pc)} 16S samples")
        if acc not in W: print("     no WGS score (too few reads)"); continue
        sc,o=W[acc]; i=pc.index.intersection(sc.index)
        if len(i)<8: print("     overlap",len(i)); continue
        rho,p=stats.spearmanr(pc[i],sc[i])
        print(f"     16S PC1 vs WGS growth score: n={len(i)} spearman={rho:+.2f} p={p:.3g}")
        for c in X.columns:
            rr,pp=stats.spearmanr(X.loc[i,c],sc[i]); print(f"       variant{c+1}/dominant vs WGS score: {rr:+.2f} (p={pp:.3g})")
        rel={run2bs[r]:np.load(f'counts/{r}.npz')[acc].sum()/float(np.load(f'counts/{r}.npz')['n']) for r in have}
        rel=pd.Series(rel); j=pc.index.intersection(rel.index)
        print(f"     control 16S PC1 vs log rel.abundance (WGS): {stats.spearmanr(pc[j],np.log(rel[j]+1e-9))[0]:+.2f}")
        oth=[(meta[a]['species'].split()[1],round(stats.spearmanr(pc[pc.index.intersection(W[a][0].index)],W[a][0][pc.index.intersection(W[a][0].index)])[0],2)) for a in W if a!=acc and len(pc.index.intersection(W[a][0].index))>=8]
        print("     control 16S PC1 vs OTHER species' WGS scores:",oth)
