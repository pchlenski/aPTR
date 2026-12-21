import numpy as np, glob, pandas as pd, json, sys
from Bio import SeqIO
from ptr import meta, armdist
BIN=10000; AGG=3   # 30kb bins
_gc={}
def bin_gc(acc):
    if acc in _gc: return _gc[acc]
    m=meta[acc]
    for rec in SeqIO.parse('panel.fa','fasta'):
        if rec.id==m['chrom']:
            s=str(rec.seq).upper(); L=m['length']; nb=(L//BIN)//AGG
            g=np.array([ (s[i*BIN*AGG:(i+1)*BIN*AGG].count('G')+s[i*BIN*AGG:(i+1)*BIN*AGG].count('C'))/(BIN*AGG) for i in range(nb)])
            _gc[acc]=g; return g
def donor_scores(acc, runs, min_reads=20000, min_samples=10):
    m=meta[acc]; L=m['length']; nb=(L//BIN)//AGG
    C={}; 
    for r in runs:
        try: c=np.load(f'counts/{r}.npz')[acc].astype(float)
        except FileNotFoundError: continue
        if c.sum()>=min_reads: C[r]=c[:nb*AGG].reshape(nb,AGG).sum(1)
    if len(C)<min_samples: return None
    X=pd.DataFrame(C)                     # bins x samples
    cpm=X/X.sum()*1e6
    keep=(X>0).all(1) & (cpm.median(1)>cpm.median(1).quantile(.05)) & (cpm.median(1)<cpm.median(1).quantile(.95))
    Y=np.log2(X[keep]); gc=bin_gc(acc)[keep.values]
    # remove per-sample quadratic GC trend and sample mean
    A=np.vstack([np.ones_like(gc),gc,gc**2]).T
    R=Y-A@np.linalg.lstsq(A,Y.values,rcond=None)[0]
    R=R.sub(R.mean(1),axis=0)            # remove bin effect (strain content, mappability)
    U,s,Vt=np.linalg.svd(R.values,full_matrices=False)
    load=pd.Series(U[:,0],index=R.index); score=pd.Series(Vt[0]*s[0],index=R.columns)
    mid=(np.array(R.index)+.5)*BIN*AGG
    d=armdist(mid,m['ori_skew'],m['ter_skew'],L)
    rd=np.corrcoef(load,d)[0,1]
    if rd>0: load,score,rd=-load,-score,-rd  # orient so high score = steeper ori->ter gradient wrt reference
    return dict(score=score,var1=s[0]**2/(s**2).sum(),corr_load_dist=rd,n=len(C),nbins=int(keep.sum()))
if __name__=='__main__':
    S=pd.read_csv('samples.tsv',sep='\t'); runs=list(S[S['Patient ID']==sys.argv[1]].run.dropna())
    for acc in meta:
        o=donor_scores(acc,runs)
        if o: print(f"{meta[acc]['species']:30s} samples={o['n']:3d} bins={o['nbins']:4d} PC1 var={o['var1']:.2f}  corr(loading, dist-from-ori)={o['corr_load_dist']:+.2f}")
