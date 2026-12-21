import numpy as np, json
BIN=10000
meta=json.load(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'panel_meta.json')))
def armdist(pos,ori,ter,L):
    # fraction of the way from ori to ter along whichever arm pos lies on
    a=(pos-ori)%L; t=(ter-ori)%L
    return np.where(a<=t, a/t, (L-a)/(L-t))
def ptr_from_counts(c, acc, min_reads=5000, nboot=0, rng=np.random.default_rng(0), use_skew=True):
    m=meta[acc]; L=m['length']; ori=m['ori_skew' if use_skew else 'dnaA']; ter=m['ter_skew']
    c=np.asarray(c,float)[:L//BIN]  # drop partial last bin
    if c.sum()<min_reads: return np.nan,np.nan,int(c.sum())
    mid=np.arange(len(c))*BIN+BIN/2
    d=armdist(mid,ori,ter,L) if use_skew else 2*np.minimum(abs(mid-ori),L-abs(mid-ori))/L
    keep=c>0
    # drop bins far below/above typical (accessory, rRNA, phage): keep 5-95% after zeros removed
    lo,hi=np.quantile(c[keep],[.05,.95]); keep&=(c>=lo)&(c<=hi)
    x,y=d[keep],np.log2(c[keep])
    for _ in range(5):  # iterative outlier trimming
        A=np.vstack([np.ones_like(x),x]).T; b=np.linalg.lstsq(A,y,rcond=None)[0]
        res=y-A@b; mad=np.median(abs(res-np.median(res)))*1.4826
        ok=abs(res)<3*mad
        if ok.all(): break
        x,y=x[ok],y[ok]
    se=np.nan
    if nboot:
        bs=[]
        for _ in range(nboot):
            i=rng.integers(0,len(x),len(x)); A=np.vstack([np.ones(len(i)),x[i]]).T
            bs.append(-np.linalg.lstsq(A,y[i],rcond=None)[0][1])
        se=np.std(bs)
    return -b[1], se, int(c.sum())   # log2 PTR
if __name__=='__main__':
    import sys
    z=np.load(sys.argv[1])
    for acc in meta: 
        lp,se,n=ptr_from_counts(z[acc],acc,nboot=100)
        print(f"{meta[acc]['species']:30s} reads={n:7d} log2PTR={lp:.3f} ± {se:.3f}")
