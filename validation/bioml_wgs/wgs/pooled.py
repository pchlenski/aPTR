import numpy as np, glob, pandas as pd, json, sys
from ptr import meta, armdist
S=pd.read_csv('samples.tsv',sep='\t'); runs=set(S[S['Patient ID']==sys.argv[1]].run)
fs=[f for f in glob.glob('counts/*.npz') if f.split('/')[-1][:-4] in runs]
print(len(fs),"samples")
BIN=10000; AGG=5  # 50kb
for acc,m in meta.items():
    c=sum(np.load(f)[acc].astype(float) for f in fs)[:m['length']//BIN]
    if c.sum()<50000: continue
    nb=len(c)//AGG; c=c[:nb*AGG].reshape(nb,AGG).sum(1); L=m['length']; mid=(np.arange(nb)+.5)*BIN*AGG
    keep=c>0; lo,hi=np.quantile(c[keep],[.05,.95]); keep&=(c>=lo)&(c<=hi); y=np.log2(c)
    def fit(o,t):
        d=armdist(mid,o,t,L)[keep]; A=np.vstack([np.ones_like(d),d]).T
        b,res,_,_=np.linalg.lstsq(A,y[keep],rcond=None); r=y[keep]-A@b
        return -b[1], 1-r.var()/y[keep].var()
    sk=fit(m['ori_skew'],m['ter_skew'])
    best=max(((fit(o,t),o,t) for o in mid[::2] for t in mid[::2] if 0.3*L<(t-o)%L<0.7*L),key=lambda x:x[0][1])
    off=lambda a,b: min(abs(a-b),L-abs(a-b))/L
    print(f"{m['species']:30s} reads={int(c.sum()):8d} skew-fit log2PTR={sk[0]:+.2f} R2={sk[1]:.2f} | best-fit log2PTR={best[0][0]:+.2f} R2={best[0][1]:.2f} ori off={off(best[1],m['ori_skew']):.2f} ter off={off(best[2],m['ter_skew']):.2f}")
