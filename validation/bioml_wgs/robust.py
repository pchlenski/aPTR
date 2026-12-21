import warnings; warnings.filterwarnings('ignore')
import pickle, numpy as np, pandas as pd, sys, os
from scipy import stats
sys.path.insert(0,os.path.abspath('wgs')); os.chdir('wgs')
from wgspc import donor_scores
from ptr import meta
os.chdir('..')
exec(open('compare.py').read().split("os.chdir('wgs')\ndonors")[0].split("os.chdir('..')",1)[1])  # reuse defs
import anndata
o=anndata.read_h5ad('../../data/bioml/adata.h5ad',backed='r').obs; tp=dict(zip(o.BioSample,o['Time point'].astype(int)))
d,gi,acc=sys.argv[1],int(sys.argv[2]),sys.argv[3]; vi=int(sys.argv[4])
os.chdir('wgs'); runs=[r for r in S[S['Patient ID']==d].run if os.path.exists(f'counts/{r}.npz')]
W={a:donor_scores(a,runs) for a in meta}; W={a:v for a,v in W.items() if v}
for a in W: W[a]['score'].index=[run2bs[x] for x in W[a]['score'].index]
pc,X=group_pc(d,gi); x=X[vi]
print("variant ratio vs each species' WGS score:")
for a in W:
    i=x.index.intersection(W[a]['score'].index)
    if len(i)>=8: print(f"   {meta[a]['species']:28s} n={len(i):3d} rho={stats.spearmanr(x[i],W[a]['score'][i])[0]:+.2f}")
sc=W[acc]['score']; i=sorted(x.index.intersection(sc.index),key=lambda s:tp[s])
xv=x[i].values; yv=sc[i].values; obs=stats.spearmanr(xv,yv)[0]
null=[stats.spearmanr(xv,np.roll(yv,k))[0] for k in range(3,len(i)-2)]
print(f"observed rho={obs:+.3f}; circular-shift null (n={len(null)}): frac |null|>=|obs| = {np.mean(np.abs(null)>=abs(obs)):.3f}")
rng=np.random.default_rng(0); perm=[stats.spearmanr(xv,rng.permutation(yv))[0] for _ in range(5000)]
print(f"plain permutation p = {np.mean(np.abs(perm)>=abs(obs)):.4f}")
# first-differences (removes slow trends)
dx=np.diff(xv); dy=np.diff(yv); print(f"first-difference rho = {stats.spearmanr(dx,dy)[0]:+.2f} (p={stats.spearmanr(dx,dy)[1]:.3g})")
from ptr import ptr_from_counts
fr=pd.Series({run2bs[r]:ptr_from_counts(np.load(f'counts/{r}.npz')[acc],acc,min_reads=10000)[0] for r in runs}).dropna()
j=x.index.intersection(fr.index)
res=stats.theilslopes(x[j],fr[j]*np.log(2))  # x = ln(ratio), predictor = ln PTR
print(f"ln(variant/dominant) vs ln PTR (ref-based, n={len(j)}): Theil-Sen slope={res[0]:+.2f} [{res[2]:+.2f},{res[3]:+.2f}] => implied distance gap d_dom - d_var (model: slope = d_dom - d_var)")
print(f"ref-based ln PTR within donor: mean {fr[j].mean()*np.log(2):.2f}, sd {fr[j].std()*np.log(2):.2f}; ln ratio sd {x[j].std():.3f}")
