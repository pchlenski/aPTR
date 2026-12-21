import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, sys, os
from scipy import stats
exec(open('compare.py').read().split("os.chdir('wgs')\ndonors")[0])
os.chdir('wgs')
d,gi,acc=sys.argv[1],int(sys.argv[2]),sys.argv[3]
runs=[r for r in S[S['Patient ID']==d].run if os.path.exists(f'counts/{r}.npz')]
def sc(a):
    o=donor_scores(a,runs); s=o['score']; s.index=[run2bs[x] for x in s.index]; return s
pc,X=group_pc(d,gi)
own=sc(acc)
rel=pd.Series({run2bs[r]:np.log(np.load(f'counts/{r}.npz')[acc].sum()/float(np.load(f'counts/{r}.npz')['n'])) for r in runs})
covs={'own_relab':rel}
for extra in sys.argv[4:]: covs[meta[extra]['species']]=sc(extra)
df=pd.DataFrame({'x16':X[0],'own':own,**covs}).dropna().rank()
def partial(df,a,b,cs):
    Z=np.column_stack([np.ones(len(df))]+[df[c] for c in cs])
    ra=df[a]-Z@np.linalg.lstsq(Z,df[a],rcond=None)[0]; rb=df[b]-Z@np.linalg.lstsq(Z,df[b],rcond=None)[0]
    return stats.pearsonr(ra,rb)
print("n=",len(df))
print("raw:", [round(v,3) for v in stats.pearsonr(df.x16,df.own)])
print("partial | own rel.abundance:", [round(v,4) for v in partial(df,'x16','own',['own_relab'])])
print("partial | all covariates", list(covs), [round(v,4) for v in partial(df,'x16','own',list(covs))])
print("corr own WGS score vs own rel.abundance:", round(stats.spearmanr(df.own,df.own_relab)[0],2))
