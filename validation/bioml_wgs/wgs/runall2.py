import pandas as pd, concurrent.futures as cf, time, pickle, sys
sys.path.insert(0,'.')
from mapone2 import run
def job(r):
    last=None
    for k in range(3):
        try: return run(r)
        except Exception as e: last=e; time.sleep(15*(k+1))
    raise last
if __name__=='__main__':
    s=pd.read_csv('samples.tsv',sep='\t').dropna(subset=['run'])
    M,dn,asv,r,intra,G=pickle.load(open('../groups.pkl','rb'))
    am_need=set()
    for gi in (1,4,5):
        cols=[asv[k] for k in G['am'][gi]]; sub=M.loc[dn=='am',cols]; dom=sub.sum().idxmax()
        am_need|=set(sub.index[sub[dom]>=300])
    s=s[(s['Patient ID']!='am')|s.BioSample.isin(am_need)]
    order={'ao':0,'ae':1,'an':2,'am':3}; s=s.sort_values(by='Patient ID',key=lambda c:c.map(order))
    print(len(s),"samples queued",s['Patient ID'].value_counts().to_dict(),flush=True)
    with cf.ProcessPoolExecutor(4) as ex:
        futs=[ex.submit(job,r) for r in s.run]
        for i,f in enumerate(cf.as_completed(futs)):
            try: print(i,*f.result(),flush=True)
            except Exception as e: print(i,"ERR",e,flush=True)
