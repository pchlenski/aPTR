import json, gzip, re, sys
sys.path.insert(0,'../../..')
from Bio import SeqIO
from aptr.string_operations import key, rc
L,R="GYCAGCMGCCGCGGTAA","attagawacccbngtagtcc"
pat=re.compile("".join(key[x] for x in L.lower())+"(.*?)"+"".join(key[x] for x in R.lower()))
meta={}
with open('panel.fa','w') as out:
    for s,acc,name in json.load(open('refs.json')):
        recs=list(SeqIO.parse(gzip.open(f'refs/{acc}_genomic.fna.gz','rt'),'fasta'))
        chrom=max(recs,key=len)
        for r in recs: out.write(f">{acc}|{r.id}\n{str(r.seq)}\n")
        dnaa=None; rrna=[]
        for line in gzip.open(f'refs/{acc}_genomic.gff.gz','rt'):
            if line.startswith('#'): continue
            f=line.split('\t')
            if len(f)<9 or f[0]!=chrom.id: continue
            if f[2]=='gene' and ('gene=dnaA;' in f[8] or 'Name=dnaA;' in f[8]) and dnaa is None:
                dnaa=int(f[3]) if f[6]=='+' else int(f[4])
            if f[2]=='rRNA' and '16S' in f[8]: rrna.append((int(f[3]),int(f[4]),f[6]))
        seq=str(chrom.seq).lower(); v4=[]
        for a,b,st in rrna:
            g=seq[a-1:b]; g=g if st=='+' else rc(g)
            m=pat.search(g); v4.append((a,m.group(1).upper() if m else None))
        # origin/terminus from cumulative GC skew (min = ori, max = ter); dnaA is NOT at ori in Bacteroidales
        import numpy as np
        b=np.frombuffer(str(chrom.seq).upper().encode(),dtype='S1')
        sk=np.cumsum((b==b'G').astype(int)-(b==b'C').astype(int))
        meta[acc]=dict(species=s,chrom=f"{acc}|{chrom.id}",length=len(chrom),dnaA=dnaa,v4=v4,
                       ori_skew=int(np.argmin(sk)),ter_skew=int(np.argmax(sk)))
        print(s,len(chrom),"dnaA",dnaa,"skew ori",meta[acc]['ori_skew'],"16S copies",len(rrna),"distinct V4",len({x for _,x in v4 if x}))
json.dump(meta,open('panel_meta.json','w'))
