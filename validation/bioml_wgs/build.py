import sys, gzip, re, collections, pickle
sys.path.insert(0,'../..')
import pandas as pd, numpy as np
from aptr.new_filter import filter_db
from aptr.string_operations import key, rc

L,R="GYCAGCMGCCGCGGTAA","attagawacccbngtagtcc"
db=filter_db(left_primer=L,right_primer=R,silent=False)
fwd="".join(key[x] for x in L.lower()); rev="".join(key[x] for x in R.lower())
pat=re.compile(f"^{fwd}(.*){rev}$")
db["inner"]=[pat.match(s).group(1).upper() for s in db["16s_sequence"]]
print("genomes",db.genome.nunique(),"rows",len(db),"md5",db.md5.nunique(),"inner uniq",db.inner.nunique())
# unfiltered table too (all genomes) for later
full=filter_db(left_primer=L,right_primer=R,silent=True,bypass_filter=True)
full["inner"]=[pat.match(s).group(1).upper() for s in full["16s_sequence"]]
# exact seq counts per sample
counts=collections.defaultdict(lambda: collections.Counter())
with gzip.open('../../data/bioml/all.fasta.gz','rt') as f:
    for h in f:
        s=next(f).strip()
        samp,rest=h[1:].strip().split('.',1); n=int(rest.split('size=')[1])
        counts[s][samp]+=n
print("unique seqs",len(counts))
pickle.dump((db,full,dict((k,dict(v)) for k,v in counts.items())),open('state.pkl','wb'))
