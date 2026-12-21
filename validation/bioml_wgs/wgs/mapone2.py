import mappy, numpy as np, subprocess, time, os, json
BIN=10000
SRA=os.environ.get('SRA_TOOLS_PREFIX','sra')  # conda prefix holding bin/fastq-dump and lib/
meta=json.load(open('panel_meta.json'))
chroms={m['chrom']:acc for acc,m in meta.items()}
def run(run_id, nreads=2_000_000, outdir='counts'):
    out=f"{outdir}/{run_id}.npz"
    if os.path.exists(out): return run_id,'cached'
    tmp=f"sratmp/{run_id}.sra"; os.makedirs(os.path.dirname(tmp),exist_ok=True)
    t=time.time()
    rc=subprocess.call(f"curl -sf --retry 5 -o {tmp} https://sra-pub-run-odp.s3.amazonaws.com/sra/{run_id}/{run_id}",shell=True)
    if rc: raise RuntimeError(f"download failed {rc}")
    td=time.time()-t
    al=mappy.Aligner('panel.mmi',preset='sr')
    cnt={acc:np.zeros(m['length']//BIN+1,dtype=np.int32) for acc,m in meta.items()}
    env=dict(os.environ,LD_LIBRARY_PATH=f"{SRA}/lib")
    p=subprocess.Popen(f"{SRA}/bin/fastq-dump -X {nreads} --split-spot --skip-technical -Z {tmp} 2>/dev/null | awk 'NR%8>=1 && NR%8<=4'",shell=True,stdout=subprocess.PIPE,text=True,env=env)
    n=mapped=0
    while True:
        h=p.stdout.readline()
        if not h: break
        s=p.stdout.readline().strip(); p.stdout.readline(); p.stdout.readline(); n+=1
        for hit in al.map(s):
            if hit.is_primary and hit.mapq>=20 and hit.ctg in chroms and hit.mlen>=0.81*len(s):
                acc=chroms[hit.ctg]; cnt[acc][hit.r_st//BIN]+=1; mapped+=1
            break
    p.wait(); os.remove(tmp)
    if n<min(nreads*0.5,1_000_000): raise RuntimeError(f"short: {n}")
    np.savez_compressed(out,n=n,**cnt)
    return run_id,f"{n} reads, {mapped} mapped, dl {td:.0f}s total {time.time()-t:.0f}s"
