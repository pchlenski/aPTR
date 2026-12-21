import json, urllib.request, urllib.parse
sp=["Bacteroides ovatus","Bacteroides xylanisolvens","Bacteroides fragilis","Bacteroides thetaiotaomicron","Bacteroides uniformis",
    "Phocaeicola vulgatus","Phocaeicola dorei","Lachnospira eligens","Roseburia faecis","Roseburia intestinalis",
    "Sutterella wadsworthensis","Faecalibacterium prausnitzii","Bacteroides caccae","Parabacteroides distasonis","Bacteroides stercoris"]
out=[]
for s in sp:
    u=("https://api.ncbi.nlm.nih.gov/datasets/v2/genome/taxon/%s/dataset_report?filters.assembly_level=complete_genome&filters.assembly_source=refseq&page_size=50"
       %urllib.parse.quote(s))
    try: d=json.load(urllib.request.urlopen(u,timeout=60))
    except Exception as e: print(s,"ERR",e); continue
    reps=d.get('reports',[])
    reps=[r for r in reps if r.get('organism',{}).get('organism_name','').startswith(s)]
    if not reps: print(s,"no complete RefSeq"); continue
    reps.sort(key=lambda r:(r['assembly_info'].get('refseq_category')!='reference genome', -r.get('assembly_stats',{}).get('contig_n50',0)<-1e9, r['assembly_stats'].get('number_of_contigs',99)))
    r=reps[0]; print(s,len(reps),r['accession'],r['organism']['organism_name'],r['assembly_stats'].get('number_of_contigs'),r['assembly_info'].get('refseq_category'))
    out.append((s,r['accession'],r['assembly_info']['assembly_name']))
json.dump(out,open('refs.json','w'))

# download genome FASTA + GFF for each chosen assembly
import os
os.makedirs('refs',exist_ok=True)
for s,acc,name in out:
    p=acc[4:13]; n=name.replace(' ','_')
    base=f"https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/{p[0:3]}/{p[3:6]}/{p[6:9]}/{acc}_{n}/{acc}_{n}"
    for ext in ["_genomic.fna.gz","_genomic.gff.gz"]:
        f=f"refs/{acc}{ext}"
        if not os.path.exists(f): urllib.request.urlretrieve(base+ext,f)
