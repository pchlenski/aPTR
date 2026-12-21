import gzip, xml.etree.ElementTree as ET, pandas as pd, anndata, urllib.request, concurrent.futures as cf
o=anndata.read_h5ad('../../data/bioml/adata.h5ad',backed='r').obs
print(o['Sample name'].head(3).tolist())
root=ET.parse(gzip.open('../../data/bioml/sra_metadata.xml.gz')).getroot()
mg={}
for b in root.findall('.//BioSample'):
    ids={(i.get('db') or i.get('db_label')):i.text for i in b.findall('.//Id')}
    n=str(ids.get('Sample name',''))
    if n.endswith('_MG'): mg[n[:-3]]=b.get('accession')
o=o[o['Patient ID'].isin(['ae','am','an','ao'])].copy()
o['name']=o['Sample name'].str.replace('_16S','')
o['mg_biosample']=o['name'].map(mg)
url="https://www.ebi.ac.uk/ena/portal/api/filereport?accession=%s&result=read_run&fields=run_accession,read_count,fastq_ftp"
def q(a):
    try: return a,urllib.request.urlopen(url%a,timeout=60).read().decode().splitlines()[1].split('\t')
    except Exception as e: return a,None
with cf.ThreadPoolExecutor(8) as ex: res=dict(ex.map(q,o.mg_biosample.dropna()))
o['run']=o.mg_biosample.map(lambda a: res.get(a,[None]*3)[0] if res.get(a) else None)
o['r1']=o.mg_biosample.map(lambda a: res[a][2].split(';')[0] if res.get(a) else None)
o[['BioSample','Patient ID','Time point','name','mg_biosample','run','r1']].to_csv('wgs/samples.tsv',sep='\t',index=False)
print(o.groupby('Patient ID').run.count())
