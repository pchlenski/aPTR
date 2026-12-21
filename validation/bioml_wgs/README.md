# Bio-ML: diagnosing aPTR on real data, and a database-free shotgun test

Exploratory analysis of the Bio-ML cohort (Poyet et al. 2019): 540 V4 16S samples, 4 densely
sampled donors (`ae`, `am`, `an`, `ao`) with shotgun metagenomes from the same samples. Scripts
are research code, not part of the `aptr` package. Run them from this directory.

## Findings

1. **The PATRIC-based database doesn't fit the strains actually present.** Only 39 of the 419
   filtered genomes have any V4 variant seen in Bio-ML. Reads matching the database are 1.8% of
   the total. In matched taxa, the reference strain's minor copies appear at 0.1–1% of the
   dominant copy, the same level as sequencing-error neighbours, not the 20–50% copy number
   predicts. Only 13% of complete genomes have more than one distinct V4 sequence.
   (`build.py`, `detect.py`, `ratios.py`, `cov.py`, `err.py`)
2. **The signal is small.** Moving PTR from 1.2 to 1.6 shifts a variant's share by ~5% for the
   median genome. (`sigsize.py`)
3. **dnaA is not at the origin in Bacteroidales.** In all 7 Bacteroides, Phocaeicola and
   Parabacteroides references, dnaA sits 18–30% of the genome away from the GC-skew origin. aPTR
   uses the dnaA start as the origin, so copy distances are wrong for these taxa. (`wgs/prep.py`)
4. **Copy groups can be found without a database.** Within a donor, sequences that always
   co-occur and keep a near-constant ratio (variance ~1.75× Poisson) behave like copies in one
   genome. (`denovo.py`, `groups.py`, `factor.py`). Caveat: `groups.py` links sequences up to 10 nt
   apart, which is too loose; one group (`am1`) mixes *B. ovatus* and *B. fragilis*. Use ≤2–3 nt.
5. **Shotgun test.** WGS growth was scored without assuming a reference layout (the main shared
   axis of per-bin log coverage across a donor's samples, after removing GC bias; `wgs/wgspc.py`),
   because fixed-reference PTR fails for most donor strains (`wgs/pooled.py`).
   - *E. eligens* (`ao`): one variant/dominant ratio tracks WGS growth, Spearman 0.46, n = 45,
     permutation p = 0.0008, circular-shift null 0/40, first differences 0.33, partial correlation
     given abundance 0.48, not correlated with other species' growth. (`compare.py`, `robust.py`,
     `partial.py`)
   - *Sutterella* (`an`): weak hint, rho 0.32, p ≈ 0.05–0.09.
   - *B. ovatus* (`am`): artifact of the cross-species pair above; its true within-genome variant
     shows nothing.
   - *P. dorei*, *B. uniformis*, *Roseburia*: no valid WGS score or too few overlapping samples.

## Run order

```
python build.py        # needs data/bioml/all.fasta.gz; writes state.pkl (~470 MB)
python detect.py; python ratios.py; python cov.py; python sigsize.py; python err.py
python denovo.py; python groups.py; python factor.py      # groups.pkl is committed
python runs.py         # sample -> SRA run table; wgs/samples.tsv is committed
cd wgs
python refs.py         # chooses and downloads 15 closed RefSeq genomes
python prep.py         # panel.fa, dnaA and GC-skew ori/ter, 16S copy positions -> panel_meta.json
python -c "import mappy; mappy.Aligner('panel.fa',preset='sr',fn_idx_out='panel.mmi')"
SRA_TOOLS_PREFIX=/path/to/sra-tools python runall2.py     # counts/*.npz are committed (2M R1 reads/sample)
cd ..
python compare.py ao an ae am
python robust.py ao 1 GCF_000146185.1 0
python partial.py ao 1 GCF_000146185.1
```

Requires `numpy pandas scipy anndata networkx biopython mappy`, plus sra-tools 3.x
(`fastq-dump`) for downloads. `runall2.py` fetches `.sra` files from the NCBI AWS mirror, which is
much faster than ENA.
