# NiOME CFTR variant-calling miner — learned candidate filter

A two-stage pipeline that turns your high-recall candidate caller into a
high-**precision** submission, which is what the NiOME validator actually
rewards.

## Why your current approach ranks 25-30 (read this first)

The validator score (`niome_subnet/genomics/scoring.py`) is:

```
vcf_score = (0.4*F1 + 0.3*precision + 0.3*recall) * count_penalty
count_penalty = min(miner_count, truth_count) / max(miner_count, truth_count)
final = 0.7*vcf_score + 0.3*annotation_score
```

- **`count_penalty` is why dumping 5000 candidates fails.** truth≈30, you submit
  5000 → `count_penalty ≈ 0.006` → score ≈ 0, even though every truth variant is
  in your file. You don't have a recall problem; you have a **cardinality**
  problem. The job is "output a set the size of the truth set."
- **`expected_variant_count` is in the Task object** (`model.py`). CONFIRM whether
  live tasks populate it. If they do, take the top-K candidates and you win
  `count_penalty ≈ 1.0` for free. If they don't, calibrate K with `train.py`.
- **Genotype is worth 2×**: correct REF+ALT+GT = 1.0, wrong zygosity = 0.5. The
  zygosity model recovers that half-point.
- **Depth-weighted** (`<8x→0.3, <14x→0.6, ≥14x→1.0`) from the validator's own
  `bwa mem` BAM — so prioritise high-depth calls; a false positive there costs
  the most.
- **`bcftools norm -c x`** drops variants whose REF doesn't match the reference
  → counted as FP. Always build REF/ALT from the reference (the code does).
- **Annotation = 30% of final score.** Pure CFTR2 DB lookup. Don't skip it.

## The model

`features.py` does ONE pysam pileup pass and, per candidate allele, computes the
features that separate true variants from artifacts:

| group | features |
|-------|----------|
| evidence | depth, alt_reads, af |
| strand bias | alt_fwd/rev, ref_fwd/rev, strand_odds, alt_strand_frac |
| quality | bq_mean, bq_min, alt_mq_mean, site_mq_mean, low_mq_frac, ref_bq_mean |
| read-position | readpos_mean, readpos_min (artifacts cluster at read ends) |
| context | homopolymer run, gc, ilen (indel length), n_nearby (clustering) |
| type | is_snp / is_ins / is_del |

**Detection model** = LightGBM binary classifier → `P(true)`.
**Zygosity model** = LightGBM on positives → hom (1/1) vs het (0/1).
Gradient-boosted trees beat a neural net here: ~24 tabular features, few hundred
positives per task, strong class imbalance.

## Setup

```bash
conda create -n niome python=3.10 -y && conda activate niome
conda install -c bioconda bwa samtools bcftools htslib -y
pip install -r requirements.txt
```

## Step 1 — collect solved tasks (the real work)

One task ≈ ~30 positives. You need **many** tasks (aim for 50-200+) or the model
overfits one region's quirks. The subnet owner publishes ground truth on the
leaderboard — download it for past tasks. Lay them out as:

```
tasks/<task_id>/{ref.fa, reads_1.fq, reads_2.fq, truth.vcf}
```

`ref.fa` is the UCSC sub-region FASTA you already use (header like
`chr7:117480000-117670000`). `truth.vcf` is the published ground truth.

## Step 2 — build the labelled dataset

```bash
python build_dataset.py tasks
```

Produces `dataset.parquet`. **Watch the log**: if it reports
`caller missed N truth variants`, your candidate stage is dropping true
positives — loosen `MIN_AF` / `MIN_ALT_READS` in `features.py` until missed≈0.
The model can only filter candidates; it can never recover a variant the caller
never emitted. **Recall at the candidate stage is the ceiling on everything.**

## Step 3 — train + pick the operating point

```bash
python train.py dataset.parquet
```

This does GroupKFold by task (no region leakage), prints feature importance, and
crucially compares selection strategies against an **offline port of the real
vcf_score** (depth weights + count_penalty included):

- `top-K (K = true count)` — the ceiling if `expected_variant_count` is reliable.
- `best global threshold t` — the fallback if it isn't.

Saves `detect.txt`, `zygosity.txt`, `operating_point.json`.

## Trained model (ready to use)

Trained on **20 tasks** in `truth/truth/` (102k FreeBayes ultra candidates, 509 positives).

| Artifact | Purpose |
|----------|---------|
| `detect.txt` | LightGBM detection model (P(true variant)) |
| `zygosity.txt` | LightGBM zygosity model (hom vs het) |
| `operating_point.json` | `default_k=26`, threshold `0.55` |
| `dataset.parquet` | Training data (reproducible) |
| `eval_summary.csv` | Per-task offline scores |

**Offline training metrics:** mean validator `vcf_score` ≈ **0.87** (top-K = truth count, `count_penalty=1.0`).

**Test sample** (`test/reads_*.fq`, K=25): **22/25** variants match `truth.vcf` after `bcftools norm` (2 missed have zero alt read support in simulation).

## Step 4 — inference on a live task

```powershell
cd truth\niome_model
..\..\venv\Scripts\python.exe predict_fb.py ..\ref.fa reads_1.fq reads_2.fq 26 submission.vcf
```

Pass `expected_variant_count` from the Task JSON (median ≈ 26). If `0`/absent, uses `default_k` from `operating_point.json`.

Requires **WSL Ubuntu** for `bwa`, `samtools`, `freebayes` (Windows MSYS2 BWA is broken on this machine).

## Step 5 — verify against the real scorer before trusting it

For any held-out task with known truth:

```python
from subnet_score import vcf_score, norm
norm("tasks/HELD/truth.vcf", "tasks/HELD/ref.fa", "/tmp/t.norm.vcf.gz")
print(vcf_score("/tmp/t.norm.vcf.gz", "submission.vcf",
                "tasks/HELD/ref.fa", "tasks/HELD/aln.sorted.bam"))
```

This is the validator's own math — if this number is high on held-out tasks,
the leaderboard will agree.

## Highest-leverage next moves (in order)

1. **Confirm `expected_variant_count`.** If real → top-K → instant
   `count_penalty≈1`. Biggest single win.
2. **Maximise candidate-stage recall** (Step 2 log). Ceiling on the model.
3. **Don't skip annotation** — it's 30% of the final score and is a deterministic
   CFTR2 DB lookup once you have the called variants.
4. **Zygosity** — the cheap ½-point-per-variant multiplier.
5. Improve alignment sensitivity (the owner explicitly hints: tune MAPQ, use a
   more sensitive aligner / local realignment) so hard variants survive into the
   BAM at all.
