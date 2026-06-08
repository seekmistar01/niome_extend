#!/usr/bin/env python3
"""
build_dataset.py
----------------
Turn many solved tasks into a labelled training table.

Expected layout -- one folder per task, e.g.:

    tasks/
      <task_id>/
        ref.fa            # UCSC sub-region FASTA used for alignment
        reads_1.fq
        reads_2.fq
        truth.vcf         # ground truth (download from the leaderboard)
        expected_count    # optional: integer, the task's expected_variant_count

Output: dataset.parquet with columns = FEATURE_COLS + [label, zygosity,
task_id, pos, ref, alt, vtype, depth]. `task_id` is the GROUP key for CV so a
region never leaks between train and validation.

Labelling is done AFTER `bcftools norm` (same flags as the validator), so a
candidate counts as positive iff its normalised (chrom,pos,ref,alt) is in the
normalised truth -- exactly the validator's matching rule.
"""
import os
import sys
import glob
import subprocess
import pandas as pd

from features import (ensure_index, align, extract_candidates,
                      to_feature_row, FEATURE_COLS)
from subnet_score import norm, load_vcf


def write_candidate_vcf(cands, path, ref):
    """Write candidates with their index in the ID column so we can recover
    features after normalisation."""
    contig = cands[0]["chrom"] if cands else "chr7"
    with open(path, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        f.write(f"##reference={ref}\n")
        f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for i, c in enumerate(cands):
            f.write(f"{c['chrom']}\t{c['pos']}\tC{i}\t{c['ref']}\t{c['alt']}"
                    f"\t.\tPASS\t.\tGT\t0/1\n")
    subprocess.run(f"bgzip -f {path}", shell=True, check=True)
    subprocess.run(f"tabix -f -p vcf {path}.gz", shell=True, check=True)
    return path + ".gz"


def process_task(task_dir):
    ref = os.path.join(task_dir, "ref.fa")
    r1 = os.path.join(task_dir, "reads_1.fq")
    r2 = os.path.join(task_dir, "reads_2.fq")
    truth = os.path.join(task_dir, "truth.vcf")
    if not all(os.path.exists(p) for p in (ref, r1, r2, truth)):
        print(f"  skip {task_dir} (missing files)"); return []

    ensure_index(ref)
    bam = os.path.join(task_dir, "aln.sorted.bam")
    align(ref, r1, r2, bam)

    cands = extract_candidates(ref, bam)
    if not cands:
        return []

    # normalise truth + candidates on the same reference
    tnorm = norm(truth, ref, os.path.join(task_dir, "truth.norm.vcf.gz"))
    cvcf = write_candidate_vcf(cands, os.path.join(task_dir, "cand.vcf"), ref)
    cnorm = norm(cvcf, ref, os.path.join(task_dir, "cand.norm.vcf.gz"))

    truth_keys = load_vcf(tnorm)                     # key -> GT
    # map normalised candidate key -> original candidate index (via ID)
    import pysam
    vf = pysam.VariantFile(cnorm)
    norm_key_by_id = {}
    for rec in vf.fetch():
        if rec.alts is None:
            continue
        for alt in rec.alts:
            norm_key_by_id[rec.id] = (rec.contig, rec.pos, rec.ref, alt)

    task_id = os.path.basename(task_dir.rstrip("/"))
    rows = []
    for i, c in enumerate(cands):
        nkey = norm_key_by_id.get(f"C{i}")
        label = 0
        zyg = -1
        if nkey is not None and nkey in truth_keys:
            label = 1
            gt = truth_keys[nkey]
            if gt is not None:
                zyg = 1 if (len(set(gt)) == 1 and gt[0] != 0) else 0  # 1=hom,0=het
        row = to_feature_row(c)
        row.update(label=label, zygosity=zyg, task_id=task_id,
                   pos=c["pos"], ref=c["ref"], alt=c["alt"],
                   vtype=c["vtype"], truth_count=len(truth_keys))
        rows.append(row)

    pos = sum(r["label"] for r in rows)
    print(f"  {task_id}: {len(rows)} candidates, {pos} positives "
          f"(truth={len(truth_keys)})")
    if pos < len(truth_keys):
        print(f"    !! caller missed {len(truth_keys)-pos} truth variants "
              f"-- loosen MIN_AF/MIN_ALT_READS in features.py")
    return rows


def main(tasks_root, out="dataset.parquet"):
    all_rows = []
    for d in sorted(glob.glob(os.path.join(tasks_root, "*"))):
        if os.path.isdir(d):
            print(f"[task] {d}")
            all_rows.extend(process_task(d))
    df = pd.DataFrame(all_rows)
    df.to_parquet(out)
    print(f"\nWrote {out}: {len(df)} rows, {df.label.sum()} positives, "
          f"{df.task_id.nunique()} tasks")
    print(f"positive rate = {df.label.mean():.4%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tasks")
