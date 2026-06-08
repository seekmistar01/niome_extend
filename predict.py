#!/usr/bin/env python3
"""
predict.py
----------
Inference for ONE live task. Produces the submission VCF.

Pipeline:  download reads -> bwa mem -> extract candidates+features ->
detect model P(true) -> SELECT -> zygosity model -> write VCF.

SELECTION (this is where the leaderboard is won):
  * If expected_variant_count > 0 is supplied  -> take the top-K candidates by
    P(true).  This makes count_penalty ~= 1.0.
  * Else                                        -> keep candidates with P >= t
    (t from operating_point.json).

The VCF uses absolute chr7 coordinates, contig "chr7", and a GT column, matching
truth.vcf and the validator's required_fields.
"""
import json
import sys
import urllib.request
import numpy as np
import lightgbm as lgb

from features import (ensure_index, align, extract_candidates,
                      to_feature_row, FEATURE_COLS)
import pandas as pd


def fetch(url, path):
    if url.startswith("http"):
        urllib.request.urlretrieve(url, path)
        return path
    return url  # already a local path


def run(reference, r1_url, r2_url, expected_count=0,
        detect="detect.txt", zyg="zygosity.txt",
        op="operating_point.json", out="submission.vcf",
        contig_len=159345973):
    r1 = fetch(r1_url, "reads_1.fq")
    r2 = fetch(r2_url, "reads_2.fq")
    ensure_index(reference)
    bam = align(reference, r1, r2, "aln.sorted.bam")

    cands = extract_candidates(reference, bam)
    if not cands:
        open(out, "w").write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT"
                             "\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        print("no candidates"); return

    feats = pd.DataFrame([to_feature_row(c) for c in cands])[FEATURE_COLS]
    booster = lgb.Booster(model_file=detect)
    p = booster.predict(feats)
    for c, pi in zip(cands, p):
        c["p"] = float(pi)

    # ---- selection -----------------------------------------------------
    order = np.argsort(-p)
    if expected_count and expected_count > 0:
        keep_idx = set(order[:expected_count].tolist())
    else:
        t = json.load(open(op)).get("threshold", 0.5)
        keep_idx = {i for i in range(len(cands)) if p[i] >= t}
    selected = [cands[i] for i in sorted(keep_idx, key=lambda i: cands[i]["pos"])]

    # ---- zygosity ------------------------------------------------------
    try:
        zb = lgb.Booster(model_file=zyg)
        zfeat = pd.DataFrame([to_feature_row(c) for c in selected])[FEATURE_COLS]
        zp = zb.predict(zfeat)
    except Exception:
        # fallback heuristic: high AF -> homozygous
        zp = [1 if c["af"] >= 0.85 else 0 for c in selected]
    for c, z in zip(selected, zp):
        c["gt"] = "1/1" if (z > 0.5) else "0/1"

    # ---- write VCF -----------------------------------------------------
    with open(out, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        f.write(f"##reference={reference}\n")
        f.write(f"##contig=<ID=chr7,length={contig_len}>\n")
        f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for c in selected:
            f.write(f"{c['chrom']}\t{c['pos']}\t.\t{c['ref']}\t{c['alt']}"
                    f"\t.\tPASS\t.\tGT\t{c['gt']}\n")
    print(f"wrote {out}: {len(selected)} variants "
          f"(from {len(cands)} candidates, expected={expected_count})")


if __name__ == "__main__":
    # usage: predict.py ref.fa <r1_url> <r2_url> <expected_variant_count>
    ref = sys.argv[1]
    r1 = sys.argv[2]
    r2 = sys.argv[3]
    exp = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    run(ref, r1, r2, exp)
