#!/usr/bin/env python3
"""
Inference: FASTQs + ref.fa -> submission.vcf similar to truth.vcf.

Usage:
  python predict_fb.py ref.fa reads_1.fq reads_2.fq [expected_count] [out.vcf]
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ensure_index, align, to_feature_row, FEATURE_COLS
from freebayes_features import extract_freebayes_candidates

MODEL_DIR = Path(__file__).resolve().parent


def run(reference, r1, r2, expected_count=0, out="submission.vcf", work_dir="."):
    work = Path(work_dir)
    ensure_index(reference)
    bam = str(work / "aln.sorted.bam")
    align(reference, r1, r2, bam)

    cands = extract_freebayes_candidates(reference, bam, str(work / "_work"))
    if not cands:
        Path(out).write_text(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n"
        )
        return

    detect = lgb.Booster(model_file=str(MODEL_DIR / "detect.txt"))
    feats = pd.DataFrame([to_feature_row(c) for c in cands])[FEATURE_COLS]
    p = detect.predict(feats)

    op_path = MODEL_DIR / "operating_point.json"
    if expected_count and expected_count > 0:
        k = expected_count
    elif op_path.exists():
        k = int(json.load(open(op_path)).get("default_k", 28))
    else:
        k = 28

    order = np.argsort(-p)[:k]
    selected = [cands[i] for i in sorted(order, key=lambda i: cands[i]["pos"])]

    zyg_path = MODEL_DIR / "zygosity.txt"
    if zyg_path.exists():
        zb = lgb.Booster(model_file=str(zyg_path))
        zfeat = pd.DataFrame([to_feature_row(c) for c in selected])[FEATURE_COLS]
        zp = zb.predict(zfeat)
    else:
        zp = [1 if c["af"] >= 0.85 else 0 for c in selected]

    with open(out, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        f.write(f"##reference={reference}\n")
        f.write("##contig=<ID=chr7,length=159345973>\n")
        f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for c, z in zip(selected, zp):
            gt = "1/1" if z > 0.5 else "0/1"
            f.write(
                f"{c['chrom']}\t{c['pos']}\t.\t{c['ref']}\t{c['alt']}"
                f"\t.\tPASS\t.\tGT\t{gt}\n"
            )
    print(f"wrote {out}: {len(selected)} variants from {len(cands)} candidates")


if __name__ == "__main__":
    ref = sys.argv[1]
    r1 = sys.argv[2]
    r2 = sys.argv[3]
    exp = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    out = sys.argv[5] if len(sys.argv) > 5 else "submission.vcf"
    run(ref, r1, r2, exp, out)
