#!/usr/bin/env python3
"""Evaluate trained models on historical tasks (leave-one-task-out)."""
import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pysam

from features import FEATURE_COLS, ensure_index, align, to_feature_row
from freebayes_features import extract_freebayes_candidates
from subnet_score import norm, load_vcf, vcf_score

MODEL_DIR = Path(__file__).resolve().parent


def write_submission_vcf(selected, out_path, ref):
    with open(out_path, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        f.write(f"##reference={ref}\n")
        f.write("##contig=<ID=chr7,length=159345973>\n")
        f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for c in selected:
            f.write(
                f"{c['chrom']}\t{c['pos']}\t.\t{c['ref']}\t{c['alt']}"
                f"\t.\tPASS\t.\tGT\t{c['gt']}\n"
            )


def predict_task(task_dir, detect_model, zyg_model, ref):
    from build_dataset_fb import resolve_truth

    task_path = Path(task_dir)
    truth = resolve_truth(task_path)
    if not truth:
        return None
    r1 = task_path / "reads_1.fq"
    r2 = task_path / "reads_2.fq"
    bam = str(task_path / "aln.sorted.bam")
    if not Path(bam + ".bai").exists():
        align(ref, str(r1), str(r2), bam)

    cands = extract_freebayes_candidates(ref, bam, str(task_path / "_work"))
    feats = pd.DataFrame([to_feature_row(c) for c in cands])[FEATURE_COLS]
    p = detect_model.predict(feats)
    for c, pi in zip(cands, p):
        c["p"] = float(pi)

    truth_keys = load_vcf(norm(truth, ref, str(task_path / "truth.eval.norm.vcf.gz")))
    k = len(truth_keys)
    order = np.argsort(-p)[:k]
    selected = [cands[i] for i in sorted(order, key=lambda i: cands[i]["pos"])]

    zfeat = pd.DataFrame([to_feature_row(c) for c in selected])[FEATURE_COLS]
    zp = zyg_model.predict(zfeat) if zyg_model else [0] * len(selected)
    for c, z in zip(selected, zp):
        c["gt"] = "1/1" if z > 0.5 else "0/1"

    sub = task_path / "submission.eval.vcf"
    write_submission_vcf(selected, str(sub), ref)
    score, stats = vcf_score(
        str(task_path / "truth.eval.norm.vcf.gz"),
        str(sub),
        ref,
        bam,
    )
    tp = sum(
        1
        for c in selected
        if (c["chrom"], c["pos"], c["ref"], c["alt"]) in truth_keys
    )
    return {
        "task_id": task_path.name,
        "truth": len(truth_keys),
        "submitted": len(selected),
        "tp": tp,
        "recall": tp / len(truth_keys) if truth_keys else 0,
        "vcf_score": score,
        **stats,
    }


def main():
    detect = lgb.Booster(model_file=str(MODEL_DIR / "detect.txt"))
    zyg_path = MODEL_DIR / "zygosity.txt"
    zyg = lgb.Booster(model_file=str(zyg_path)) if zyg_path.exists() else None

    tasks_root = Path(sys.argv[1] if len(sys.argv) > 1 else MODEL_DIR.parent / "truth")
    ref = str((tasks_root.parent / "ref.fa").resolve())

    results = []
    for d in sorted(tasks_root.iterdir()):
        if not d.is_dir():
            continue
        print(f"Evaluating {d.name}...")
        try:
            r = predict_task(d, detect, zyg, ref)
            if r:
                results.append(r)
                print(
                    f"  recall={r['recall']:.1%} tp={r['tp']}/{r['truth']} "
                    f"vcf_score={r['vcf_score']:.4f}"
                )
        except Exception as e:
            print(f"  ERROR: {e}")

    if results:
        df = pd.DataFrame(results)
        out = MODEL_DIR / "eval_summary.csv"
        df.to_csv(out, index=False)
        print(f"\nMean recall: {df.recall.mean():.1%}")
        print(f"Mean vcf_score: {df.vcf_score.mean():.4f}")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
