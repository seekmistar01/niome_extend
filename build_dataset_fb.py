#!/usr/bin/env python3
"""
Build training dataset from truth/truth historical tasks.

Pipeline per task:
  align FASTQs -> ultra FreeBayes -> merge pileup features -> label vs truth.vcf
"""
import glob
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pysam

from features import ensure_index, align, to_feature_row, FEATURE_COLS
from freebayes_features import extract_freebayes_candidates
from subnet_score import norm, load_vcf

MODEL_DIR = Path(__file__).resolve().parent


def resolve_ref(task_dir: Path, tasks_root: Path) -> str:
    for candidate in (
        task_dir / "ref.fa",
        tasks_root.parent / "ref.fa",
        tasks_root / "ref.fa",
    ):
        if candidate.exists():
            return str(candidate.resolve())
    raise FileNotFoundError(f"No ref.fa for {task_dir}")


def resolve_truth(task_dir: Path) -> str | None:
    for name in ("truth.vcf", "truth .vcf"):
        p = task_dir / name
        if p.exists():
            return str(p)
    return None


def _bcftools():
    if sys.platform == "win32":
        shim = MODEL_DIR.parents[1] / "venv" / "Scripts" / "bcftools.cmd"
        if shim.exists():
            return str(shim)
    return "bcftools"


def write_candidate_vcf(cands, path, ref):
    with open(path, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        f.write(f"##reference={ref}\n")
        f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for i, c in enumerate(cands):
            f.write(
                f"{c['chrom']}\t{c['pos']}\tC{i}\t{c['ref']}\t{c['alt']}"
                f"\t.\tPASS\t.\tGT\t0/1\n"
            )
    gz = path + ".gz"
    bcft = _bcftools()
    subprocess.run([bcft, "view", "-Oz", "-o", gz, path], check=True)
    subprocess.run([bcft, "index", "-f", gz], check=True)
    return gz


def process_task(task_dir: str, tasks_root: Path):
    task_path = Path(task_dir)
    r1 = task_path / "reads_1.fq"
    r2 = task_path / "reads_2.fq"
    truth = resolve_truth(task_path)
    if not r1.exists() or not truth:
        print(f"  skip {task_path.name} (missing reads or truth.vcf)")
        return []

    ref = resolve_ref(task_path, tasks_root)
    ensure_index(ref)
    bam = str(task_path / "aln.sorted.bam")
    if not Path(bam + ".bai").exists():
        align(ref, str(r1), str(r2), bam)

    cands = extract_freebayes_candidates(ref, bam, str(task_path / "_work"))
    if not cands:
        return []

    tnorm = norm(truth, ref, str(task_path / "truth.norm.vcf.gz"))
    cvcf = write_candidate_vcf(cands, str(task_path / "cand.fb.vcf"), ref)
    cnorm = norm(cvcf, ref, str(task_path / "cand.fb.norm.vcf.gz"))

    truth_keys = load_vcf(tnorm)
    vf = pysam.VariantFile(cnorm)
    norm_key_by_id = {}
    for rec in vf.fetch():
        if rec.alts is None:
            continue
        for alt in rec.alts:
            norm_key_by_id[rec.id] = (rec.contig, rec.pos, rec.ref, alt)
    vf.close()

    task_id = task_path.name
    rows = []
    for i, c in enumerate(cands):
        nkey = norm_key_by_id.get(f"C{i}")
        label = 0
        zyg = -1
        if nkey is not None and nkey in truth_keys:
            label = 1
            gt = truth_keys[nkey]
            if gt is not None:
                zyg = 1 if (len(set(gt)) == 1 and gt[0] != 0) else 0
        row = to_feature_row(c)
        row.update(
            label=label,
            zygosity=zyg,
            task_id=task_id,
            pos=c["pos"],
            ref=c["ref"],
            alt=c["alt"],
            vtype=c["vtype"],
            truth_count=len(truth_keys),
            qual=c.get("qual", 0),
            fb_ao=c.get("fb_ao", c.get("alt_reads", 0)),
            fb_af=c.get("fb_af", c.get("af", 0)),
        )
        rows.append(row)

    pos = sum(r["label"] for r in rows)
    print(
        f"  {task_id}: {len(rows)} candidates, {pos} positives "
        f"(truth={len(truth_keys)})"
    )
    if pos < len(truth_keys):
        print(
            f"    !! caller missed {len(truth_keys) - pos} truth variants"
        )
    return rows


def main(tasks_root=None, out=None):
    tasks_root = Path(tasks_root or MODEL_DIR.parent / "truth")
    out = Path(out or MODEL_DIR / "dataset.parquet")
    all_rows = []
    for d in sorted(glob.glob(str(tasks_root / "*"))):
        if os.path.isdir(d):
            print(f"[task] {d}")
            try:
                all_rows.extend(process_task(d, tasks_root))
            except Exception as e:
                print(f"  ERROR {Path(d).name}: {e}")
    if not all_rows:
        raise RuntimeError("No training rows produced")
    df = pd.DataFrame(all_rows)
    df.to_parquet(out)
    print(
        f"\nWrote {out}: {len(df)} rows, {int(df.label.sum())} positives, "
        f"{df.task_id.nunique()} tasks"
    )
    print(f"positive rate = {df.label.mean():.4%}")
    return out


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else None,
        sys.argv[2] if len(sys.argv) > 2 else None,
    )
