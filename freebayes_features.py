#!/usr/bin/env python3
"""Ultra-sensitive FreeBayes candidate generation + feature extraction."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pysam

from features import extract_candidates, parse_region

REGION = "chr7:117480000-117670000"
FB_ARGS = [
    "--pooled-continuous",
    "--min-alternate-count", "1",
    "--min-alternate-fraction", "0.001",
]


def _wsl_path(path):
    out = subprocess.run(
        ["wsl", "-d", "Ubuntu", "-e", "wslpath", "-a", str(Path(path).resolve())],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def _use_wsl():
    if sys.platform != "win32":
        return False
    try:
        r = subprocess.run(
            ["wsl", "-d", "Ubuntu", "-e", "which", "freebayes"],
            capture_output=True, text=True, timeout=15,
        )
        return r.returncode == 0
    except Exception:
        return False


def run_freebayes(reference: str, bam: str, out_vcf: str) -> str:
    ref = Path(reference).resolve()
    bam_p = Path(bam).resolve()
    out = Path(out_vcf).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if _use_wsl():
        wsl_ref, wsl_bam, wsl_out = map(_wsl_path, (ref, bam_p, out))
        cmd = (
            f"freebayes -f {wsl_ref} -r {REGION} "
            f"{' '.join(FB_ARGS)} {wsl_bam} > {wsl_out}"
        )
        subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd],
                         check=True)
    else:
        cmd = (
            f"freebayes -f {ref} -r {REGION} {' '.join(FB_ARGS)} "
            f"{bam_p} > {out}"
        )
        subprocess.run(cmd, shell=True, check=True)
    return str(out)


def _parse_info(info: str, key: str, default=0.0):
    m = re.search(rf"(?:^|;){key}=([^;]+)", info)
    if not m:
        return default
    try:
        return float(m.group(1))
    except ValueError:
        return default


def _vtype(ref: str, alt: str) -> str:
    if len(alt) > len(ref):
        return "INS"
    if len(alt) < len(ref):
        return "DEL"
    return "SNP"


def parse_freebayes_vcf(vcf_path: str):
    vf = pysam.VariantFile(vcf_path)
    rows = []
    for rec in vf.fetch():
        if not rec.alts:
            continue
        info = dict(rec.info) if rec.info else {}
        dp = float(info.get("DP", 0) or 0)
        for alt in rec.alts:
            ao = _parse_info_from_dict(info, "AO", alt_index=rec.alts.index(alt))
            ro = float(info.get("RO", 0) or 0)
            qual = rec.qual if rec.qual is not None else 0.0
            af = ao / dp if dp else 0.0
            rows.append({
                "chrom": rec.contig,
                "pos": int(rec.pos),
                "ref": rec.ref,
                "alt": alt,
                "vtype": _vtype(rec.ref, alt),
                "ilen": abs(len(alt) - len(rec.ref)),
                "depth": dp,
                "alt_reads": ao,
                "ro": ro,
                "af": round(af, 4),
                "qual": qual,
                "fb_dp": dp,
                "fb_ao": ao,
                "fb_ro": ro,
                "fb_af": round(af, 4),
            })
    vf.close()
    return rows


def _parse_info_from_dict(info, key, alt_index=0):
    val = info.get(key)
    if val is None:
        return 0.0
    if isinstance(val, (tuple, list)):
        return float(val[alt_index] if alt_index < len(val) else val[0])
    return float(val)


def merge_pileup_features(fb_rows, pileup_rows):
    """Attach rich pileup features when the same normalized allele exists."""
    lookup = {}
    for c in pileup_rows:
        lookup[(c["chrom"], c["pos"], c["ref"], c["alt"])] = c

    merged = []
    for r in fb_rows:
        key = (r["chrom"], r["pos"], r["ref"], r["alt"])
        p = lookup.get(key)
        if p:
            row = dict(p)
            row["qual"] = r.get("qual", 0)
            row["fb_dp"] = r["fb_dp"]
            row["fb_ao"] = r["fb_ao"]
            row["fb_ro"] = r["fb_ro"]
            row["fb_af"] = r["fb_af"]
        else:
            row = {
                "chrom": r["chrom"], "pos": r["pos"], "ref": r["ref"], "alt": r["alt"],
                "vtype": r["vtype"], "ilen": r["ilen"],
                "depth": r["depth"], "alt_reads": r["alt_reads"], "af": r["af"],
                "alt_fwd": 0, "alt_rev": 0, "ref_fwd": 0, "ref_rev": 0,
                "strand_odds": 0.0, "alt_strand_frac": 0.5,
                "bq_mean": 0.0, "bq_min": 0, "alt_mq_mean": 60.0,
                "site_mq_mean": 60.0, "low_mq_frac": 0.0,
                "readpos_mean": 0.5, "readpos_min": 0,
                "homopolymer": 0, "gc": 0.5, "ref_bq_mean": 30.0,
                "n_nearby": 0,
                "qual": r.get("qual", 0),
                "fb_dp": r["fb_dp"], "fb_ao": r["fb_ao"],
                "fb_ro": r["fb_ro"], "fb_af": r["fb_af"],
            }
        merged.append(row)
    return merged


def extract_freebayes_candidates(reference: str, bam: str, work_dir: str):
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    vcf = work / "freebayes_ultra.vcf"
    if not vcf.exists() or vcf.stat().st_size == 0:
        run_freebayes(reference, bam, str(vcf))
    fb_rows = parse_freebayes_vcf(str(vcf))
    pileup_rows = extract_candidates(reference, bam)
    return merge_pileup_features(fb_rows, pileup_rows)
