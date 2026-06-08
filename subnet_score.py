#!/usr/bin/env python3
"""
subnet_score.py
---------------
Faithful offline reimplementation of the validator's VCF scoring
(niome_subnet/genomics/scoring.py). Use it to choose the decision threshold /
top-K so you optimise the ACTUAL leaderboard score instead of a proxy metric.

vcf_score = (0.4*f1 + 0.3*p + 0.3*r) * count_penalty
(annotation is a separate 0.3 of the final score; handled elsewhere.)
"""
import subprocess
from collections import defaultdict
import pysam


def normalize_gt(gt):
    if gt is None:
        return None
    return tuple(sorted(a if a is not None else -1 for a in gt))


def load_vcf(path):
    vcf = pysam.VariantFile(path)
    out = {}
    for rec in vcf.fetch():
        if rec.alts is None:
            continue
        for alt in rec.alts:
            gt = None
            try:
                gt = normalize_gt(next(iter(rec.samples.values()))["GT"])
            except Exception:
                pass
            out[(rec.contig, rec.pos, rec.ref, alt)] = gt
    return out


def _bcftools():
    import sys
    from pathlib import Path
    if sys.platform == "win32":
        shim = Path(__file__).resolve().parents[2] / "venv" / "Scripts" / "bcftools.cmd"
        if shim.exists():
            return str(shim)
    return "bcftools"


def norm(vcf_in, ref, out):
    bcft = _bcftools()
    subprocess.run([bcft, "norm", "-f", ref, "-c", "x", "-m", "-both",
                    vcf_in, "-Oz", "-o", out], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([bcft, "index", "-f", out], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


def load_depth(bam):
    b = pysam.AlignmentFile(bam, "rb")
    depth = defaultdict(int)
    for col in b.pileup():
        depth[col.reference_pos + 1] = col.nsegments
    b.close()
    return depth


def variant_weight(d):
    if d < 8:
        return 0.3
    if d < 14:
        return 0.6
    return 1.0


def score_sets(truth, pred, depth):
    tp = fp = fn = 0.0
    for key, tgt in truth.items():
        w = variant_weight(depth.get(key[1], 0))
        if key in pred:
            match = 1.0 if (tgt is None or tgt == pred[key]) else 0.5
            tp += w * match
            fn += w * (1.0 - match)
        else:
            fn += w
    for key in pred:
        if key not in truth:
            fp += variant_weight(depth.get(key[1], 0))
    return tp, fp, fn


def vcf_score(truth_norm_vcf, miner_vcf, ref, bam, miner_norm_out=None):
    """truth_norm_vcf and miner_vcf are paths (miner_vcf will be normalised)."""
    import os
    import tempfile
    if miner_norm_out is None:
        fd, miner_norm_out = tempfile.mkstemp(suffix=".miner.norm.vcf.gz")
        os.close(fd)
    mnorm = norm(miner_vcf, ref, miner_norm_out)
    truth = load_vcf(truth_norm_vcf)
    pred = load_vcf(mnorm)
    raw = len(load_vcf(miner_vcf))
    tc = len(truth)
    cp = (min(raw, tc) / max(raw, tc)) if (tc and raw) else 0.0
    depth = load_depth(bam)
    tp, fp, fn = score_sets(truth, pred, depth)
    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return (0.4 * f1 + 0.3 * p + 0.3 * r) * cp, dict(p=p, r=r, f1=f1, cp=cp,
                                                     raw=raw, truth=tc)
