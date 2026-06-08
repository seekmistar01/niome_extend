#!/usr/bin/env python3
"""
features.py
-----------
Candidate generation + rich feature extraction for the NiOME CFTR task.

This replaces the weak `samtools mpileup` text parsing (DP / AF / alt_reads only)
with a single pysam pileup pass that, for every candidate allele, computes the
features that actually separate true variants from alignment / sequencing
artifacts:

    - allele fraction, depth, alt read count
    - strand bias  (alt fwd/rev, ref fwd/rev, symmetric strand-odds)
    - base quality of the alt-supporting bases (mean / min)
    - mapping quality at the site (mean, fraction low-MAPQ)
    - read-position bias (alt allele distance from read ends -- artifacts
      cluster at read ends)
    - local sequence context (homopolymer run length, GC, tandem-repeat hint)
    - variant type (SNP / INS / DEL), indel length
    - clustering (how many other candidates are nearby)

The SAME function is used for training-data generation and for inference, so
there is zero train/serve skew.

Convention: the UCSC sub-region FASTA has a contig header like
"chr7:117480000-117670000". We emit absolute chr7 coordinates so the VCF matches
truth.vcf, mirroring your original script:  genome_pos = region_start + ref_pos0.
If the contig is a plain name ("chr7") the offset is 0.
"""

import os
import re
import math
import subprocess
from collections import defaultdict

import pysam

# ---- candidate emission thresholds (KEEP THESE PERMISSIVE) -----------------
# The model does the precision work. The caller only needs high *recall*:
# every true variant must appear as a candidate, even at AF as low as a few %.
MIN_DEPTH      = 4
MIN_ALT_READS  = 2
MIN_AF         = 0.03

# reads we never count
def _usable(aln):
    return not (aln.is_secondary or aln.is_supplementary or
                aln.is_duplicate or aln.is_qcfail or aln.is_unmapped)


# ---------------------------------------------------------------------------
def ensure_index(reference, bam=None):
    if not os.path.exists(reference + ".fai"):
        pysam.faidx(reference)
    if bam and not os.path.exists(bam + ".bai"):
        pysam.index(bam)


def parse_region(reference):
    """Return (out_contig_name, region_offset0, contig_id_in_bam)."""
    fa = pysam.FastaFile(reference)
    contig = fa.references[0]
    fa.close()
    m = re.match(r"^([^:]+):(\d+)-(\d+)$", contig)
    if m:
        chrom, start, _ = m.group(1), int(m.group(2)), int(m.group(3))
        return chrom, start - 1, contig          # start is 1-based -> 0-based offset
    return contig, 0, contig


def _wsl_path(path):
    out = subprocess.run(
        ["wsl", "-d", "Ubuntu", "-e", "wslpath", "-a", os.path.abspath(path)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def _use_wsl_align():
    import sys
    if sys.platform != "win32":
        return False
    try:
        r = subprocess.run(
            ["wsl", "-d", "Ubuntu", "-e", "which", "bwa"],
            capture_output=True, text=True, timeout=15,
        )
        return r.returncode == 0
    except Exception:
        return False


def align(reference, r1, r2, bam_out, threads=4):
    """Plain `bwa mem` -> sorted/indexed BAM. Mirrors the validator's aligner."""
    if os.path.exists(bam_out + ".bai"):
        return bam_out

    if _use_wsl_align():
        wref, wr1, wr2, wbam = map(_wsl_path, (reference, r1, r2, bam_out))
        wsam = wbam + ".sam"
        if not os.path.exists(reference + ".bwt"):
            subprocess.run(
                ["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", f"bwa index {wref}"],
                check=True,
            )
        subprocess.run(
            ["wsl", "-d", "Ubuntu", "-e", "bash", "-lc",
             f"bwa mem -t {threads} {wref} {wr1} {wr2} -o {wsam}"],
            check=True,
        )
        subprocess.run(
            ["wsl", "-d", "Ubuntu", "-e", "bash", "-lc",
             f"samtools sort -o {wbam} {wsam} && rm -f {wsam} && samtools index {wbam}"],
            check=True,
        )
    else:
        bwa, sam = "bwa", "samtools"
        if not os.path.exists(reference + ".bwt"):
            subprocess.run(f"{bwa} index {reference}", shell=True, check=True)
        sam_tmp = bam_out + ".sam"
        subprocess.run(
            f"{bwa} mem -t {threads} {reference} {r1} {r2} -o {sam_tmp}",
            shell=True, check=True)
        subprocess.run(f"{sam} sort -o {bam_out} {sam_tmp}", shell=True, check=True)
        if os.path.exists(sam_tmp):
            os.remove(sam_tmp)
    if not os.path.exists(bam_out + ".bai"):
        if _use_wsl_align():
            subprocess.run(
                ["wsl", "-d", "Ubuntu", "-e", "bash", "-lc",
                 f"samtools index {_wsl_path(bam_out)}"],
                check=True,
            )
        else:
            pysam.index(bam_out)
    return bam_out


# ---------------------------------------------------------------------------
def _homopolymer_run(seq, pos0):
    """Length of the homopolymer run that position pos0 sits in."""
    if pos0 < 0 or pos0 >= len(seq):
        return 0
    b = seq[pos0]
    if b == "N":
        return 0
    n = 1
    i = pos0 - 1
    while i >= 0 and seq[i] == b:
        n += 1; i -= 1
    i = pos0 + 1
    while i < len(seq) and seq[i] == b:
        n += 1; i += 1
    return n


def _gc(seq, pos0, w=20):
    s = seq[max(0, pos0 - w): pos0 + w]
    if not s:
        return 0.0
    gc = sum(c in "GCgc" for c in s)
    return gc / len(s)


def _strand_odds(a_fwd, a_rev, r_fwd, r_rev):
    """Symmetric strand-odds-ratio (GATK SOR-style); high => strand biased."""
    a_fwd += 1; a_rev += 1; r_fwd += 1; r_rev += 1
    ratio = (a_fwd / a_rev) + (a_rev / a_fwd)
    refr = (r_fwd / (r_fwd + r_rev))
    altr = (a_fwd / (a_fwd + a_rev))
    sym = (refr * (1 - altr)) / ((1 - refr) * altr + 1e-9)
    return math.log(ratio) + math.log(sym + 1e-9)


# ---------------------------------------------------------------------------
def extract_candidates(reference, bam):
    """
    Single pileup pass. Returns a list of candidate dicts, each with absolute
    coordinates, REF/ALT, and the full feature vector.
    """
    chrom_out, offset0, contig_id = parse_region(reference)
    fa = pysam.FastaFile(reference)
    refseq = fa.fetch(contig_id).upper()
    fa.close()

    bamf = pysam.AlignmentFile(bam, "rb")
    cands = []

    for col in bamf.pileup(contig_id, truncate=True, max_depth=100000,
                           min_base_quality=0, stepper="nofilter"):
        ref_pos0 = col.reference_pos
        ref_base = refseq[ref_pos0] if ref_pos0 < len(refseq) else "N"
        if ref_base == "N":
            continue

        # per-allele accumulators
        snp = defaultdict(lambda: dict(n=0, fwd=0, rev=0, bq=[], mq=[], rp=[]))
        ins = defaultdict(lambda: dict(n=0, fwd=0, rev=0, bq=[], mq=[], rp=[]))
        dele = defaultdict(lambda: dict(n=0, fwd=0, rev=0, mq=[], rp=[]))
        ref_fwd = ref_rev = 0
        ref_bq = []; site_mq = []
        depth = 0

        for pr in col.pileups:
            aln = pr.alignment
            if not _usable(aln):
                continue
            depth += 1
            mq = aln.mapping_quality
            site_mq.append(mq)
            is_rev = aln.is_reverse
            qpos = pr.query_position
            rlen = aln.query_length or 1
            rp = min(qpos, rlen - 1 - qpos) if qpos is not None else 0  # dist from nearest end

            # insertion / deletion are signalled on THIS (anchor) column
            if pr.indel > 0 and qpos is not None:
                seq = aln.query_sequence[qpos + 1: qpos + 1 + pr.indel].upper()
                d = ins[seq]
                d["n"] += 1; d["fwd"] += not is_rev; d["rev"] += is_rev
                d["mq"].append(mq); d["rp"].append(rp)
                bq = aln.query_qualities[qpos] if aln.query_qualities is not None else 0
                d["bq"].append(bq)
            elif pr.indel < 0:
                dl = -pr.indel
                d = dele[dl]
                d["n"] += 1; d["fwd"] += not is_rev; d["rev"] += is_rev
                d["mq"].append(mq); d["rp"].append(rp)

            # SNP / ref base
            if pr.is_del or pr.is_refskip or qpos is None:
                continue
            base = aln.query_sequence[qpos].upper()
            bq = aln.query_qualities[qpos] if aln.query_qualities is not None else 0
            if base == ref_base:
                ref_fwd += not is_rev; ref_rev += is_rev; ref_bq.append(bq)
            elif base in "ACGT":
                d = snp[base]
                d["n"] += 1; d["fwd"] += not is_rev; d["rev"] += is_rev
                d["bq"].append(bq); d["mq"].append(mq); d["rp"].append(rp)

        if depth < MIN_DEPTH:
            continue

        gpos = offset0 + ref_pos0 + 1            # 1-based absolute VCF position
        site_mq_mean = sum(site_mq) / len(site_mq) if site_mq else 0
        low_mq_frac = sum(m < 20 for m in site_mq) / len(site_mq) if site_mq else 0
        hp = _homopolymer_run(refseq, ref_pos0)
        gc = _gc(refseq, ref_pos0)

        def _emit(vtype, ref, alt, d, ilen=0):
            n = d["n"]
            af = n / depth
            if n < MIN_ALT_READS or af < MIN_AF:
                return
            bq = d.get("bq", [])
            mq = d.get("mq", [])
            rp = d.get("rp", [])
            cands.append({
                "chrom": chrom_out, "pos": gpos, "ref": ref, "alt": alt,
                "vtype": vtype, "ilen": ilen,
                "depth": depth, "alt_reads": n, "af": round(af, 4),
                "alt_fwd": d["fwd"], "alt_rev": d["rev"],
                "ref_fwd": ref_fwd, "ref_rev": ref_rev,
                "strand_odds": round(_strand_odds(d["fwd"], d["rev"], ref_fwd, ref_rev), 3),
                "alt_strand_frac": round(d["fwd"] / max(1, n), 3),
                "bq_mean": round(sum(bq) / len(bq), 1) if bq else 0,
                "bq_min": min(bq) if bq else 0,
                "alt_mq_mean": round(sum(mq) / len(mq), 1) if mq else 0,
                "site_mq_mean": round(site_mq_mean, 1),
                "low_mq_frac": round(low_mq_frac, 3),
                "readpos_mean": round(sum(rp) / len(rp), 1) if rp else 0,
                "readpos_min": min(rp) if rp else 0,
                "homopolymer": hp, "gc": round(gc, 3),
                "ref_bq_mean": round(sum(ref_bq) / len(ref_bq), 1) if ref_bq else 0,
            })

        for alt, d in snp.items():
            _emit("SNP", ref_base, alt, d, 0)
        for seq, d in ins.items():
            _emit("INS", ref_base, ref_base + seq, d, len(seq))
        for dl, d in dele.items():
            delbases = refseq[ref_pos0 + 1: ref_pos0 + 1 + dl]
            _emit("DEL", ref_base + delbases, ref_base, d, dl)

    bamf.close()

    # clustering feature: how many other candidates within +/-50 bp
    positions = sorted(c["pos"] for c in cands)
    import bisect
    for c in cands:
        lo = bisect.bisect_left(positions, c["pos"] - 50)
        hi = bisect.bisect_right(positions, c["pos"] + 50)
        c["n_nearby"] = (hi - lo) - 1
    return cands


# columns fed to the model (order is stable -> safe to persist)
FEATURE_COLS = [
    "depth", "alt_reads", "af",
    "alt_fwd", "alt_rev", "ref_fwd", "ref_rev",
    "strand_odds", "alt_strand_frac",
    "bq_mean", "bq_min", "alt_mq_mean", "site_mq_mean", "low_mq_frac",
    "readpos_mean", "readpos_min",
    "homopolymer", "gc", "ref_bq_mean",
    "ilen", "n_nearby",
    "is_snp", "is_ins", "is_del",
]


def to_feature_row(c):
    r = {k: c.get(k, 0) for k in FEATURE_COLS if k not in ("is_snp", "is_ins", "is_del")}
    r["is_snp"] = int(c["vtype"] == "SNP")
    r["is_ins"] = int(c["vtype"] == "INS")
    r["is_del"] = int(c["vtype"] == "DEL")
    return r


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--r1", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--bam", default="aln.sorted.bam")
    args = ap.parse_args()
    ensure_index(args.ref)
    align(args.ref, args.r1, args.r2, args.bam)
    cs = extract_candidates(args.ref, args.bam)
    print(f"{len(cs)} candidates")
    print(json.dumps(cs[:3], indent=2))
