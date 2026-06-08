#!/usr/bin/env python3
"""
train.py
--------
Train the two models the miner needs:

  1. DETECTION model  -- P(candidate is a true variant)   [LightGBM, binary]
  2. ZYGOSITY model   -- P(hom 1/1 | it is a true variant) [LightGBM, binary]

Validation is GROUP K-fold by task_id (a CFTR region never appears in both
train and validation -> honest estimate of live performance).

It then sweeps selection strategies using an in-memory port of the validator's
weighted vcf_score (depth-weighted TP/FP/FN + count_penalty) so you pick the
operating point that maximises the ACTUAL leaderboard score:

  - top-K with K = expected_variant_count   (if the task supplies it)
  - global probability threshold t          (fallback if it doesn't)

Outputs: detect.txt, zygosity.txt (LightGBM model files) + chosen threshold.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

from features import FEATURE_COLS


def variant_weight(d):
    return 0.3 if d < 8 else (0.6 if d < 14 else 1.0)


def task_vcf_score(g, selected, zyg_pred):
    """Replicate vcf_score for ONE task given a boolean selection over its
    candidate rows. `g` has columns label, zygosity, depth, truth_count."""
    tp = fp = fn = 0.0
    truth_count = int(g["truth_count"].iloc[0])
    n_pos_cand = int(g["label"].sum())
    for w_row, lab, zt, sel, zp in zip(
            g["depth"].map(variant_weight), g["label"], g["zygosity"],
            selected, zyg_pred):
        if sel and lab == 1:
            match = 1.0 if (zt < 0 or zt == zp) else 0.5
            tp += w_row * match
            fn += w_row * (1 - match)
        elif sel and lab == 0:
            fp += w_row
        elif not sel and lab == 1:
            fn += w_row
    # truths the caller never produced as candidates -> pure FN (approx weight)
    fn += 0.6 * max(0, truth_count - n_pos_cand)

    miner_count = int(selected.sum())
    cp = (min(miner_count, truth_count) / max(miner_count, truth_count)
          ) if (miner_count and truth_count) else 0.0
    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return (0.4 * f1 + 0.3 * p + 0.3 * r) * cp


DETECT_PARAMS = dict(
    objective="binary", metric="average_precision",
    learning_rate=0.03, num_leaves=31, min_child_samples=20,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    scale_pos_weight=10.0, verbose=-1,
)
ZYG_PARAMS = dict(
    objective="binary", metric="binary_logloss",
    learning_rate=0.05, num_leaves=15, min_child_samples=10, verbose=-1,
)


def main(path="dataset.parquet"):
    df = pd.read_parquet(path).reset_index(drop=True)
    X = df[FEATURE_COLS]
    y = df["label"].values
    groups = df["task_id"].values
    gkf = GroupKFold(n_splits=min(5, df["task_id"].nunique()))

    # ---- out-of-fold detection predictions -----------------------------
    oof = np.zeros(len(df))
    for tr, va in gkf.split(X, y, groups):
        dtr = lgb.Dataset(X.iloc[tr], y[tr])
        dva = lgb.Dataset(X.iloc[va], y[va], reference=dtr)
        m = lgb.train(DETECT_PARAMS, dtr, num_boost_round=600,
                      valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    df["p"] = oof

    # ---- zygosity (trained on positives only) --------------------------
    pos = df[df.label == 1].copy()
    zyg_oof = np.zeros(len(pos))
    pos = pos.reset_index(drop=True)
    Xz, yz, gz = pos[FEATURE_COLS], pos["zygosity"].clip(lower=0).values, pos["task_id"].values
    if pos["task_id"].nunique() >= 2:
        for tr, va in GroupKFold(n_splits=min(5, pos.task_id.nunique())).split(Xz, yz, gz):
            mz = lgb.train(ZYG_PARAMS, lgb.Dataset(Xz.iloc[tr], yz[tr]),
                           num_boost_round=200)
            zyg_oof[va] = mz.predict(Xz.iloc[va])
    pos["zyg_pred"] = (zyg_oof > 0.5).astype(int)
    zyg_lookup = dict(zip(zip(pos.task_id, pos.pos, pos.ref, pos.alt), pos.zyg_pred))

    # ---- evaluate selection strategies on OOF predictions --------------
    def eval_strategy(select_fn):
        scores = []
        for tid, g in df.groupby("task_id"):
            g = g.sort_values("p", ascending=False).reset_index(drop=True)
            sel = select_fn(g)
            zp = np.array([zyg_lookup.get((tid, r.pos, r.ref, r.alt), 0)
                           for r in g.itertuples()])
            scores.append(task_vcf_score(g, sel, zp))
        return float(np.mean(scores))

    print("\n=== STRATEGY COMPARISON (mean offline vcf_score) ===")

    # A) oracle: top-K with K = true count  -> realistic ceiling for this caller
    oracle = eval_strategy(lambda g: g.index < int(g.label.sum() or 1))
    print(f"  top-K (K = true count, ORACLE ceiling) : {oracle:.4f}")

    # B) top-K with K = expected_variant_count (simulate: assume == true count)
    #    In production you read it from the task; here it equals the oracle row.

    # C) global probability threshold sweep
    best_t, best_s = 0.5, -1
    for t in np.linspace(0.05, 0.95, 19):
        s = eval_strategy(lambda g, t=t: (g["p"].values >= t))
        if s > best_s:
            best_s, best_t = s, t
    print(f"  best global threshold t={best_t:.2f}      : {best_s:.4f}")

    # ---- retrain final models on ALL data ------------------------------
    final = lgb.train(DETECT_PARAMS, lgb.Dataset(X, y), num_boost_round=600)
    final.save_model("detect.txt")
    if pos.task_id.nunique() >= 2:
        mz_final = lgb.train(ZYG_PARAMS, lgb.Dataset(Xz, yz), num_boost_round=200)
        mz_final.save_model("zygosity.txt")

    default_k = int(df.groupby("task_id")["truth_count"].first().median())
    json.dump({
        "threshold": best_t,
        "default_k": default_k,
        "oof_score_threshold": best_s,
        "oof_score_topk_oracle": oracle,
    }, open("operating_point.json", "w"), indent=2)

    print("\nFeature importance (gain):")
    imp = sorted(zip(FEATURE_COLS, final.feature_importance("gain")),
                 key=lambda x: -x[1])
    for f, v in imp[:12]:
        print(f"  {f:16s} {v:12.0f}")
    print("\nSaved: detect.txt, zygosity.txt, operating_point.json")
    print(f"\nGuidance: if tasks provide expected_variant_count, use TOP-K "
          f"(ceiling {oracle:.3f}). Otherwise use threshold {best_t:.2f}.")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "dataset.parquet")
