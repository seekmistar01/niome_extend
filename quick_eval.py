#!/usr/bin/env python3
import lightgbm as lgb
import pandas as pd
from pathlib import Path

from evaluate_model import predict_task

MODEL_DIR = Path(__file__).resolve().parent
detect = lgb.Booster(model_file=str(MODEL_DIR / "detect.txt"))
zyg = lgb.Booster(model_file=str(MODEL_DIR / "zygosity.txt"))
ref = str((MODEL_DIR.parent / "ref.fa").resolve())
tasks_root = MODEL_DIR.parent / "truth"

results = []
for d in sorted(tasks_root.iterdir()):
    if not d.is_dir():
        continue
    r = predict_task(d, detect, zyg, ref)
    if r:
        results.append(r)
        print(
            f"{r['task_id'][:8]} recall={r['recall']:.1%} "
            f"tp={r['tp']}/{r['truth']} score={r['vcf_score']:.3f}"
        )

if results:
    df = pd.DataFrame(results)
    df.to_csv(MODEL_DIR / "eval_summary.csv", index=False)
    print(f"\nMean recall: {df.recall.mean():.1%}")
    print(f"Mean vcf_score: {df.vcf_score.mean():.3f}")
