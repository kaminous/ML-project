"""Tables (CSV + Markdown) and figures from per-sample metric files."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from evaluation.evaluate import METRICS
from evaluation.statistical_analysis import compare_to_reference, summarize_systems


def _md(df, floatfmt=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def make_report(cfg, ref_system="coheratext@full", glob_pat="*_per_sample.csv"):
    mdir = os.path.join(cfg["paths"]["outputs"], "metrics")
    fdir = os.path.join(cfg["paths"]["outputs"], "figures")
    files = [f for f in glob.glob(os.path.join(mdir, glob_pat))]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ms = [m for m in METRICS if m in df]
    e = cfg["evaluation"]
    summ = summarize_systems(df, ms, e["bootstrap_samples"], e["alpha"])
    summ.to_csv(os.path.join(mdir, "summary_all.csv"), index=False)
    wide = summ.pivot(index="system", columns="metric", values="mean")
    wide = wide[[m for m in ms if m in wide.columns]].reset_index()
    open(os.path.join(mdir, "summary_table.md"), "w").write(_md(wide))
    if ref_system in set(df.system):
        cmp_ = compare_to_reference(df, ref_system, ms, e["bootstrap_samples"], e["alpha"])
        cmp_.to_csv(os.path.join(mdir, f"paired_vs_{ref_system.replace('@', '_')}.csv"), index=False)
    comp = df.groupby("system")[["time_s", "peak_gpu_mb"]].agg(["mean", "max"])
    comp.columns = ["_".join(c) for c in comp.columns]
    comp.reset_index().to_csv(os.path.join(mdir, "computational_requirements.csv"), index=False)
    for m in [x for x in ["rougeL", "bertscore_f1", "nli_support", "entity_hallucination_rate"] if x in ms]:
        s = summ[summ.metric == m].sort_values("mean")
        plt.figure(figsize=(8, 0.5 * len(s) + 1.5))
        plt.barh(s.system, s["mean"], xerr=[s["mean"] - s.ci_low, s.ci_high - s["mean"]], color=sns.color_palette("deep")[0])
        plt.xlabel(f"{m} (mean, 95% bootstrap CI)")
        plt.tight_layout()
        plt.savefig(os.path.join(fdir, f"{m}.png"), dpi=150)
        plt.close()
    return summ
