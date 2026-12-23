"""Bootstrap CIs, paired tests, effect sizes and multiple-comparison correction."""
import numpy as np
import pandas as pd


def bootstrap_ci(x, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.RandomState(seed)
    means = x[rng.randint(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def cohens_dz(diff):
    diff = np.asarray(diff, dtype=float)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else 0.0


def paired_compare(a, b, n_boot=10000, alpha=0.05, seed=0):
    """a - b on the same items. Returns mean diff, bootstrap CI, paired-bootstrap p, Wilcoxon p, Cohen's d_z."""
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[ok]
    rng = np.random.RandomState(seed)
    boots = d[rng.randint(0, len(d), (n_boot, len(d)))].mean(1)
    p_boot = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    try:
        p_w = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p_w = 1.0
    return {"n": int(len(d)), "mean_diff": float(d.mean()),
            "ci_low": float(np.percentile(boots, 100 * alpha / 2)), "ci_high": float(np.percentile(boots, 100 * (1 - alpha / 2))),
            "p_bootstrap": min(1.0, p_boot), "p_wilcoxon": p_w, "cohens_dz": cohens_dz(d)}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def summarize_systems(df, metrics, n_boot=10000, alpha=0.05):
    """df: long per-sample table with columns system, cluster_id, <metrics>. Mean, SD, 95% CI per system."""
    rows = []
    for sysname, g in df.groupby("system"):
        for m in metrics:
            if m in g and g[m].notna().any():
                mean, lo, hi = bootstrap_ci(g[m].values, n_boot, alpha)
                rows.append({"system": sysname, "metric": m, "n": int(g[m].notna().sum()), "mean": mean,
                             "std": float(g[m].std(ddof=1)), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def compare_to_reference(df, ref_system, metrics, n_boot=10000, alpha=0.05):
    """Paired comparison of every system against `ref_system` (matched on cluster_id) with Holm correction per metric."""
    rows = []
    ref = df[df.system == ref_system].set_index("cluster_id")
    for m in metrics:
        batch = []
        for sysname, g in df.groupby("system"):
            if sysname == ref_system:
                continue
            g = g.set_index("cluster_id")
            ids = ref.index.intersection(g.index)
            if len(ids) < 5 or m not in g:
                continue
            r = paired_compare(ref.loc[ids, m].values, g.loc[ids, m].values, n_boot, alpha)
            batch.append({"reference": ref_system, "system": sysname, "metric": m, **r})
        if batch:
            adj = holm([b["p_wilcoxon"] for b in batch])
            for b, a in zip(batch, adj):
                b["p_wilcoxon_holm"] = float(a)
                b["significant_holm_0.05"] = bool(a < 0.05)
            rows += batch
    return pd.DataFrame(rows)
