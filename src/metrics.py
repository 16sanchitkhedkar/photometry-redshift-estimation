"""Photo-z metrics, shared by every model.

With delta = (z_pred - z_true) / (1 + z_true):
  sigma_nmad = 1.4826 * median(|delta - median(delta)|)   robust scatter
  outlier    = fraction with |delta| > 0.15
  bias       = median(delta)
  r2         = coefficient of determination on z

Usage:
  from metrics import report
  report(z_true, z_pred, groups=target_class)  # DataFrame: overall + per group, with 95% CIs

Run directly for a sanity check on the test split with a trivial predictor.
"""

import numpy as np
import pandas as pd

OUTLIER = 0.15
MIN_N_CI = 30  # groups smaller than this get point metrics only (CIs are meaningless)


def delta(z_true, z_pred):
    return (np.asarray(z_pred) - np.asarray(z_true)) / (1 + np.asarray(z_true))


def sigma_nmad(d):
    return 1.4826 * np.median(np.abs(d - np.median(d)))


def outlier_frac(d):
    return np.mean(np.abs(d) > OUTLIER)


def bias(d):
    return np.median(d)


def r2(z_true, z_pred):
    ss_res = np.sum((z_true - z_pred) ** 2)
    ss_tot = np.sum((z_true - np.mean(z_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def point_metrics(z_true, z_pred):
    z_true, z_pred = np.asarray(z_true, float), np.asarray(z_pred, float)
    d = delta(z_true, z_pred)
    return {
        "sigma_nmad": sigma_nmad(d),
        "outlier": outlier_frac(d),
        "bias": bias(d),
        "r2": r2(z_true, z_pred),
    }


def bootstrap(z_true, z_pred, n_boot=1000, seed=0):
    """95% percentile intervals for each metric."""
    z_true, z_pred = np.asarray(z_true, float), np.asarray(z_pred, float)
    rng = np.random.default_rng(seed)
    n = len(z_true)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        draws.append(point_metrics(z_true[i], z_pred[i]))
    draws = pd.DataFrame(draws)
    return draws.quantile(0.025), draws.quantile(0.975)


def report(z_true, z_pred, groups=None, n_boot=1000, seed=0):
    """Metrics overall and per group, each with a bootstrap 95% CI.

    Returns a DataFrame indexed by group ("all" first) with columns
    n, <metric>, <metric>_lo, <metric>_hi.
    """
    z_true, z_pred = np.asarray(z_true, float), np.asarray(z_pred, float)
    subsets = {"all": np.ones(len(z_true), bool)}
    if groups is not None:
        groups = np.asarray(groups)
        for g in sorted(np.unique(groups)):
            subsets[g] = groups == g

    rows = {}
    for name, m in subsets.items():
        row = {"n": int(m.sum())}
        point = point_metrics(z_true[m], z_pred[m])
        if m.sum() >= MIN_N_CI:
            lo, hi = bootstrap(z_true[m], z_pred[m], n_boot, seed)
        else:
            lo = hi = {k: np.nan for k in point}
        for k, v in point.items():
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = v, lo[k], hi[k]
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def pretty(table, digits=4):
    """Compact 'value [lo, hi]' view of a report() table for printing."""
    out = pd.DataFrame({"n": table["n"]})
    for k in ("sigma_nmad", "outlier", "bias", "r2"):
        if k in table:
            out[k] = [
                f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]" if pd.notna(lo)
                else f"{v:.{digits}f}" if pd.notna(v) else ""
                for v, lo, hi in zip(table[k], table[f"{k}_lo"], table[f"{k}_hi"])
            ]
    return out.to_string()


if __name__ == "__main__":
    # Sanity check on the test split: predicting the training median for everyone should give
    # R^2 ~ 0 and a large scatter; any real model must beat this.
    cat = pd.read_parquet("data/catalog.parquet")
    splits = pd.read_parquet("data/splits.parquet")
    df = splits.merge(cat[["TARGETID", "Z", "target_class"]], on="TARGETID")
    train, test = df[~df["test"]], df[df["test"]]

    z_pred = np.full(len(test), train["Z"].median())
    print("baseline: predict training median z for every test galaxy\n")
    print(pretty(report(test["Z"], z_pred, groups=test["target_class"], n_boot=200)))
