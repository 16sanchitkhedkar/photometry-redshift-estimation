"""Compare every model's out-of-fold (CV) predictions on the same galaxies (test split untouched).

Finds runs/oof_<model>.parquet (baselines), runs/mlp/<run>/oof.parquet and
runs/**/cnn/<run>/oof.parquet (CNN/hybrid, e.g. unzipped Kaggle output in runs/kaggle/), plus a
"median" reference that predicts each training fold's median z.

For each model and group (all, BGS, LRG = LRG-only, LRG (any) = has the LRG bit, ...): sigma_nmad, outlier, bias, r2 with bootstrap 95% CIs,
and the paired difference to a reference model (same resampled galaxies for every model, so the
difference CI is much tighter than comparing two separate CIs).

Usage (from the repo root):
  python src/compare.py                     # reference = best overall sigma_nmad
  python src/compare.py --ref hgb --n-boot 1000
Writes runs/compare.csv (one row per model x group).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import MIN_N_CI, delta, point_metrics

METRICS = ["sigma_nmad", "outlier", "bias", "r2"]


def short(run):
    """mlp/cnn run names carry every hyperparameter; keep the part before the learning rate."""
    return run.split("_lr")[0]


def find_oofs(runs):
    found = {}
    for p in sorted(runs.glob("oof_*.parquet")):
        found[p.stem.removeprefix("oof_")] = p
    for p in sorted(runs.glob("mlp/*/oof.parquet")):
        found["mlp_" + short(p.parent.name)] = p
    for p in sorted(runs.glob("**/cnn/*/oof.parquet")):
        if "quick" not in p.parts:
            found[short(p.parent.name)] = p
    return found


def load(runs):
    paths = find_oofs(runs)
    if not paths:
        raise SystemExit(f"no out-of-fold files under {runs}/")
    base, preds = None, {}
    for name, p in paths.items():
        d = pd.read_parquet(p).set_index("TARGETID").sort_index()
        if base is None:
            base = d[["fold", "z", "target_class"]]
        elif not d.index.equals(base.index):
            print(f"skipping {name}: covers {len(d):,} galaxies, not the same {len(base):,}")
            continue
        preds[name] = d["z_pred"].to_numpy()
    # reference floor: each fold predicted with the median z of the other folds
    med = np.empty(len(base))
    for k in base["fold"].unique():
        m = (base["fold"] == k).to_numpy()
        med[m] = np.median(base["z"].to_numpy()[~m])
    preds["median"] = med
    return base, preds


def fast_metrics(z, zp, d):
    """point_metrics with delta precomputed (called thousands of times)."""
    md = np.median(d)
    ss_tot = np.sum((z - z.mean()) ** 2)
    return {"sigma_nmad": 1.4826 * np.median(np.abs(d - md)),
            "outlier": np.mean(np.abs(d) > 0.15),
            "bias": md,
            "r2": 1 - np.sum((z - zp) ** 2) / ss_tot if ss_tot > 0 else np.nan}


def compare(z, preds, ref, n_boot, rng):
    """Rows of metrics, CIs and paired differences to `ref` for one group of galaxies."""
    deltas = {k: delta(z, v) for k, v in preds.items()}
    point = {k: point_metrics(z, v) for k, v in preds.items()}
    boot = {k: {m: [] for m in METRICS} for k in preds}
    diff = {k: {m: [] for m in METRICS} for k in preds}
    if len(z) >= MIN_N_CI:
        for _ in range(n_boot):
            i = rng.integers(0, len(z), len(z))
            draw = {k: fast_metrics(z[i], preds[k][i], deltas[k][i]) for k in preds}
            for k in preds:
                for m in METRICS:
                    boot[k][m].append(draw[k][m])
                    diff[k][m].append(draw[k][m] - draw[ref][m])
    rows = []
    for k in preds:
        row = {"model": k, "n": len(z)}
        for m in METRICS:
            row[m] = point[k][m]
            b, dd = np.array(boot[k][m]), np.array(diff[k][m])
            row[f"{m}_lo"], row[f"{m}_hi"] = (np.quantile(b, [0.025, 0.975]) if len(b) else (np.nan,) * 2)
            row[f"d_{m}"] = point[k][m] - point[ref][m]
            row[f"d_{m}_lo"], row[f"d_{m}_hi"] = (np.quantile(dd, [0.025, 0.975]) if len(dd) else (np.nan,) * 2)
        rows.append(row)
    return rows


def show(t, ref):
    def ci(v, lo, hi, d=4):
        return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if pd.notna(lo) else f"{v:.{d}f}"

    out = pd.DataFrame({
        "sigma_nmad": [ci(*r) for r in t[["sigma_nmad", "sigma_nmad_lo", "sigma_nmad_hi"]].to_numpy()],
        f"vs {ref}": [ci(*r) if m != ref else "" for m, r in
                      zip(t["model"], t[["d_sigma_nmad", "d_sigma_nmad_lo", "d_sigma_nmad_hi"]].to_numpy())],
        "outlier %": [ci(*(100 * r), d=2) for r in t[["outlier", "outlier_lo", "outlier_hi"]].to_numpy()],
        "bias": [f"{v:+.4f}" for v in t["bias"]],
        "r2": [ci(*r, d=3) for r in t[["r2", "r2_lo", "r2_hi"]].to_numpy()],
    }, index=t["model"].to_numpy())
    return out.to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ref", help="model to difference against (default: best overall sigma_nmad)")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base, preds = load(Path(args.runs))
    z = base["z"].to_numpy()
    ref = args.ref or min(preds, key=lambda k: point_metrics(z, preds[k])["sigma_nmad"])
    if ref not in preds:
        raise SystemExit(f"--ref {ref} not among {sorted(preds)}")
    print(f"{len(preds)} models on {len(z):,} CV galaxies, reference {ref}, {args.n_boot} bootstraps\n")

    groups = {"all": np.ones(len(z), bool)}
    groups.update({g: (base["target_class"] == g).to_numpy() for g in sorted(base["target_class"].unique())})
    # target_class puts BGS+LRG overlaps under BGS; also score everything with the LRG bit
    cat = pd.read_parquet(Path(args.data) / "catalog.parquet", columns=["TARGETID", "is_lrg"])
    groups["LRG (any)"] = cat.set_index("TARGETID")["is_lrg"].reindex(base.index).fillna(False).to_numpy(bool)
    rng = np.random.default_rng(args.seed)
    tables = []
    for g, m in groups.items():
        t = pd.DataFrame(compare(z[m], {k: v[m] for k, v in preds.items()}, ref, args.n_boot, rng))
        t.insert(1, "group", g)
        tables.append(t)
        if g == "all":
            order = t.sort_values("sigma_nmad")["model"].tolist()
        t = t.set_index("model").loc[order].reset_index()
        note = " (too few for CIs)" if m.sum() < MIN_N_CI else ""
        print(f"== {g}: n = {m.sum():,}{note}")
        print(show(t, ref) + "\n")

    out = Path(args.runs) / "compare.csv"
    pd.concat(tables).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
