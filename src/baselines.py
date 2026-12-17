"""Classical catalog-feature baselines with sky-grouped 5-fold CV.

Models: ridge + polynomial basis, ridge + RBF basis (Nystroem), k-NN, random forest,
histogram gradient boosting. Each has a small hyperparameter grid; every config is scored
on the 5 CV folds from split.py. The test split is never touched here.

Target: models fit log(1 + z). Squared error in log(1 + z) ~= squared error in
delta = (z_pred - z) / (1 + z), the quantity our metrics are defined on.

Memory: degree-3 polynomial ridge expands 24 features into 2,925 columns. Built in one go
that needs ~10 GB per fold, so ChunkedPolyRidge builds it in row chunks instead (~1 GB).
Parallel models use at most N_JOBS cores. Peak memory is logged per config.

Outputs (runs/, git-ignored):
  baselines_cv.csv            one row per (model, feature set, config): mean/std CV metrics.
                              Written after every config; a rerun skips configs already in it.
  oof_<model>.parquet         out-of-fold predictions of each model's best config

Usage (from the repo root; run long jobs in the background with a log file):
  nohup python src/baselines.py > runs/baselines_log.txt 2>&1 &
  python src/baselines.py --models hgb knn
  python src/baselines.py --quick 20000 --out runs/quick   # small subset smoke test
  python src/baselines.py --rerun                          # ignore saved results
"""

import argparse
import ast
import itertools
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from metrics import point_metrics, pretty, report

DATA = Path("data")
N_JOBS = 4  # cores for k-NN / random forest; -1 (all 10) starves the rest of the machine

MAGS = ["mag_g", "mag_r", "mag_z", "mag_w1", "mag_w2"]
COLORS = ["g_r", "r_z", "z_w1", "w1_w2"]
FIBER = ["fibermag_g", "fibermag_r", "fibermag_z"]
SNR = ["log_snr_g", "log_snr_r", "log_snr_z", "log_snr_w1", "log_snr_w2"]
SHAPE = ["log_shape_r", "ellipticity", "SERSIC"]
MORPH = ["morph_DEV", "morph_EXP", "morph_REX", "morph_SER"]

FEATURE_SETS = {
    "full": MAGS + COLORS + FIBER + SNR + SHAPE + MORPH,  # 24 features
    "grz": ["mag_g", "mag_r", "mag_z", "g_r", "r_z"],  # optical only, like AstroCLIP's MLP
}


class ChunkedPolyRidge(BaseEstimator, RegressorMixin):
    """StandardScaler -> PolynomialFeatures -> StandardScaler -> Ridge, without ever holding
    the full polynomial matrix: its mean/std and the normal equations are accumulated over
    row chunks. Same solution as the sklearn pipeline, at ~chunk_size x n_poly memory."""

    def __init__(self, degree=2, alpha=1.0, chunk_size=8192):
        self.degree, self.alpha, self.chunk_size = degree, alpha, chunk_size

    def _poly_chunks(self, X):
        for i in range(0, len(X), self.chunk_size):
            Xc = (X[i:i + self.chunk_size] - self.x_mean_) / self.x_std_
            yield i, self.poly_.transform(Xc.astype(np.float64))

    def fit(self, X, y):
        X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
        self.x_mean_, self.x_std_ = X.mean(0), X.std(0)
        self.x_std_[self.x_std_ == 0] = 1
        self.poly_ = PolynomialFeatures(self.degree).fit(X[:1])
        p = self.poly_.n_output_features_

        s, ss = np.zeros(p), np.zeros(p)  # pass 1: mean / std of polynomial features
        for _, Z in self._poly_chunks(X):
            s += Z.sum(0)
            ss += (Z ** 2).sum(0)
        self.z_mean_ = s / len(X)
        var = ss / len(X) - self.z_mean_ ** 2
        self.z_std_ = np.where(var > 1e-12, np.sqrt(np.maximum(var, 0)), np.inf)  # const -> 0

        self.y_mean_ = y.mean()
        G, b = np.zeros((p, p)), np.zeros(p)  # pass 2: normal equations on standardized Z
        for i, Z in self._poly_chunks(X):
            Z = (Z - self.z_mean_) / self.z_std_
            G += Z.T @ Z
            b += Z.T @ (y[i:i + self.chunk_size] - self.y_mean_)
        G[np.diag_indices(p)] += self.alpha
        self.coef_ = np.linalg.solve(G, b)
        return self

    def predict(self, X):
        X = np.asarray(X, np.float64)
        out = np.empty(len(X))
        for i, Z in self._poly_chunks(X):
            out[i:i + len(Z)] = ((Z - self.z_mean_) / self.z_std_) @ self.coef_ + self.y_mean_
        return out


def models():
    """name -> (builder(**params) -> estimator, grid dict)."""
    return {
        "ridge_poly": (
            lambda degree, alpha: ChunkedPolyRidge(degree, alpha),
            {"degree": [1, 2, 3], "alpha": [0.1, 10, 1000]},
        ),
        "ridge_rbf": (
            lambda gamma, alpha: make_pipeline(
                StandardScaler(),
                Nystroem(gamma=gamma, n_components=1000, random_state=0),
                Ridge(alpha),
            ),
            {"gamma": [0.01, 0.05, 0.2], "alpha": [0.01, 1]},
        ),
        "knn": (
            lambda k: make_pipeline(
                StandardScaler(), KNeighborsRegressor(k, weights="distance", n_jobs=N_JOBS)
            ),
            {"k": [5, 10, 20, 50, 100]},
        ),
        "rf": (
            lambda max_depth, min_samples_leaf: RandomForestRegressor(
                n_estimators=100, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                max_features=0.33, n_jobs=N_JOBS, random_state=0,
            ),
            {"max_depth": [10, 20, None], "min_samples_leaf": [1, 5]},
        ),
        "hgb": (
            lambda learning_rate, max_leaf_nodes: HistGradientBoostingRegressor(
                learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=2000,
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                random_state=0,
            ),
            {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 63, 255]},
        ),
    }


def load(quick=None, test=False):
    """CV galaxies (default) or, with test=True, the held-out test split (final evaluation only)."""
    cat = pd.read_parquet(DATA / "catalog.parquet")
    splits = pd.read_parquet(DATA / "splits.parquet")
    splits["row"] = np.arange(len(splits))  # row in images64.npy
    df = splits.merge(cat, on="TARGETID", validate="one_to_one")
    df = df[df["test"] == test].reset_index(drop=True)  # CV only unless asked for test
    if quick:
        df = df.sample(n=quick, random_state=0).reset_index(drop=True)

    for b in ("g", "r", "z", "w1", "w2"):
        df[f"log_snr_{b}"] = np.log10(df[f"snr_{b}"])
    df["log_shape_r"] = np.log10(df["SHAPE_R"])
    for m in ("DEV", "EXP", "REX", "SER"):
        df[f"morph_{m}"] = (df["MORPHTYPE"] == m).astype(np.float32)
    return df


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # macOS reports bytes


def cv_predict(build, X, y_log, folds):
    """Out-of-fold predictions of z, plus per-fold metrics."""
    oof = np.empty(len(y_log))
    per_fold = []
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        est = build().fit(X[tr], y_log[tr])
        oof[va] = np.expm1(est.predict(X[va]))
        per_fold.append(point_metrics(np.expm1(y_log[va]), oof[va]))
    return oof, pd.DataFrame(per_fold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(models()))
    ap.add_argument("--quick", type=int, help="use a random subset of N galaxies")
    ap.add_argument("--out", default="runs", help="output folder")
    ap.add_argument("--rerun", action="store_true", help="ignore saved results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df = load(args.quick)
    y_log = np.log1p(df["Z"].to_numpy())
    folds = df["fold"].to_numpy()
    print(f"CV on {len(df):,} galaxies, {len(np.unique(folds))} sky-grouped folds, "
          f"n_jobs={N_JOBS}\n", flush=True)

    out_csv = out / "baselines_cv.csv"
    rows = [] if args.rerun or not out_csv.exists() else pd.read_csv(out_csv).to_dict("records")
    done = {(r["model"], r["features"], r["params"]) for r in rows}

    for name in args.models:
        build_fn, grid = models()[name]
        # grz-only features as a comparison point, for the cheap and the strongest model
        feature_sets = ["full", "grz"] if name in ("ridge_poly", "hgb") else ["full"]
        for fs in feature_sets:
            X = df[FEATURE_SETS[fs]].to_numpy(np.float32)
            for values in itertools.product(*grid.values()):
                params = dict(zip(grid, values))
                if (name, fs, str(params)) in done:
                    print(f"{name:10s} {fs:4s} {str(params):45s} already done, skipping")
                    continue
                t0 = time.time()
                _, per_fold = cv_predict(lambda: build_fn(**params), X, y_log, folds)
                mean, std = per_fold.mean(), per_fold.std()
                row = {"model": name, "features": fs, "params": str(params),
                       "seconds": round(time.time() - t0, 1), "peak_mb": round(peak_mb())}
                row.update({f"{k}": mean[k] for k in mean.index})
                row.update({f"{k}_std": std[k] for k in std.index})
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_csv, index=False)  # checkpoint after every config
                print(f"{name:10s} {fs:4s} {str(params):45s} sigma_nmad {mean['sigma_nmad']:.4f}"
                      f"  outlier {mean['outlier']:.4f}  r2 {mean['r2']:.4f}"
                      f"  ({row['seconds']}s, peak {row['peak_mb']} MB)", flush=True)

        # refit the best full-feature config once to save its out-of-fold predictions
        res = pd.DataFrame(rows)
        best = res[(res["model"] == name) & (res["features"] == "full")]
        best = best.loc[best["sigma_nmad"].idxmin()]
        params = ast.literal_eval(best["params"])
        oof, _ = cv_predict(lambda: build_fn(**params), df[FEATURE_SETS["full"]].to_numpy(
            np.float32), y_log, folds)
        pd.DataFrame({"TARGETID": df["TARGETID"], "fold": folds, "z": df["Z"], "z_pred": oof,
                      "target_class": df["target_class"]}).to_parquet(out / f"oof_{name}.parquet")
        print(f"\n{name} best {params} (out-of-fold, all folds pooled):")
        print(pretty(report(df["Z"], oof, groups=df["target_class"], n_boot=200)) + "\n",
              flush=True)

    res = pd.DataFrame(rows)
    res = res[res["model"].isin(args.models)]
    best_rows = res.loc[res.groupby(["model", "features"])["sigma_nmad"].idxmin()]
    cols = ["model", "features", "params", "sigma_nmad", "sigma_nmad_std", "outlier", "bias", "r2"]
    print("best config per model (mean ± std over 5 folds):")
    print(best_rows[cols].sort_values(["features", "sigma_nmad"]).round(4).to_string(index=False))
    print(f"\ntotal {time.time() - t_start:.0f}s, peak memory {peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
