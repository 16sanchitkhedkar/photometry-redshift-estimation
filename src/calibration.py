"""Are the Gaussian heads' uncertainties calibrated? (issue #118). CV out-of-fold only.

Uses every OOF file with a sigma_log1pz column (MLP gauss, CNN/hybrid gauss once trained).
Everything is in log(1 + z), where the heads predict mean mu and sigma:
  r   = (log(1 + z) - mu) / sigma, which should be N(0, 1)
  PIT = Phi(r), which should be uniform

Reported per model, overall and per class: coverage of the 68% and 95% intervals, before and
after a single temperature T (sigma -> T * sigma). T is cross-fitted, so it's fair: fold k
uses T fitted on the other four folds. Two fits:
  T_nll     minimizes the Gaussian NLL (T^2 = mean r^2; pulled up by outliers)
  T_68      matches the 68% interval (68th percentile of |r| = 0.994 T; robust)
Figures (runs/figures/calibration_<model>.png): PIT histogram, reliability (nominal vs observed
coverage, raw and scaled), and predicted sigma vs the actual robust scatter, in bins of sigma.

Usage (from the repo root):  python src/calibration.py
Writes runs/calibration.csv.
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from compare import find_oofs

LEVELS = np.linspace(0.05, 0.95, 19)


def coverage(r, p):
    return np.mean(np.abs(r) < norm.ppf(0.5 + p / 2))


def cross_fit_T(r, folds, how):
    T = np.empty(len(r))
    for k in np.unique(folds):
        rest = r[folds != k]
        T[folds == k] = (np.sqrt(np.mean(rest ** 2)) if how == "nll"
                         else np.quantile(np.abs(rest), 0.68) / norm.ppf(0.84))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    runs = Path(args.runs)
    figs = runs / "figures"
    figs.mkdir(exist_ok=True)
    is_lrg = pd.read_parquet(Path(args.data) / "catalog.parquet",
                             columns=["TARGETID", "is_lrg"]).set_index("TARGETID")["is_lrg"]

    rows = []
    for name, path in find_oofs(runs).items():
        d = pd.read_parquet(path)
        if "sigma_log1pz" not in d:
            continue
        r = (np.log1p(d["z"]) - np.log1p(d["z_pred"])).to_numpy() / d["sigma_log1pz"].to_numpy()
        folds = d["fold"].to_numpy()
        T = {"raw": np.ones(len(r)), "T_nll": cross_fit_T(r, folds, "nll"),
             "T_68": cross_fit_T(r, folds, "68")}
        groups = {"all": np.ones(len(r), bool)}
        groups.update({g: (d["target_class"] == g).to_numpy() for g in ("BGS", "LRG")})
        groups["LRG (any)"] = is_lrg.reindex(d["TARGETID"]).fillna(False).to_numpy(bool)

        print(f"== {name}: {len(r):,} galaxies; full-data T_nll {np.sqrt(np.mean(r ** 2)):.3f}, "
              f"T_68 {np.quantile(np.abs(r), 0.68) / norm.ppf(0.84):.3f}")
        for g, m in groups.items():
            for how, t in T.items():
                rs = r[m] / t[m]
                row = {"model": name, "group": g, "n": int(m.sum()), "scaling": how,
                       "T": float(np.mean(t[m])), "cov68": coverage(rs, 0.68),
                       "cov95": coverage(rs, 0.95), "frac_beyond_3sigma": np.mean(np.abs(rs) > 3)}
                rows.append(row)
        t = pd.DataFrame([x for x in rows if x["model"] == name])
        print(t.pivot_table(index="group", columns="scaling", values=["cov68", "cov95"], sort=False)
              .round(3).to_string() + "\n")

        # figures
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
        ax[0].hist(norm.cdf(r), bins=40, range=(0, 1), density=True, color="#4a7ab5")
        ax[0].axhline(1, color="k", lw=1, ls="--")
        ax[0].set(title="PIT histogram (flat = calibrated)", xlabel="PIT = Φ(r)", ylabel="density")
        for how, c in [("raw", "#4a7ab5"), ("T_nll", "#d9822b"), ("T_68", "#3a9a5b")]:
            obs = [coverage(r / T[how], p) for p in LEVELS]
            lab = "raw" if how == "raw" else f"{how} (T≈{T[how].mean():.2f})"
            ax[1].plot(LEVELS, obs, "o-", ms=3, color=c, label=lab)
        ax[1].plot([0, 1], [0, 1], "k--", lw=1)
        ax[1].set(title="Reliability", xlabel="nominal coverage", ylabel="observed coverage")
        ax[1].legend(fontsize=8)
        sig = d["sigma_log1pz"].to_numpy()
        res = (np.log1p(d["z_pred"]) - np.log1p(d["z"])).to_numpy()
        edges = np.quantile(sig, np.linspace(0, 1, 11))
        b = np.clip(np.digitize(sig, edges[1:-1]), 0, 9)
        pred = [np.median(sig[b == i]) for i in range(10)]
        obs = [1.4826 * np.median(np.abs(res[b == i] - np.median(res[b == i]))) for i in range(10)]
        ax[2].loglog(pred, obs, "o-", color="#4a7ab5")
        lim = [min(pred + obs) * 0.8, max(pred + obs) * 1.2]
        ax[2].plot(lim, lim, "k--", lw=1)
        for axis in (ax[2].xaxis, ax[2].yaxis):
            axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[2].set_xticks([0.01, 0.02, 0.04, 0.08])
        ax[2].set_yticks([0.01, 0.02, 0.04, 0.08])
        ax[2].set(title="Predicted σ vs actual scatter (σ deciles)", xlabel="median predicted σ",
                  ylabel="robust scatter of residuals (NMAD)")
        fig.suptitle(f"{name}: uncertainty calibration (CV out-of-fold, log(1+z))")
        fig.tight_layout()
        fig.savefig(figs / f"calibration_{name}.png", dpi=150)
        plt.close(fig)

    if not rows:
        raise SystemExit("no out-of-fold file with sigma_log1pz found")
    pd.DataFrame(rows).to_csv(runs / "calibration.csv", index=False)
    print(f"wrote {runs}/calibration.csv and {figs}/calibration_*.png")


if __name__ == "__main__":
    main()
