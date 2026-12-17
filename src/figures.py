"""Figures and tables for the report (issue #120). Writes PNGs and markdown to runs/figures/.

  hyperparams.png        CV sigma_nmad across each model's grid (baselines_cv.csv, mlp_cv.csv)
  features.png           all 24 catalog features vs g, r, z only (HGB and ridge-poly, CV)
  scatter_<split>.png    predicted vs true z: best catalog, image (CNN) and hybrid model
  binned_<split>.png     sigma_nmad and outlier fraction vs z and vs r magnitude, same models
  results_<split>.md     main results table (from compare.csv or test/metrics.csv)
Calibration plots come from calibration.py.

--split cv (default) uses out-of-fold predictions; --split test uses runs/test/ written by
evaluate.py --final. Models without results yet (CNN, hybrid) are just left out.

Usage (from the repo root):  python src/figures.py  [--split test]
"""

import argparse
import ast
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import compare
from metrics import delta, outlier_frac, sigma_nmad

# first three slots of the validated categorical palette (colorblind-safe as a set)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 6, "legend.frameon": False, "font.size": 10, "axes.titlesize": 11,
})
ROLE = {"catalog": ("MLP (catalog)", BLUE), "image": ("CNN (images)", ORANGE),
        "hybrid": ("Hybrid (images + catalog)", AQUA)}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- CV grids

def errline(ax, x, g, label, color):
    ax.errorbar(x, g["sigma_nmad"], yerr=g["sigma_nmad_std"], fmt="o-", color=color,
                capsize=3, label=label)


def hyperparams(runs, out):
    res = pd.read_csv(runs / "baselines_cv.csv")
    res = res[res["features"] == "full"].copy()
    p = res["params"].map(ast.literal_eval)
    for k in ("degree", "alpha", "gamma", "k", "max_depth", "min_samples_leaf", "learning_rate",
              "max_leaf_nodes"):
        res[k] = p.map(lambda d: d.get(k))
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    ax = ax.ravel()

    r = res[res["model"] == "ridge_poly"]
    for c, (a, g) in zip(colors, r.groupby("alpha")):
        errline(ax[0], g["degree"], g.sort_values("degree"), f"α = {a:g}", c)
    ax[0].set(title="Ridge, polynomial features", xlabel="degree", xticks=[1, 2, 3])

    r = res[res["model"] == "ridge_rbf"]
    for c, (a, g) in zip(colors, r.groupby("alpha")):
        g = g.sort_values("gamma")
        errline(ax[1], g["gamma"], g, f"α = {a:g}", c)
    ax[1].set(title="Ridge, RBF features (Nyström, 1000)", xlabel="γ", xscale="log")

    g = res[res["model"] == "knn"].sort_values("k")
    errline(ax[2], g["k"], g, None, BLUE)
    ax[2].set(title="k-NN (distance-weighted)", xlabel="k", xscale="log")

    r = res[res["model"] == "rf"].copy()
    r["depth"] = r["max_depth"].fillna(40)  # None = unlimited, drawn at the right
    for c, (leaf, g) in zip(colors, r.groupby("min_samples_leaf")):
        g = g.sort_values("depth")
        errline(ax[3], g["depth"], g, f"min leaf = {int(leaf)}", c)
    ax[3].set(title="Random forest (100 trees)", xlabel="max depth", xticks=[10, 20, 40],
              xticklabels=["10", "20", "none"])

    r = res[res["model"] == "hgb"]
    for c, (lr, g) in zip(colors, r.groupby("learning_rate")):
        g = g.sort_values("max_leaf_nodes")
        errline(ax[4], g["max_leaf_nodes"], g, f"learning rate {lr:g}", c)
    ax[4].set(title="Histogram gradient boosting", xlabel="max leaf nodes", xscale="log")
    ax[4].set_xticks([15, 63, 255], ["15", "63", "255"])
    ax[4].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    m = pd.read_csv(runs / "mlp_cv.csv")
    m["label"] = [f"{h}, {w}×{l}, dropout {d:g}" for h, w, l, d in
                  zip(m["head"], m["hidden"], m["layers"], m["dropout"])]
    m = m.sort_values("sigma_nmad", ascending=False)
    ax[5].barh(m["label"], m["sigma_nmad"], xerr=m["sigma_nmad_std"], color=BLUE, height=0.5,
               capsize=3, error_kw={"ecolor": MUTED})
    lo = (m["sigma_nmad"] - 2 * m["sigma_nmad_std"]).min()
    ax[5].set(title="MLP (catalog features)", xlabel="CV σ_NMAD", xlim=(lo * 0.98, None))
    ax[5].grid(axis="y", visible=False)

    for a in ax[:5]:
        a.set_ylabel("CV σ_NMAD")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    fig.suptitle("Hyperparameters: 5-fold sky-grouped CV σ_NMAD (whiskers: std over folds)",
                 color=INK)
    save(fig, out / "hyperparams.png")


def features(runs, out):
    res = pd.read_csv(runs / "baselines_cv.csv")
    best = res.loc[res.groupby(["model", "features"])["sigma_nmad"].idxmin()]
    best = best[best["model"].isin(["hgb", "ridge_poly"])].set_index(["model", "features"])
    names = {"hgb": "Gradient boosting", "ridge_poly": "Ridge (poly)"}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(2)
    for j, (col, title, scale) in enumerate([("sigma_nmad", "σ_NMAD (lower is better)", 1),
                                             ("outlier", "outliers, % (lower is better)", 100),
                                             ("r2", "R² (higher is better)", 1)]):
        for i, (fs, c, lab) in enumerate([("full", BLUE, "all 24 catalog features"),
                                          ("grz", ORANGE, "g, r, z only")]):
            v = [best.loc[(m, fs), col] * scale for m in names]
            bars = ax[j].bar(x + (i - 0.5) * 0.36, v, 0.34, color=c, label=lab)
            ax[j].bar_label(bars, fmt="%.3f" if scale == 1 else "%.2f", fontsize=8, color=INK)
        ax[j].set(title=title, xticks=x, xticklabels=list(names.values()))
        ax[j].grid(axis="x", visible=False)
    for v, lab in [(0.68, "AstroCLIP MLP on g, r, z"), (0.77, "AstroCLIP ResNet-18")]:
        ax[2].hlines(v, -0.45, 1.3, color=MUTED, ls="--", lw=1)
        ax[2].text(1.36, v, lab, fontsize=7.5, color=MUTED, va="center", ha="left")
    ax[2].set(ylim=(0, 0.95), xlim=(-0.5, 2.55))
    ax[2].text(1.36, 0.635, "(their sample)", fontsize=7, color=MUTED, va="center", ha="left")
    ax[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Catalog features beyond g, r, z (W1, W2, fiber mags, shape, S/N) roughly halve the "
                 "scatter (CV, best config of each)", color=INK)
    save(fig, out / "features.png")


# ---------------------------------------------------------------- per-galaxy predictions

def load_preds(runs, data, split):
    if split == "cv":
        base, preds = compare.load(runs)
        preds.pop("median")
    else:
        p = pd.read_parquet(runs / "test" / "predictions.parquet").set_index("TARGETID")
        base = p[["z", "target_class"]]
        preds = {c[2:]: p[c].to_numpy() for c in p if c.startswith("z_")}
    cat = pd.read_parquet(data / "catalog.parquet", columns=["TARGETID", "mag_r"])
    base = base.join(cat.set_index("TARGETID"))
    return base, preds


def pick(base, preds):
    """Best model per role, by overall sigma_nmad."""
    z = base["z"].to_numpy()
    score = {k: sigma_nmad(delta(z, v)) for k, v in preds.items()}
    roles = {"catalog": [k for k in preds if not k.startswith(("cnn", "hybrid")) and "grz" not in k],
             "image": [k for k in preds if k.startswith("cnn")],
             "hybrid": [k for k in preds if k.startswith("hybrid")]}
    return {r: min(ks, key=score.get) for r, ks in roles.items() if ks}


def scatter(base, preds, chosen, out, split):
    z = base["z"].to_numpy()
    fig, ax = plt.subplots(1, len(chosen), figsize=(4.6 * len(chosen), 4.4), squeeze=False)
    for a, (role, name) in zip(ax[0], chosen.items()):
        zp = preds[name]
        hb = a.hexbin(z, zp, gridsize=120, extent=(0, 1.2, 0, 1.2), bins="log", mincnt=1,
                      cmap="Blues")
        t = np.linspace(0, 1.2, 50)
        a.plot(t, t, color=INK, lw=1)
        for s in (1, -1):
            a.plot(t, t + s * 0.15 * (1 + t), color=MUTED, lw=1, ls="--")
        d = delta(z, zp)
        a.text(0.04, 0.96, f"σ_NMAD {sigma_nmad(d):.4f}\noutliers {100 * outlier_frac(d):.2f}%",
               transform=a.transAxes, va="top", fontsize=9, color=INK)
        a.set(title=f"{ROLE[role][0]}\n({name})", xlabel="spectroscopic z", ylabel="predicted z",
              xlim=(0, 1.2), ylim=(0, 1.2), aspect="equal")
        a.grid(False)
    fig.colorbar(hb, ax=ax[0, -1], label="galaxies per cell", shrink=0.8)
    fig.suptitle(f"Predicted vs true z ({'CV out-of-fold' if split == 'cv' else 'test'})\n"
                 "dashed: outlier limit |Δ| = 0.15", color=INK, fontsize=10)
    save(fig, out / f"scatter_{split}.png")


def binned(base, preds, chosen, out, split, n_boot=100):
    z, mag = base["z"].to_numpy(), base["mag_r"].to_numpy()
    axes_def = [("z", z, np.r_[0, np.arange(0.05, 0.65, 0.05), 0.7, 0.8, np.inf], "spectroscopic z"),
                ("mag_r", mag, np.r_[-np.inf, np.arange(16, 20.01, 0.5), np.inf], "r magnitude")]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for col, (_, x, edges, xlabel) in enumerate(axes_def):
        b = np.digitize(x, edges[1:-1])
        bins = [i for i in range(len(edges) - 1) if (b == i).sum() >= 100]
        xm = [np.median(x[b == i]) for i in bins]
        if col == 0 and np.isinf(edges[-1]) and bins[-1] == len(edges) - 2:
            xm[-1] = 0.875  # pooled z > 0.8 bin, drawn at the right edge
        for role, name in chosen.items():
            d = delta(z, preds[name])
            for row, f in enumerate([sigma_nmad, lambda v: 100 * outlier_frac(v)]):
                val, lo, hi = [], [], []
                for i in bins:
                    di = d[b == i]
                    boot = [f(di[rng.integers(0, len(di), len(di))]) for _ in range(n_boot)]
                    val.append(f(di))
                    lo.append(np.percentile(boot, 2.5))
                    hi.append(np.percentile(boot, 97.5))
                val, lo, hi = map(np.array, (val, lo, hi))
                if row == 1:  # log axis: drop empty bins, floor the lower whisker
                    lo = np.maximum(lo, val * 0.1)
                ax[row, col].errorbar(xm, val, yerr=[val - lo, hi - val], fmt="o-", capsize=2,
                                      color=ROLE[role][1], label=ROLE[role][0])
        counts = [(b == i).sum() for i in bins]
        tw = ax[1, col].twinx()  # galaxy counts, as light context bars on their own axis
        tw.bar(xm, counts, width=np.diff(xm).min() * 0.6 if len(xm) > 1 else 0.1, color="#000000",
               alpha=0.06, zorder=0)
        tw.set_yticks([])
        tw.spines[:].set_visible(False)
        tw.grid(False)
        ax[0, col].set(ylabel="σ_NMAD")
        ax[1, col].set(ylabel="outliers, % (log scale)", xlabel=xlabel, yscale="log")
        if col == 0:
            for a in ax[:, 0]:
                a.set_xticks([0, 0.2, 0.4, 0.6, 0.875], ["0", "0.2", "0.4", "0.6", "> 0.8"])
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"Scatter and outliers by redshift and brightness "
                 f"({'CV out-of-fold' if split == 'cv' else 'test'}; whiskers: bootstrap 95%; "
                 "grey bars: galaxies per bin)", color=INK)
    save(fig, out / f"binned_{split}.png")


def results_table(runs, out, split):
    path = runs / ("compare.csv" if split == "cv" else "test/metrics.csv")
    if not path.exists():
        print(f"no {path}; run {'compare.py' if split == 'cv' else 'evaluate.py --final'} first")
        return
    t = pd.read_csv(path)
    t = t[(t["group"].isin(["all", "BGS", "LRG (any)"])) & (t["model"] != "median")]
    order = t[t["group"] == "all"].sort_values("sigma_nmad")["model"].tolist()
    fmt = lambda r, k, s=1, d=4: (f"{s * r[k]:.{d}f} [{s * r[k + '_lo']:.{d}f}, {s * r[k + '_hi']:.{d}f}]")
    lines = [f"Results ({'5-fold CV, out-of-fold' if split == 'cv' else 'held-out test set'}), "
             "95% bootstrap intervals.", ""]
    for g in ["all", "BGS", "LRG (any)"]:
        sub = t[t["group"] == g].set_index("model").loc[order]
        lines += [f"**{g}** (n = {int(sub['n'].iloc[0]):,})", "",
                  "| Model | σ_NMAD | Outliers (%) | Bias | R² |", "| --- | --- | --- | --- | --- |"]
        for m, r in sub.iterrows():
            lines.append(f"| {m} | {fmt(r, 'sigma_nmad')} | {fmt(r, 'outlier', 100, 2)} | "
                         f"{r['bias']:+.4f} | {fmt(r, 'r2', d=3)} |")
        lines.append("")
    (out / f"results_{split}.md").write_text("\n".join(lines))
    print("wrote", out / f"results_{split}.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", choices=["cv", "test"], default="cv")
    args = ap.parse_args()
    runs, data = Path(args.runs), Path(args.data)
    out = runs / "figures"
    out.mkdir(exist_ok=True)

    hyperparams(runs, out)
    features(runs, out)
    base, preds = load_preds(runs, data, args.split)
    chosen = pick(base, preds)
    print("models:", chosen)
    scatter(base, preds, chosen, out, args.split)
    binned(base, preds, chosen, out, args.split)
    results_table(runs, out, args.split)


if __name__ == "__main__":
    main()
