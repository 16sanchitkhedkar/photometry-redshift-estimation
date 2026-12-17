"""Final evaluation on the held-out test split (issue #119). Run with --final ONCE, at the end.

Every model's test prediction is the mean of its 5 CV fold models (the same fits that produced
its out-of-fold predictions), so all models are treated alike:
  classical  best CV config per model (runs/baselines_cv.csv), refit on each fold's training part;
             also HGB on g, r, z only
  MLP        best point run and best gauss run in runs/mlp_cv.csv, from their fold checkpoints
  CNN        every complete run under runs/**/cnn/<run>/ (e.g. unzipped Kaggle output), from
             the 5 fold checkpoints (best epoch)
Gauss heads combine as a mixture: variance = mean of the fold variances + variance of the means.

Without --final nothing from the test split is read. Each fold model instead re-predicts its own
CV validation fold, which must match the saved out-of-fold predictions: a check that the models
are rebuilt correctly (CNNs on --check-n galaxies per fold, as CPU inference is slow).

With --final: runs/test/predictions.parquet (one z_<model> column per model, sigma_<model> for
gauss heads) and runs/test/metrics.csv, and the comparison table is printed as in compare.py.
Per-model test predictions are cached in runs/test/, so a rerun only does what is missing.

Usage (from the repo root):
  python src/evaluate.py                    # check only, no test data touched (~10-15 min)
  nohup python src/evaluate.py --final > runs/test_log.txt 2>&1 &
"""

import argparse
import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import baselines
import cnn
import mlp
from baselines import FEATURE_SETS
from compare import compare, show
from metrics import point_metrics

FOLDS = range(5)


# ---------------------------------------------------------------- which models

def find_models(runs):
    specs = []
    res = pd.read_csv(runs / "baselines_cv.csv")
    for (name, fs), g in res.groupby(["model", "features"]):
        if fs == "grz" and name != "hgb":
            continue
        best = g.loc[g["sigma_nmad"].idxmin()]
        specs.append({"kind": "sk", "name": name if fs == "full" else f"{name}_grz", "model": name,
                      "features": fs, "params": ast.literal_eval(best["params"]),
                      "oof": runs / f"oof_{name}.parquet" if fs == "full" else None})

    res = pd.read_csv(runs / "mlp_cv.csv")
    for head, g in res.groupby("head"):
        best = g.loc[g["sigma_nmad"].idxmin()]
        d = runs / "mlp" / best["run"]
        specs.append({"kind": "mlp", "name": "mlp" if head == "point" else "mlp_gauss", "dir": d,
                      "row": best, "oof": d / "oof.parquet"})

    for d in sorted(runs.glob("**/cnn/*/")):
        if "quick" in d.parts or not all((d / f"fold{k}.pt").exists() for k in FOLDS):
            continue
        a = torch.load(d / "fold0.pt", map_location="cpu", weights_only=False)["args"]
        name = ("hybrid" if a["hybrid"] else "cnn") + ("_gauss" if a["head"] == "gauss" else "")
        specs.append({"kind": "cnn", "name": name, "dir": d, "oof": d / "oof.parquet"})
    return specs


# ---------------------------------------------------------------- fold models

def read_images(data, rows):
    mm = np.load(Path(data) / "images64.npy", mmap_mode="r")
    out = np.empty((len(rows), 3, 64, 64), np.float16)
    order = np.argsort(rows)
    for i in range(0, len(rows), 8192):
        o = order[i:i + 8192]
        out[o] = mm[rows[o]]
    return torch.from_numpy(out)


def fold_models(spec, cv, data):
    """Yield (k, predict) where predict(df) -> (mu, logvar or None) in log(1 + z)."""
    if spec["kind"] == "sk":
        build = baselines.models()[spec["model"]][0]
        cols = FEATURE_SETS[spec["features"]]
        y = np.log1p(cv["Z"].to_numpy())
        for k in FOLDS:
            tr = (cv["fold"] != k).to_numpy()
            est = build(**spec["params"]).fit(cv.loc[tr, cols].to_numpy(np.float32), y[tr])
            yield k, lambda df, est=est: (est.predict(df[cols].to_numpy(np.float32)), None)
            del est

    elif spec["kind"] == "mlp":
        r = spec["row"]
        for k in FOLDS:
            c = torch.load(spec["dir"] / f"fold{k}.pt", map_location="cpu", weights_only=False)
            model = mlp.MLP(len(FEATURE_SETS["full"]), int(r["hidden"]), int(r["layers"]),
                            float(r["dropout"]), r["head"])
            model.load_state_dict(c["state"]["best_state"])

            def predict(df, model=model, c=c):
                X = (df[FEATURE_SETS["full"]].to_numpy(np.float32) - c["mean"]) / c["std"]
                mu, lv = mlp.predict(model, torch.as_tensor(X, dtype=torch.float32))
                return mu, lv if r["head"] == "gauss" else None
            yield k, predict

    else:  # cnn / hybrid
        for k in FOLDS:
            c = torch.load(spec["dir"] / f"fold{k}.pt", map_location="cpu", weights_only=False)
            a = c["args"]
            if a["hybrid"] and c.get("cat_stats") is None:
                raise SystemExit(f"{spec['dir']}: hybrid checkpoint has no cat_stats (rerun with current cnn.py)")
            model = cnn.CNN(a["width"], a["head"], len(FEATURE_SETS["full"]) if a["hybrid"] else 0)
            model.load_state_dict(c["state"]["best_state"])
            stats = tuple(s.float().cpu() for s in c["stats"])

            def predict(df, model=model, a=a, c=c, stats=stats):
                imgs = read_images(data, df["row"].to_numpy())
                cat = None
                if a["hybrid"]:
                    m, s = c["cat_stats"]
                    cat = torch.as_tensor((df[FEATURE_SETS["full"]].to_numpy(np.float32) - m) / s)
                mu, lv = cnn.predict(model, imgs, cat, np.arange(len(df)), stats,
                                     torch.device("cpu"), batch=256)
                return mu, lv if a["head"] == "gauss" else None
            yield k, predict


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--only", nargs="*", help="model names to run (default: all found)")
    ap.add_argument("--check-n", type=int, default=1000, help="CNN check: galaxies per fold")
    ap.add_argument("--final", action="store_true", help="predict and score the TEST split")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    torch.set_num_threads(4)
    runs = Path(args.runs)
    out = runs / "test"
    out.mkdir(exist_ok=True)

    baselines.DATA = Path(args.data)
    cv = baselines.load()
    te = baselines.load(test=True) if args.final else None
    specs = [s for s in find_models(runs) if not args.only or s["name"] in args.only]
    print(f"models: {[s['name'] for s in specs]}")
    print(f"{'FINAL: test split, ' + format(len(te), ',') + ' galaxies' if args.final else 'check only (no test data)'}\n",
          flush=True)

    rng = np.random.default_rng(0)
    for spec in specs:
        cache = out / f"{spec['name']}.npz"
        if args.final and cache.exists():
            print(f"{spec['name']}: cached test predictions, skipping", flush=True)
            continue
        t0 = time.time()
        oof = pd.read_parquet(spec["oof"]).set_index("TARGETID")["z_pred"] if spec["oof"] else None
        mus, lvs = [], []
        for k, predict in fold_models(spec, cv, args.data):
            va = cv[cv["fold"] == k]
            if spec["kind"] == "cnn":
                va = va.iloc[np.sort(rng.choice(len(va), min(args.check_n, len(va)), replace=False))]
            if oof is not None:
                mu, _ = predict(va)
                diff = np.abs(np.expm1(mu) - oof.loc[va["TARGETID"]].to_numpy())
                print(f"  {spec['name']} fold {k}: re-predicted {len(va):,} CV galaxies, "
                      f"max |z - oof| = {diff.max():.2e}, median {np.median(diff):.2e}", flush=True)
            if args.final:
                mu, lv = predict(te)
                mus.append(mu)
                lvs.append(lv)
        if args.final:
            mus = np.array(mus)
            save = {"z_pred": np.expm1(mus.mean(0))}
            if lvs[0] is not None:  # mixture of the fold Gaussians, in log(1 + z)
                save["sigma_log1pz"] = np.sqrt(np.exp(np.array(lvs)).mean(0) + mus.var(0))
            np.savez(cache, targetid=te["TARGETID"].to_numpy(), **save)
        print(f"{spec['name']}: done in {time.time() - t0:.0f}s\n", flush=True)

    if not args.final:
        print("check finished; run with --final once, for the report")
        return

    # gather cached predictions and score
    pred = pd.DataFrame({"TARGETID": te["TARGETID"], "z": te["Z"], "target_class": te["target_class"],
                         "is_lrg": te["is_lrg"].astype(bool)})
    preds = {}
    for spec in specs:
        c = np.load(out / f"{spec['name']}.npz")
        assert (c["targetid"] == pred["TARGETID"].to_numpy()).all()
        pred[f"z_{spec['name']}"] = preds[spec["name"]] = c["z_pred"]
        if "sigma_log1pz" in c:
            pred[f"sigma_{spec['name']}"] = c["sigma_log1pz"]
    pred.to_parquet(out / "predictions.parquet")

    z = pred["z"].to_numpy()
    ref = min(preds, key=lambda k: point_metrics(z, preds[k])["sigma_nmad"])
    groups = {"all": np.ones(len(z), bool)}
    groups.update({g: (pred["target_class"] == g).to_numpy() for g in sorted(pred["target_class"].unique())})
    groups["LRG (any)"] = pred["is_lrg"].to_numpy()
    tables = []
    for g, m in groups.items():
        t = pd.DataFrame(compare(z[m], {k: v[m] for k, v in preds.items()}, ref, args.n_boot,
                                 np.random.default_rng(0)))
        t.insert(1, "group", g)
        tables.append(t)
        if g == "all":
            order = t.sort_values("sigma_nmad")["model"].tolist()
        print(f"== TEST {g}: n = {m.sum():,}")
        print(show(t.set_index("model").loc[order].reset_index(), ref) + "\n")
    pd.concat(tables).to_csv(out / "metrics.csv", index=False)
    print(f"wrote {out}/predictions.parquet and {out}/metrics.csv")


if __name__ == "__main__":
    main()
