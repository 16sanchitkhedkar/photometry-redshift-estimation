"""PyTorch MLP on the catalog features, 5-fold sky-grouped CV (test split untouched).

Same 24 features, folds and metrics as baselines.py. Target is log(1 + z), so errors there
approximate delta = (z_pred - z) / (1 + z). Two heads:
  point  one output, Huber loss
  gauss  mean and log-variance, Gaussian NLL; also reports interval coverage (calibration)

Early stopping uses 10% of each training fold's sky patches; the CV validation fold is only
scored. Data lives in memory as tensors and is batched by hand (no DataLoader workers).

Safety: checkpoint after every epoch (runs/mlp/<run>/fold<k>.pt), --resume picks up where a
run stopped, progress is printed every --log-every epochs, and --quick N tests on a subset.

Outputs (runs/, git-ignored):
  mlp/<run>/fold<k>.pt   checkpoints        mlp/<run>/oof.parquet   out-of-fold predictions
  mlp_cv.csv             one row per run: mean/std CV metrics (+ coverage for gauss)

Usage (from the repo root):
  python src/mlp.py --quick 20000 --epochs 5 --out runs/quick       # smoke test
  nohup python src/mlp.py --head gauss > runs/mlp_gauss_log.txt 2>&1 &
  python src/mlp.py --head gauss --resume                            # continue a stopped run
"""

import argparse
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from baselines import FEATURE_SETS, load
from metrics import point_metrics, pretty, report


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # macOS reports bytes


class MLP(nn.Module):
    def __init__(self, n_in, hidden, layers, dropout, head):
        super().__init__()
        blocks, d = [], n_in
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(dropout)]
            d = hidden
        self.body = nn.Sequential(*blocks)
        self.out = nn.Linear(d, 2 if head == "gauss" else 1)
        self.head = head

    def forward(self, x):
        o = self.out(self.body(x))
        if self.head == "gauss":
            return o[:, 0], o[:, 1].clamp(-14, 4)  # mean, log-variance
        return o[:, 0], None


def loss_fn(mu, logvar, y, head):
    if head == "gauss":
        return 0.5 * (logvar + (y - mu) ** 2 / logvar.exp()).mean()
    return nn.functional.huber_loss(mu, y, delta=0.05)  # 0.05 in log(1+z) ~ |delta| of 0.05


@torch.no_grad()
def predict(model, X, batch=8192):
    model.eval()
    mus, lvs = [], []
    for i in range(0, len(X), batch):
        mu, lv = model(X[i:i + batch])
        mus.append(mu)
        lvs.append(lv if lv is not None else torch.zeros_like(mu))
    return torch.cat(mus).cpu().numpy(), torch.cat(lvs).cpu().numpy()


def train_fold(args, X, y, patch, tr_idx, ckpt, device, log):
    """Train on tr_idx (minus 10% of its patches for early stopping). Returns the model."""
    rng = np.random.default_rng(args.seed)
    patches = np.unique(patch[tr_idx])
    es_patches = rng.choice(patches, max(1, len(patches) // 10), replace=False)
    es_mask = np.isin(patch[tr_idx], es_patches)
    fit_idx, es_idx = tr_idx[~es_mask], tr_idx[es_mask]

    mean, std = X[fit_idx].mean(0), X[fit_idx].std(0) + 1e-6
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    Xf, yf = to_t((X[fit_idx] - mean) / std), to_t(y[fit_idx])
    Xe, ye = to_t((X[es_idx] - mean) / std), y[es_idx]

    torch.manual_seed(args.seed)
    model = MLP(X.shape[1], args.hidden, args.layers, args.dropout, args.head).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    state = {"epoch": 0, "best": np.inf, "best_state": None, "bad": 0, "history": []}

    if args.resume and ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        state = c["state"]
        log(f"  resumed at epoch {state['epoch']}")

    g = torch.Generator(device="cpu").manual_seed(args.seed + state["epoch"])
    while state["epoch"] < args.epochs and state["bad"] < args.patience:
        model.train()
        perm = torch.randperm(len(Xf), generator=g).to(device)
        total = 0.0
        for i in range(0, len(Xf), args.batch):
            b = perm[i:i + args.batch]
            mu, lv = model(Xf[b])
            loss = loss_fn(mu, lv, yf[b], args.head)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)

        mu_e, _ = predict(model, Xe)
        es_score = point_metrics(np.expm1(ye), np.expm1(mu_e))["sigma_nmad"]
        state["epoch"] += 1
        state["history"].append((total / len(Xf), es_score))
        if es_score < state["best"]:
            state["best"], state["bad"] = es_score, 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state,
                    "mean": mean, "std": std}, ckpt)  # checkpoint every epoch
        if state["epoch"] % args.log_every == 0:
            log(f"  epoch {state['epoch']:3d}  train loss {total / len(Xf):.5f}  "
                f"early-stop sigma_nmad {es_score:.4f}  (best {state['best']:.4f})  "
                f"peak {peak_mb():.0f} MB")

    model.load_state_dict(state["best_state"])
    log(f"  stopped after {state['epoch']} epochs, best early-stop sigma_nmad {state['best']:.4f}")
    return model, mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", choices=["point", "gauss"], default="point")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu or mps")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--quick", type=int, help="use a random subset of N galaxies")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(4)  # leave cores for the rest of the machine
    run = (f"{args.head}_h{args.hidden}x{args.layers}_do{args.dropout}_lr{args.lr}"
           f"_wd{args.wd}_b{args.batch}")
    run_dir = Path(args.out) / "mlp" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)

    df = load(args.quick)
    X = df[FEATURE_SETS["full"]].to_numpy(np.float32)
    y = np.log1p(df["Z"].to_numpy()).astype(np.float32)
    folds, patch = df["fold"].to_numpy(), df["patch"].to_numpy()
    log(f"{run}: {len(df):,} galaxies, device {args.device}")

    t_start = time.time()
    oof_mu, oof_lv = np.empty(len(df)), np.empty(len(df))
    per_fold = []
    for k in np.unique(folds):
        t0 = time.time()
        log(f"fold {k}")
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        model, mean, std = train_fold(args, X, y, patch, tr, run_dir / f"fold{k}.pt",
                                      args.device, log)
        Xv = torch.as_tensor((X[va] - mean) / std, dtype=torch.float32, device=args.device)
        oof_mu[va], oof_lv[va] = predict(model, Xv)
        m = point_metrics(df["Z"].to_numpy()[va], np.expm1(oof_mu[va]))
        if args.head == "gauss":  # coverage of the 1- and 2-sigma intervals in log(1+z)
            r = np.abs(y[va] - oof_mu[va]) / np.exp(0.5 * oof_lv[va])
            m["cov68"], m["cov95"] = np.mean(r < 1), np.mean(r < 1.96)
        per_fold.append(m)
        log(f"  fold {k}: sigma_nmad {m['sigma_nmad']:.4f}  outlier {m['outlier']:.4f}  "
            f"r2 {m['r2']:.4f}  ({time.time() - t0:.0f}s)")

    z_pred = np.expm1(oof_mu)
    oof = pd.DataFrame({"TARGETID": df["TARGETID"], "fold": folds, "z": df["Z"],
                        "z_pred": z_pred, "target_class": df["target_class"]})
    if args.head == "gauss":
        oof["sigma_log1pz"] = np.exp(0.5 * oof_lv)
    oof.to_parquet(run_dir / "oof.parquet")

    pf = pd.DataFrame(per_fold)
    row = {"run": run, **vars(args), "seconds": round(time.time() - t_start),
           "peak_mb": round(peak_mb())}
    row.update(pf.mean().to_dict())
    row.update({f"{k}_std": v for k, v in pf.std().to_dict().items()})
    csv = Path(args.out) / "mlp_cv.csv"
    rows = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    rows = rows[rows["run"] != run] if len(rows) else rows
    pd.concat([rows, pd.DataFrame([row])]).to_csv(csv, index=False)

    log(f"\n{run} (out-of-fold, all folds pooled):")
    log(pretty(report(df["Z"], z_pred, groups=df["target_class"], n_boot=200)))
    if args.head == "gauss":
        log(f"coverage: 68% interval {pf['cov68'].mean():.3f}, 95% interval {pf['cov95'].mean():.3f}")
    log(f"\ntotal {time.time() - t_start:.0f}s, peak memory {peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
