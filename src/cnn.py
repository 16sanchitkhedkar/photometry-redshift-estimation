"""ResNet-style CNN on the 64x64 g,r,z crops, 5-fold sky-grouped CV (test split untouched).

--hybrid also feeds the 24 catalog features (issue #117); otherwise images only (#116).
Same folds, target (log(1 + z)), heads and early stopping as mlp.py:
  point  one output, Huber loss
  gauss  mean and log-variance, Gaussian NLL; also reports interval coverage

Images: per band, arcsinh(x / noise) and then standardize, with statistics from the training
fold. Augmentation: random 90-degree rotations and flips (all 8), nothing else.
The whole CV image set is held in GPU memory (about 4 GB as float16), so there is no DataLoader.

Safety: checkpoint after every epoch (<out>/cnn/<run>/fold<k>.pt, which also keeps the best
weights), --resume continues a stopped run, --folds runs only some folds (e.g. one per Kaggle
session), and --quick N tests on a subset. Everything is also logged to <run>/log.txt.

Outputs (<out>/cnn/<run>/):
  fold<k>.pt  checkpoint   oof_fold<k>.parquet  out-of-fold predictions of fold k
  oof.parquet all folds, written once every fold is done (plus a row in <out>/cnn_cv.csv)

Usage (from the repo root):
  python src/cnn.py --quick 2000 --epochs 2 --out runs/quick            # smoke test, CPU
  python src/cnn.py --data /kaggle/input/photoz --out /kaggle/working --folds 0   # Kaggle
"""

import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import baselines
from baselines import FEATURE_SETS
from metrics import point_metrics, pretty, report


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10  # macOS reports bytes, Linux KB


# ---------------------------------------------------------------- model

class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = (nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)))

    def forward(self, x):
        return torch.relu(self.conv(x) + self.skip(x))


class CNN(nn.Module):
    """ResNet-18-like (2 blocks per stage), 64x64 -> 8x8, global pooling, MLP head."""

    def __init__(self, width, head, n_cat=0):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        self.stem = nn.Sequential(nn.Conv2d(3, w[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(w[0]), nn.ReLU())
        layers, c = [], w[0]
        for i, c_out in enumerate(w):
            layers += [Block(c, c_out, 1 if i == 0 else 2), Block(c_out, c_out, 1)]
            c = c_out
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.cat = (nn.Sequential(nn.Linear(n_cat, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
                    if n_cat else None)
        d = c + (128 if n_cat else 0)
        self.out = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, 2 if head == "gauss" else 1))
        self.head = head

    def forward(self, img, cat=None):
        h = self.body(self.stem(img))
        if self.cat is not None:
            h = torch.cat([h, self.cat(cat)], 1)
        o = self.out(h)
        if self.head == "gauss":
            return o[:, 0], o[:, 1].clamp(-14, 4)
        return o[:, 0], None


def loss_fn(mu, logvar, y, head):
    if head == "gauss":
        return 0.5 * (logvar + (y - mu) ** 2 / logvar.exp()).mean()
    return nn.functional.huber_loss(mu, y, delta=0.05)


def augment(x):
    """Random element of the 8 rotations/flips of a square image, per sample."""
    n = len(x)
    m = lambda: torch.rand(n, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(m(), x.transpose(-1, -2), x)
    x = torch.where(m(), x.flip(-1), x)
    return torch.where(m(), x.flip(-2), x)


# ---------------------------------------------------------------- data

def image_stats(imgs, idx, rng):
    """Per-band noise scale (MAD) and arcsinh mean/std, from a sample of training images."""
    s = imgs[np.sort(rng.choice(idx, min(5000, len(idx)), replace=False))].float()
    x = s.permute(1, 0, 2, 3).reshape(3, -1)
    med = x.median(1).values
    noise = 1.4826 * (x - med[:, None]).abs().median(1).values
    a = torch.asinh(x / noise[:, None])
    return noise, a.mean(1), a.std(1)


def prep(batch, stats):
    noise, mean, std = stats
    x = torch.asinh(batch.float() / noise[None, :, None, None])
    return (x - mean[None, :, None, None]) / std[None, :, None, None]


@torch.no_grad()
def predict(model, imgs, cat, idx, stats, device, batch=1024):
    model.eval()
    mus, lvs = [], []
    for i in range(0, len(idx), batch):
        b = torch.as_tensor(idx[i:i + batch], device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            mu, lv = model(prep(imgs[b], stats), cat[b] if cat is not None else None)
        mus.append(mu.float())
        lvs.append(lv.float() if lv is not None else torch.zeros_like(mu, dtype=torch.float32))
    return torch.cat(mus).cpu().numpy(), torch.cat(lvs).cpu().numpy()


# ---------------------------------------------------------------- training

def train_fold(args, imgs, X, y, patch, tr_idx, ckpt, device, log):
    rng = np.random.default_rng(args.seed)
    patches = np.unique(patch[tr_idx])
    es_patches = rng.choice(patches, max(1, len(patches) // 10), replace=False)
    es_mask = np.isin(patch[tr_idx], es_patches)
    fit_idx, es_idx = tr_idx[~es_mask], tr_idx[es_mask]

    stats = image_stats(imgs, fit_idx, rng)
    cat, cat_stats = None, None
    if args.hybrid:
        cat_stats = (X[fit_idx].mean(0), X[fit_idx].std(0) + 1e-6)
        cat = torch.as_tensor((X - cat_stats[0]) / cat_stats[1], dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, device=device)

    torch.manual_seed(args.seed)
    model = CNN(args.width, args.head, X.shape[1] if args.hybrid else 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(fit_idx) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    state = {"epoch": 0, "best": np.inf, "best_state": None, "bad": 0, "history": []}

    if args.resume and ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        state = c["state"]
        log(f"  resumed at epoch {state['epoch']}")

    fit_t = torch.as_tensor(fit_idx, device=device)
    g = torch.Generator(device="cpu")
    while state["epoch"] < args.epochs and state["bad"] < args.patience:
        t0 = time.time()
        g.manual_seed(args.seed + state["epoch"])
        model.train()
        perm = fit_t[torch.randperm(len(fit_t), generator=g).to(device)]
        total = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                mu, lv = model(augment(prep(imgs[b], stats)), cat[b] if cat is not None else None)
            loss = loss_fn(mu.float(), lv.float() if lv is not None else None, yt[b], args.head)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(b)

        mu_e, _ = predict(model, imgs, cat, es_idx, stats, device)
        es_score = point_metrics(np.expm1(y[es_idx]), np.expm1(mu_e))["sigma_nmad"]
        state["epoch"] += 1
        state["history"].append((total / len(perm), es_score))
        if es_score < state["best"]:
            state["best"], state["bad"] = es_score, 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state, "stats": stats,
                    "cat_stats": cat_stats,
                    "args": vars(args)}, ckpt)
        if state["epoch"] % args.log_every == 0:
            gpu = (f", gpu {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
                   if device.type == "cuda" else "")
            log(f"  epoch {state['epoch']:3d}  loss {total / len(perm):.5f}  early-stop "
                f"sigma_nmad {es_score:.4f} (best {state['best']:.4f})  {time.time() - t0:.0f}s  "
                f"ram {peak_mb():.0f} MB{gpu}")

    model.load_state_dict(state["best_state"])
    log(f"  stopped after {state['epoch']} epochs, best early-stop sigma_nmad {state['best']:.4f}")
    return model, stats, cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder with images64.npy, splits/catalog.parquet")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--hybrid", action="store_true", help="also use the 24 catalog features")
    ap.add_argument("--head", choices=["point", "gauss"], default="point")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, nargs="*", help="which folds to run (default: all)")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--quick", type=int, help="use a random subset of N galaxies")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    run = (f"{'hybrid' if args.hybrid else 'cnn'}_{args.head}_w{args.width}_lr{args.lr}"
           f"_b{args.batch}_e{args.epochs}")
    run_dir = Path(args.out) / "cnn" / run
    run_dir.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s, flush=True)
        with open(run_dir / "log.txt", "a") as f:
            f.write(s + "\n")

    baselines.DATA = Path(args.data)
    df = baselines.load(args.quick)  # CV galaxies only, test excluded
    X = df[FEATURE_SETS["full"]].to_numpy(np.float32)
    y = np.log1p(df["Z"].to_numpy()).astype(np.float32)
    folds, patch = df["fold"].to_numpy(), df["patch"].to_numpy()

    t = time.time()
    rows = df["row"].to_numpy()
    order = np.argsort(rows)  # read the memmap in file order
    mm = np.load(Path(args.data) / "images64.npy", mmap_mode="r")
    imgs = np.empty((len(rows), 3, 64, 64), np.float16)
    for i in range(0, len(rows), 8192):
        o = order[i:i + 8192]
        imgs[o] = mm[rows[o]]
    imgs = torch.from_numpy(imgs).to(device)
    log(f"{run}: {len(df):,} galaxies, device {device}, images loaded in {time.time() - t:.0f}s")

    todo = args.folds if args.folds else sorted(np.unique(folds))
    for k in todo:
        t0 = time.time()
        log(f"fold {k}")
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        model, stats, cat = train_fold(args, imgs, X, y, patch, tr, run_dir / f"fold{k}.pt", device, log)
        mu, lv = predict(model, imgs, cat, va, stats, device)
        oof = pd.DataFrame({"TARGETID": df["TARGETID"].to_numpy()[va], "fold": k,
                            "z": df["Z"].to_numpy()[va], "z_pred": np.expm1(mu),
                            "target_class": df["target_class"].to_numpy()[va]})
        if args.head == "gauss":
            oof["sigma_log1pz"] = np.exp(0.5 * lv)
        oof.to_parquet(run_dir / f"oof_fold{k}.parquet")
        m = point_metrics(oof["z"], oof["z_pred"])
        log(f"  fold {k}: sigma_nmad {m['sigma_nmad']:.4f}  outlier {m['outlier']:.4f}  "
            f"r2 {m['r2']:.4f}  ({time.time() - t0:.0f}s)")
        del model, cat
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # once every fold has predictions (possibly from several sessions), pool them
    parts = [run_dir / f"oof_fold{k}.parquet" for k in sorted(np.unique(folds))]
    if not all(p.exists() for p in parts):
        log(f"\nfolds done so far: {[p.stem for p in parts if p.exists()]}")
        return
    oof = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    oof.to_parquet(run_dir / "oof.parquet")
    per_fold = []
    for k, g in oof.groupby("fold"):
        m = point_metrics(g["z"], g["z_pred"])
        if args.head == "gauss":
            r = np.abs(np.log1p(g["z"]) - np.log1p(g["z_pred"])) / g["sigma_log1pz"]
            m["cov68"], m["cov95"] = np.mean(r < 1), np.mean(r < 1.96)
        per_fold.append(m)
    pf = pd.DataFrame(per_fold)
    row = {"run": run, **{k: v for k, v in vars(args).items() if k != "folds"}}
    row.update(pf.mean().to_dict())
    row.update({f"{k}_std": v for k, v in pf.std().to_dict().items()})
    csv = Path(args.out) / "cnn_cv.csv"
    prev = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    prev = prev[prev["run"] != run] if len(prev) else prev
    pd.concat([prev, pd.DataFrame([row])]).to_csv(csv, index=False)

    log(f"\n{run} (out-of-fold, all folds pooled):")
    log(pretty(report(oof["z"], oof["z_pred"], groups=oof["target_class"], n_boot=200)))
    if args.head == "gauss":
        log(f"coverage: 68% {pf['cov68'].mean():.3f}, 95% {pf['cov95'].mean():.3f}")


if __name__ == "__main__":
    main()
