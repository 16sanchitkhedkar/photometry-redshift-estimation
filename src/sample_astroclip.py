"""Stream a small random sample of the AstroCLIP dataset and summarize it.

Reads parquet shards straight from Hugging Face (no full download), keeps only
image / redshift / targetid (the spectrum is skipped), and saves:
  data/sample.npz           images (N, 3, 152, 152) float32, redshift, targetid
  data/sample_images.png    a grid of example galaxies

Usage: python src/sample_astroclip.py [--n 1000] [--shards 4] [--seed 0]
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

REPO = "mhsotoudeh/astroclip"  # full 197,976-galaxy set; EiffL/AstroCLIP is a 147k subset
COLUMNS = ["image", "redshift", "targetid"]
OUT = Path("data")


def read_sample(n, n_shards, seed):
    files = sorted(
        f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")
    )
    print(f"{len(files)} parquet shards in {REPO}")
    rng = random.Random(seed)
    shards = rng.sample(files, n_shards)
    per_shard = -(-n // n_shards)  # ceil

    fs = HfFileSystem()
    images, z, tid = [], [], []
    for path in shards:
        pf = pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}"))
        n_groups = pf.metadata.num_row_groups
        start, got = rng.randrange(n_groups), 0
        # row groups vary in size, so read consecutive ones until this shard's quota is met
        for k in range(n_groups):
            if got >= per_shard:
                break
            table = pf.read_row_group((start + k) % n_groups, columns=COLUMNS)
            table = table.slice(0, per_shard - got)
            got += table.num_rows
            images.append(np.asarray(table.column("image").to_pylist(), dtype=np.float32))
            z.append(table.column("redshift").to_numpy())
            tid.append(table.column("targetid").to_numpy())
        print(f"  {path.split('/')[-1][:20]}  {got} rows from {n_groups} row groups")

    images = np.concatenate(images)[:n]  # (N, 152, 152, 3)
    images = images.transpose(0, 3, 1, 2)  # -> (N, 3, 152, 152), bands g, r, z
    return images, np.concatenate(z)[:n], np.concatenate(tid)[:n]


def summarize(images, z, tid):
    print(f"\nimages {images.shape} {images.dtype}")
    print(f"  non-finite pixels: {int((~np.isfinite(images)).sum())}")
    for b, name in enumerate("grz"):
        band = images[:, b]
        p = np.nanpercentile(band, [0.1, 50, 99.9])
        print(f"  {name}: min {band.min():.3g}  p0.1 {p[0]:.3g}  median {p[1]:.3g}  "
              f"p99.9 {p[2]:.3g}  max {band.max():.3g}")

    print(f"\nredshift: min {z.min():.4f}  median {np.median(z):.4f}  max {z.max():.4f}")
    print(f"  z < 0.002 (stars?): {int((z < 0.002).sum())}")
    edges = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 10]
    counts, _ = np.histogram(z, bins=edges)
    for lo, hi, c in zip(edges[:-1], edges[1:], counts):
        print(f"  [{lo:.1f}, {hi:.1f}): {c}")

    print(f"\ntargetid: {len(np.unique(tid))} unique of {len(tid)}, e.g. {tid[:3].tolist()}")


def save(images, z, tid):
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "sample.npz", images=images, redshift=z, targetid=tid)

    import matplotlib.pyplot as plt

    order = np.argsort(z)
    pick = order[np.linspace(0, len(z) - 1, 16).astype(int)]  # spread across redshift
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, i in zip(axes.flat, pick):
        rgb = images[i, ::-1].transpose(1, 2, 0)  # z, r, g -> R, G, B
        lo, hi = np.percentile(rgb, [1, 99.5])
        ax.imshow(np.clip((rgb - lo) / (hi - lo + 1e-12), 0, 1), origin="lower")
        ax.set_title(f"z = {z[i]:.3f}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "sample_images.png", dpi=120)
    print(f"\nsaved {OUT / 'sample.npz'} and {OUT / 'sample_images.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    images, z, tid = read_sample(args.n, args.shards, args.seed)
    summarize(images, z, tid)
    save(images, z, tid)


if __name__ == "__main__":
    main()
