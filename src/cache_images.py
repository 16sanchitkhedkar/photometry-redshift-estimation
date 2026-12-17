"""Download all AstroCLIP cutouts once, center-crop to 64x64, and store them as float16.

Streams the Hugging Face parquet shards one row group at a time, reading only the `image`
and `targetid` columns. Only galaxies in data/splits.parquet (the 190,555 that pass the
catalog cuts) are kept. Peak memory is ~2 GB (flat), and nothing but the output is written
to disk.

Outputs (data/, git-ignored):
  images64.npy          (N, 3, 64, 64) float16, bands g, r, z; row i = splits.parquet row i
  images64_filled.npy   (N,) bool, which rows have been written
  images64_done.txt     shards finished (for --resume)

Usage (from the repo root; the full run downloads ~62 GB, so run it in the background):
  python src/cache_images.py --shards 2           # quick test on the first 2 shards
  nohup python src/cache_images.py --resume > runs/cache_log.txt 2>&1 &
"""

import argparse
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

REPO = "mhsotoudeh/astroclip"
DATA = Path("data")
OUT = DATA / "images64.npy"
FILLED = DATA / "images64_filled.npy"
DONE = DATA / "images64_done.txt"
SIZE, CROP = 152, 64
LO = (SIZE - CROP) // 2  # 44


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # macOS reports bytes


def to_crops(col):
    """list<list<list<float>>> arrow column of (152, 152, 3) images -> (n, 3, 64, 64) float16.
    Flattens the nested lists without going through Python objects."""
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    flat = col.flatten().flatten().flatten().to_numpy(zero_copy_only=False)
    imgs = flat.reshape(-1, SIZE, SIZE, 3)
    crops = imgs[:, LO:LO + CROP, LO:LO + CROP, :].transpose(0, 3, 1, 2)
    return crops.astype(np.float16)


def process_shard(fs, path, row_of, images, filled, retries=3):
    for attempt in range(retries):
        try:
            pf = pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}", block_size=32 * 2**20))
            kept = 0
            # small batches keep memory low (a whole row group is ~1,100 images, ~2.4 GB peak)
            for t in pf.iter_batches(batch_size=256, columns=["image", "targetid"]):
                rows = pd.Series(t.column("targetid").to_numpy()).map(row_of)
                m = rows.notna().to_numpy()
                if m.any():
                    crops = to_crops(t.column("image"))
                    idx = rows[m].astype(int).to_numpy()
                    images[idx] = crops[m]
                    filled[idx] = True
                    kept += int(m.sum())
                del t
            return kept, pf.metadata.num_rows
        except Exception as e:  # network hiccups: retry the whole shard
            print(f"  {path}: attempt {attempt + 1} failed: {e!r}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{path} failed {retries} times")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, help="only the first N shards (quick test)")
    ap.add_argument("--resume", action="store_true", help="skip shards listed in the done file")
    args = ap.parse_args()

    ids = pd.read_parquet(DATA / "splits.parquet", columns=["TARGETID"])["TARGETID"]
    row_of = pd.Series(np.arange(len(ids)), index=ids.to_numpy())
    n = len(ids)

    if args.resume and OUT.exists():
        images = np.load(OUT, mmap_mode="r+")
        filled = np.load(FILLED)
        done = set(DONE.read_text().split()) if DONE.exists() else set()
    else:
        images = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float16,
                                           shape=(n, 3, CROP, CROP))
        filled = np.zeros(n, bool)
        done = set()
        DONE.write_text("")

    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.endswith(".parquet"))
    if args.shards:
        files = files[:args.shards]
    todo = [f for f in files if f not in done]
    print(f"{n:,} galaxies to fill ({filled.sum():,} already), "
          f"{len(todo)} of {len(files)} shards to go -> {OUT} ({images.nbytes / 1e9:.1f} GB)",
          flush=True)

    fs = HfFileSystem()
    t_start = time.time()
    for i, path in enumerate(todo, 1):
        t0 = time.time()
        kept, total = process_shard(fs, path, row_of, images, filled)
        images.flush()
        np.save(FILLED, filled)  # checkpoint after every shard
        with open(DONE, "a") as f:
            f.write(path + "\n")
        elapsed = time.time() - t_start
        eta = elapsed / i * (len(todo) - i)
        if i % 5 == 0 or i == len(todo) or args.shards:
            print(f"[{i}/{len(todo)}] {path.split('/')[-1][:22]} kept {kept}/{total} "
                  f"({time.time() - t0:.0f}s)  filled {filled.sum():,}/{n:,}  "
                  f"peak {peak_mb():.0f} MB  ETA {eta / 60:.0f} min", flush=True)

    print(f"\ndone in {(time.time() - t_start) / 60:.1f} min; filled {filled.sum():,}/{n:,}; "
          f"peak {peak_mb():.0f} MB", flush=True)


if __name__ == "__main__":
    main()
