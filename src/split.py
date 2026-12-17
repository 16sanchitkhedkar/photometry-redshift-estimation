"""Sky-grouped test split and CV folds.

Neighbouring galaxies share sky conditions and large-scale structure, so a random split
leaks information between train and test. We cut the sky into 2 deg patches and split by
whole patches:

  1. assign each galaxy to a 2 deg x 2 deg patch (~300 patches, largest ~2% of galaxies)
  2. hold out ~1/7 of galaxies (whole patches) as the test set
  3. split the rest into 5 CV folds, again by whole patches

(Linking patches into connected DESI fields was tried first, but neighbouring fields chain
into one 60k-galaxy blob, too big to split.)

Both steps stratify on redshift bin so z distributions match across splits.

Input:  data/catalog.parquet (from catalog.py)
Output: data/splits.parquet  TARGETID, patch, test (bool), fold (0-4 for train, -1 for test)

Usage: python src/split.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path("data")
PATCH_DEG = 2.0
N_TEST_SPLITS = 7  # test = 1 of 7 group-folds, ~14%
N_FOLDS = 5
SEED = 0


def sky_patches(ra, dec):
    """Label each galaxy with a ~PATCH_DEG x PATCH_DEG sky patch (RA scaled by cos Dec)."""
    i = np.floor(dec / PATCH_DEG)
    j = np.floor(ra * np.cos(np.radians(dec)) / PATCH_DEG)
    return pd.DataFrame({"i": i, "j": j}).groupby(["i", "j"]).ngroup().to_numpy()


def main():
    cat = pd.read_parquet(DATA / "catalog.parquet")
    df = cat[cat["keep"]].reset_index(drop=True)
    df["patch"] = sky_patches(df["TARGET_RA"].to_numpy(), df["TARGET_DEC"].to_numpy())

    sizes = df["patch"].value_counts()
    print(f"{len(df):,} galaxies in {len(sizes)} patches "
          f"(largest {sizes.iloc[0]:,} = {sizes.iloc[0] / len(df):.1%}, median {int(sizes.median())})")

    zbin = pd.qcut(df["Z"], 10, labels=False)

    # 1. test set: one group-fold out of N_TEST_SPLITS
    outer = StratifiedGroupKFold(n_splits=N_TEST_SPLITS, shuffle=True, random_state=SEED)
    _, test_idx = next(outer.split(df, zbin, groups=df["patch"]))
    df["test"] = False
    df.loc[test_idx, "test"] = True

    # 2. CV folds on the remaining patches
    df["fold"] = -1
    tr = np.flatnonzero(~df["test"].to_numpy())
    inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, val) in enumerate(inner.split(tr, zbin.iloc[tr], groups=df["patch"].iloc[tr])):
        df.loc[tr[val], "fold"] = k

    # sanity: no patch on both sides, and similar z / class mix per split
    sides = df.groupby("patch")["test"].nunique()
    assert (sides == 1).all(), "a patch is in both train and test"
    assert (df[~df["test"]].groupby("patch")["fold"].nunique() == 1).all()

    df["split"] = np.where(df["test"], "test", "fold" + df["fold"].astype(str))
    summary = df.groupby("split").agg(
        n=("Z", "size"),
        patches=("patch", "nunique"),
        z_median=("Z", "median"),
        z_gt_0p6=("Z", lambda z: (z > 0.6).mean()),
        lrg=("is_lrg", "mean"),
    )
    summary["frac"] = summary["n"] / len(df)
    print(summary.round(3).to_string())

    out = DATA / "splits.parquet"
    df[["TARGETID", "patch", "test", "fold"]].to_parquet(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
