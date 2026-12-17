"""Join the AstroCLIP galaxies with the DESI EDR redshift catalog and build catalog features.

Inputs (in data/, git-ignored):
  targetids.npz        AstroCLIP targetids + redshifts per split. Built from the HF dataset
                       on first run if missing (reads only those two columns, ~1 min)
  zall-pix-fuji.fits   DESI EDR catalog, 2.1 GB:
      https://data.desi.lbl.gov/public/edr/spectro/redux/fuji/zcatalog/zall-pix-fuji.fits

Output:
  data/catalog.parquet  one row per AstroCLIP galaxy: raw catalog columns, target class,
                        derived features and a `keep` flag for the quality cuts.

Usage: python src/catalog.py
"""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits
from huggingface_hub import HfApi, HfFileSystem

DATA = Path("data")
HF_REPO = "mhsotoudeh/astroclip"
BANDS = ["G", "R", "Z", "W1", "W2"]

RAW_COLS = [
    "TARGETID", "Z", "ZERR", "ZWARN", "SPECTYPE", "DELTACHI2", "TARGET_RA", "TARGET_DEC",
    "PHOTSYS", "RELEASE", "BRICKID", "MORPHTYPE", "EBV", "SERSIC", "SHAPE_R", "SHAPE_E1",
    "SHAPE_E2", "MASKBITS", "SURVEY", "PROGRAM",
    *[f"FLUX_{b}" for b in BANDS], *[f"FLUX_IVAR_{b}" for b in BANDS],
    *[f"FIBERFLUX_{b}" for b in "GRZ"],
    "DESI_TARGET", "SV1_DESI_TARGET", "SV2_DESI_TARGET", "SV3_DESI_TARGET",
]

# Galactic extinction coefficients A_band / E(B-V) for the Legacy Surveys, per imaging system
# (values from desiutil.dust). North = BASS/MzLS, South = DECam.
EXT = {
    "N": {"G": 3.258, "R": 2.176, "Z": 1.199, "W1": 0.184, "W2": 0.113},
    "S": {"G": 3.212, "R": 2.164, "Z": 1.211, "W1": 0.184, "W2": 0.113},
}

# Target bits shared by desi_mask and the sv1/sv2/sv3 masks.
BIT = {"LRG": 0, "ELG": 1, "QSO": 2, "BGS": 60}


def load_desi(path):
    """Read the needed columns of the primary spectrum per TARGETID."""
    with fits.open(path, memmap=True) as hdul:
        d = hdul["ZCATALOG"].data
        primary = d["ZCAT_PRIMARY"]
        cols = {}
        for c in RAW_COLS:
            col = np.asarray(d[c][primary])
            if col.dtype.kind == "S":
                col = np.char.strip(col.astype(str))
            elif col.dtype.byteorder == ">":
                col = col.astype(col.dtype.newbyteorder("="))
            cols[c] = col
    df = pd.DataFrame(cols)
    print(f"DESI EDR: {primary.size:,} spectra -> {len(df):,} primary targets")
    return df


def build_astroclip_ids(path):
    """Read targetid + redshift from every HF shard and save them per split.

    Row order (shards sorted by name, concatenated within each split) fixes the row order of
    catalog.parquet, splits.parquet and images64.npy, so keep it exactly as is.
    """
    files = sorted(f for f in HfApi().list_repo_files(HF_REPO, repo_type="dataset")
                   if f.endswith(".parquet"))
    fs = HfFileSystem()

    def read(f):
        t = pq.ParquetFile(fs.open(f"datasets/{HF_REPO}/{f}")).read(columns=["targetid", "redshift"])
        return re.search(r"data/(\w+)-", f).group(1), t

    parts = {}
    with ThreadPoolExecutor(16) as ex:
        for split, t in ex.map(read, files):  # map keeps file order
            parts.setdefault(split, []).append(t)
    out = {}
    for split, ts in parts.items():
        out[f"mh_{split}"] = np.concatenate([t["targetid"].to_numpy() for t in ts])
        out[f"mh_{split}_z"] = np.concatenate([t["redshift"].to_numpy() for t in ts])
    np.savez(path, **out)
    print(f"built {path} from {len(files)} shards ({sum(len(v) for k, v in out.items() if not k.endswith('_z')):,} ids)")


def load_astroclip(path):
    if not path.exists():
        build_astroclip_ids(path)
    d = np.load(path)
    parts = [
        pd.DataFrame({"TARGETID": d[f"mh_{s}"], "z_astroclip": d[f"mh_{s}_z"], "hf_split": s})
        for s in ("train", "val", "test")
    ]
    df = pd.concat(parts, ignore_index=True)
    print(f"AstroCLIP: {len(df):,} galaxies")
    return df


def target_class(df):
    """Add is_lrg/is_elg/is_qso/is_bgs flags and one label per galaxy.

    ~20k galaxies are both BGS and LRG targets; the label order below sets the priority.
    """
    bits = np.zeros(len(df), dtype=np.uint64)
    for c in ("DESI_TARGET", "SV1_DESI_TARGET", "SV2_DESI_TARGET", "SV3_DESI_TARGET"):
        bits |= df[c].to_numpy().astype(np.uint64)
    has = {k: (bits >> np.uint64(b)) & np.uint64(1) == 1 for k, b in BIT.items()}
    for k, v in has.items():
        df[f"is_{k.lower()}"] = v
    label = np.full(len(df), "other", dtype=object)
    for k in ("QSO", "ELG", "LRG", "BGS"):  # later assignments win -> BGS > LRG > ELG > QSO
        label[has[k]] = k
    return label


def add_features(df):
    region = np.where(df["PHOTSYS"] == "N", "N", "S")
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in BANDS:
            coeff = np.where(region == "N", EXT["N"][b], EXT["S"][b])
            trans = 10 ** (-0.4 * coeff * df["EBV"])  # Milky Way transmission T
            flux = df[f"FLUX_{b}"]
            df[f"mag_{b.lower()}"] = 22.5 - 2.5 * np.log10(flux / trans)
            df[f"snr_{b.lower()}"] = flux * np.sqrt(df[f"FLUX_IVAR_{b}"])
            if b in "GRZ":
                df[f"fibermag_{b.lower()}"] = 22.5 - 2.5 * np.log10(df[f"FIBERFLUX_{b}"] / trans)
    df["g_r"] = df["mag_g"] - df["mag_r"]
    df["r_z"] = df["mag_r"] - df["mag_z"]
    df["z_w1"] = df["mag_z"] - df["mag_w1"]
    df["w1_w2"] = df["mag_w1"] - df["mag_w2"]
    df["ellipticity"] = np.hypot(df["SHAPE_E1"], df["SHAPE_E2"])
    df["is_north"] = (region == "N").astype(np.int8)
    return df


def main():
    clip = load_astroclip(DATA / "targetids.npz")
    desi = load_desi(DATA / "zall-pix-fuji.fits")

    df = clip.merge(desi, on="TARGETID", how="left", validate="one_to_one")
    matched = df["Z"].notna()
    print(f"matched: {matched.sum():,} / {len(df):,} ({matched.mean():.2%})")
    df = df[matched].reset_index(drop=True)

    # AstroCLIP sometimes took a non-primary DESI spectrum. We label with the primary Z (best
    # spectrum, matches ZWARN) and drop galaxies whose two spectra disagree beyond 0.01.
    dz = np.abs(df["z_astroclip"] - df["Z"])
    print(f"|z_astroclip - Z_desi| > 1e-4: {(dz > 1e-4).sum():,}  (> 0.01: {(dz > 0.01).sum():,})")

    df["target_class"] = target_class(df)
    df = add_features(df)

    pos_flux = np.all([df[f"FLUX_{b}"] > 0 for b in BANDS], axis=0)
    checks = {
        "ZWARN == 0": df["ZWARN"] == 0,
        "spectra agree (|dz| < 0.01)": dz < 0.01,
        "positive flux, all 5 bands": pos_flux,
        "z >= 0.002": df["Z"] >= 0.002,
        "SPECTYPE == GALAXY": df["SPECTYPE"] == "GALAXY",
    }
    keep = np.ones(len(df), dtype=bool)
    print("\nquality cuts (applied in order):")
    for name, ok in checks.items():
        print(f"  {name:28s} drops {(keep & ~ok).sum():6,}")
        keep &= np.asarray(ok)
    df["keep"] = keep
    print(f"  kept {keep.sum():,} / {len(df):,}")

    k = df[keep]
    print("\nkept by target class:")
    summary = k.groupby("target_class")["Z"].describe(percentiles=[0.5])[["count", "50%", "max"]]
    print(summary.rename(columns={"50%": "median_z"}).round(3).to_string())
    print("\nkept by imaging system:", k["PHOTSYS"].value_counts().to_dict())
    print("kept by morphtype:", k["MORPHTYPE"].value_counts().to_dict())

    out = DATA / "catalog.parquet"
    df.to_parquet(out, index=False)
    print(f"\nsaved {out}  ({len(df):,} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
