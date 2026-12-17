# photometry-redshift-estimation

Estimation of redshift of galaxies via photometry.

Predict the spectroscopic redshift of ~197k DESI galaxies from g, r, z image cutouts and
five-band catalog photometry (CS6140 project).

## Plan

- **Data:** AstroCLIP dataset on Hugging Face (`mhsotoudeh/astroclip`, 197,976 galaxies), joined on
  `TARGETID` with the DESI EDR redshift catalog. The dataset's own split is random, so we hold out
  our own test set grouped by sky region.
- **Preprocessing:** drop redshift warnings, non-positive fluxes and stars (z < 0.002); center-crop
  images to 64×64, normalize per band; standardize catalog features.
- **Features:** extinction-corrected magnitudes, colors (g−r, r−z, z−W1, W1−W2), fiber mags,
  half-light radius, ellipticity, Sérsic index, morphological type, per-band S/N, North/South flag.
- **Models:** ridge (polynomial / RBF), k-NN, random forest, histogram gradient boosting, MLP on
  catalog features; ResNet-style CNN and CNN + catalog hybrid on images.
- **Metrics:** σ_NMAD, outlier fraction (|Δ| > 0.15), bias, R², overall and per target class
  (BGS, LRG, ELG, other), where Δ = (ẑ − z)/(1 + z).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Layout

- `notebooks/`: exploration and experiments
- `src/`: reusable scripts
- `data/`: local data (git-ignored)
