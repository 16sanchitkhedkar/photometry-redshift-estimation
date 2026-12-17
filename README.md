# photometry-redshift-estimation

Photometric redshift estimation from galaxy images and colors (CS6140 project).

We predict the spectroscopic redshift of 190,555 DESI galaxies from 64×64 g, r, z image cutouts and
24 catalog features built from five-band photometry (g, r, z, W1, W2), with an uncertainty for the
Gaussian-head models. To keep the evaluation honest we hold out whole 2° sky patches for testing
and tune every model with cross-validation grouped by sky patch. On held-out sky, the hybrid CNN
(images + catalog) is best, the catalog MLP is close behind, and images alone are clearly worse.

Repository: <https://github.com/16sanchitkhedkar/photometry-redshift-estimation>

## Results

Test set (27,220 galaxies, whole sky patches never used for training or tuning), from Table 3 of
the report:

| Model                          | σ_NMAD | Outliers |    R² |
| ------------------------------ | -----: | -------: | ----: |
| Hybrid CNN (images + catalog)  | 0.0185 |    0.79% | 0.700 |
| MLP (catalog)                  | 0.0191 |    0.83% | 0.694 |
| Gradient boosting (catalog)    | 0.0202 |    0.87% | 0.695 |
| CNN (images only)              | 0.0249 |    0.90% | 0.661 |
| Gradient boosting, g, r, z only | 0.0374 |    1.62% | 0.575 |

Δ = (ẑ − z)/(1 + z); σ_NMAD = 1.4826 · median|Δ − median Δ|; outliers are |Δ| > 0.15. See
[`report/report.pdf`](report/report.pdf) for the rest (all ten models, confidence intervals, per-class
and per-bin results).

Main findings:

- **Catalog features carry most of the information.** The infrared W1, W2 bands, fiber magnitudes and
  shape measurements roughly halve the scatter of a g, r, z-only model (CV 0.039 → 0.021 for gradient
  boosting), so even classical models beat the image-only CNN.
- **Images still add information.** The hybrid beats the best catalog model (MLP) on both CV and test;
  the paired bootstrap difference is 0.0006 [0.0004, 0.0008]. The gain is concentrated in bright
  galaxies (r < 17: 0.0107 → 0.0095, 11% better) and vanishes for faint ones (r > 19.5).
- **All models meet the LSST requirements** (σ_NMAD < 0.05, outliers < 10%); the hybrid and both
  MLPs also meet the 0.02 goal.
- **Everything fails above z ≈ 0.8.** The 113 test galaxies there (0.4%) are 96% outliers and drag test
  R² from 0.91 to 0.70, so σ_NMAD and the outlier fraction are the primary metrics.
- **Uncertainties rank errors but are not calibrated.** Gaussian heads are too wide in the core and too
  narrow in the tails; no single temperature fixes both the 68% and 95% intervals.

## Setup

```bash
git clone https://github.com/16sanchitkhedkar/photometry-redshift-estimation.git
cd photometry-redshift-estimation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

- **Images:** Hugging Face [`mhsotoudeh/astroclip`](https://huggingface.co/datasets/mhsotoudeh/astroclip)
  (197,976 galaxies, about 62 GB), streamed by `src/cache_images.py`. Do not use `EiffL/AstroCLIP`: it
  is missing shards.
- **Catalog:** download `zall-pix-fuji.fits` (2.1 GB) into `data/` from
  <https://data.desi.lbl.gov/public/edr/spectro/redux/fuji/zcatalog/zall-pix-fuji.fits>
  (for example `mkdir -p data && wget -P data <url>`).
- `data/` and `runs/` are git-ignored; nothing in them is committed.

## Reproduce the study

Run from the repo root, in order. Steps 1–3 build the data, steps 4–6 train the models with
sky-grouped 5-fold CV, and steps 7–10 compare, calibrate, evaluate and plot.

| #  | Command | Writes |
| -- | ------- | ------ |
| 1  | `python src/catalog.py` | `data/catalog.parquet` (join + cuts, 190,555 kept) |
| 2  | `python src/split.py` | `data/splits.parquet` (sky-patch test set + 5 CV folds) |
| 3  | `python src/cache_images.py` | `data/images64.npy` (64×64 crops; ~20 min, downloads 62 GB) |
| 4  | `python src/baselines.py` | `runs/baselines_cv.csv`, `runs/oof_*.parquet` |
| 5  | `python src/mlp.py`<br>`python src/mlp.py --head gauss` | `runs/mlp/…`, `runs/mlp_cv.csv` |
| 6  | CNN and hybrid on a GPU: `notebooks/kaggle_cnn.ipynb`, which runs `python src/cnn.py` and `python src/cnn.py --hybrid --head gauss` | `runs/kaggle/cnn/…` (unzip the Kaggle output there; ~3.5 h per model on a T4) |
| 7  | `python src/compare.py` | `runs/compare.csv` (CV comparison, paired bootstrap) |
| 8  | `python src/calibration.py` | `runs/calibration.csv`, calibration figures |
| 9  | `python src/evaluate.py --final` | `runs/test/metrics.csv`, `runs/test/predictions.parquet` |
| 10 | `python src/figures.py`<br>`python src/figures.py --split test` | `runs/figures/*.png`, `results_*.md` |

Notes:

- **Step 9 touches the test set and was run once, at the end.** Without `--final`, `evaluate.py` only
  checks that the saved fold models reproduce their CV predictions; no test data is read.
- **Step 6:** upload `data/images64.npy`, `data/splits.parquet` and `data/catalog.parquet` as a Kaggle
  dataset named `photoz-data`, turn on a GPU and Internet, and edit `ARGS` in the notebook (one run per
  model: `--folds 0 --resume` first to time an epoch, then the remaining folds; add `--hybrid --head gauss`
  for the hybrid). Download the notebook output and unzip it into `runs/kaggle/`.
- **Long steps (3, 4, 9)** are best run in the background with a log, for example
  `mkdir -p runs && nohup python src/baselines.py > runs/baselines_log.txt 2>&1 &`.
- **Resuming:** `mlp.py` and `cnn.py` checkpoint after every epoch and continue with `--resume`;
  `baselines.py` skips configs already in `runs/baselines_cv.csv` (`--rerun` ignores them).
- **Smoke test:** `baselines.py`, `mlp.py` and `cnn.py` accept `--quick N --out runs/quick` to run on a
  subset of N galaxies. Each script has a usage block at the top of its file.

## Layout

- `src/`
  - `catalog.py`: joins AstroCLIP galaxies with the DESI EDR catalog, applies the quality cuts, builds the 24 features
  - `split.py`: 2° sky patches, the held-out test set and the 5 CV folds
  - `cache_images.py`: streams the images from Hugging Face and stores 64×64 float16 crops
  - `metrics.py`: σ_NMAD, outlier fraction, bias, R² and bootstrap intervals, shared by every model
  - `baselines.py`: ridge (polynomial, RBF), k-NN, random forest and gradient boosting with grid search
  - `mlp.py`: PyTorch MLP on the catalog features, with point and Gaussian heads
  - `cnn.py`: ResNet-style CNN on images, and the hybrid CNN with the catalog branch (`--hybrid`)
  - `compare.py`: CV comparison of every model with paired bootstrap differences
  - `calibration.py`: PIT, coverage and temperature scaling of the Gaussian heads
  - `evaluate.py`: final test-set evaluation (`--final`) and the fold-model reproduction check
  - `figures.py`: report figures and results tables
  - `sample_astroclip.py`: exploration script that streams a few rows to inspect the dataset; not part of the pipeline
- `notebooks/`: `kaggle_cnn.ipynb` trains the CNN and hybrid on a Kaggle GPU
- `report/`: `report.tex` and `report.pdf`, the full write-up, and its `figures/`
- `data/`: local data (git-ignored)
- `runs/`: model outputs, predictions and figures (git-ignored)
