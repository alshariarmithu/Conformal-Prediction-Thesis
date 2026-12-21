# Fair Conformal Prediction for Skin Lesion Classification Under Estimated Skin Tone

Reproduces fair (Mondrian) conformal prediction from Lu et al. (AAAI 2022) on
Fitzpatrick17k and audits how coverage degrades when skin type is noisy or
estimated (e.g. via ITA).

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Layout

| Path | Purpose |
|---|---|
| `data/raw/` | Original Fitzpatrick17k CSV and downloaded images (not in git) |
| `data/processed/` | Images resized to 256 px (not in git) |
| `data/splits/` | Train / calibration / test ID lists |
| `src/data.py` | Dataset class, transforms, skin-type grouping |
| `src/train.py` | Classifier training (runs on Kaggle) |
| `src/export_probs.py` | Saves softmax outputs to `.npz` |
| `src/conformal.py` | APS, RAPS, marginal and Mondrian calibration |
| `src/evaluate.py` | Per-group coverage and set size |
| `src/noise.py` | Group-label noise injection |
| `src/ita.py` | ITA skin-tone estimation |
| `src/experiments.py` | Base reproduction (`base`) and noise audit (`noise`) over random cal/test re-splits |
| `src/sanity_check.py` | Unit tests + coverage checks on fake softmax outputs |
| `src/plots.py` | Figures (PNG + PDF) from the result tables |
| `configs/` | α, number of splits, seeds, paths |
| `results/` | Softmax files, tables, figures |

## Pipeline

```powershell
python src/download.py            # Atlas images (DermaAmin links are dead)
python src/preprocess.py          # resize to 256 px
python src/data.py                # splits + dataset_stats.csv
python src/sanity_check.py        # conformal code checks (must all PASS)
# --- Kaggle GPU ---
python src/train.py ...           # see docstring for Kaggle paths
python src/export_probs.py ...    # -> results/probs/resnet50_seed42.npz
# --- laptop ---
python src/ita.py                 # ITA estimates -> results/tables/ita_estimates.csv
python src/experiments.py all     # base + noise + ita
python src/plots.py
python src/qualitative.py         # example prediction sets + ITA patch locations
```

## Report

The pre-defense report (LaTeX, KUET CSE 4000 template) is in `report/`:

```powershell
cd report
latexmk -pdf main.tex
```

Dataset used: 3,734 images with known skin type (all from Atlas Dermatológico;
DermaAmin URLs return 404).

## Credits

See [CREDITS.md](CREDITS.md).
