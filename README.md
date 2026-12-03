# Dual-analyte DA/Glucose EIS + dual-attention model: reproducibility package

**Status (2026-12-03): full REAL preprocessed dataset incorporated, derived from user-provided DA/Glucose EIS workbooks.** The package contains 832 sample pairs, 104 matched channel identifiers, 265 input features (244 spectral and 21 one-hot), plus 61 measurement frequencies in the 1–1000 Hz preprocessing window. Data preprocessing and split manifests were verified. **TensorFlow training was not executed in this environment (TensorFlow unavailable); performance metrics and agreement with manuscript numbers remain unverified.** Do not state that manuscript metrics were reproduced until a full fresh run has been completed. The repository is not uploaded to a public hosting service by this package.
## What is here

- `src/dataset.py`: reads paired Excel sheets `Z`/`phase` and exports a complete unscaled feature matrix (DA impedance, DA phase, Glucose impedance, Glucose phase), concentrations, channel IDs, channel-role and batch-group one-hot covariates; includes baseline subtraction.
- `src/model.py`: the supplied TensorFlow dual-branch single-head self-attention network.
- `src/train.py`: leakage-controlled split-specific scaling, training, test inference, saved model/scalers and split manifest. Supports random samples or channel-disjoint groups.
- `src/evaluate.py`: independent re-computation of RMSE/R² from saved predictions.
- `original_scripts/`: copies of the original analysis files, **including the source-specific parameters and Windows paths**, retained for auditability and protocol comparison. These are not plug-and-play without editing their path constants.
- `docs/METHOD_DIFFERENCES.md`: important differences between original analyses and the cleaned runner.

## Setup

Python 3.10–3.12 recommended. In the project root:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Verify the actual environment (`python -m pip freeze > environment_frozen.txt`) after successful execution, and publish that file for exact reproducibility.

## Step 1 — Generate and publicly deposit the actual input dataset

Both original workbooks are included under `data/raw/`. Workbooks require sheets named `Z` and `phase`, a `frequency` column, and reading columns named like `0-17` or `20-17`, with matched DA and glucose channel IDs. The actual processed CSV already exists. To regenerate it from source, run:

```bash
python src/dataset.py --dop data/raw/dopa02341.xlsx --glu data/raw/glu02341.xlsx --out data
```

This creates `data/preprocessed_dataset.csv`, `frequency_hz.json`, and `dataset_metadata.json`. The CSV is **unscaled**: scaling is performed on training samples only. One row contains four concatenated spectra feature blocks and 8 role indicators plus group indicators, with labels `DA_nM`, `Glu_mg_dL`, `channel`, and a `sample_id`.

**Data caveat:** the source scripts form the Cartesian product of separately acquired DA and glucose readings within a channel. The generated rows are virtual input pairings, not independent physical two-analyte mixture measurements. Related rows may share entire spectra, and random row splits risk leakage-like optimistic estimates. True physical independence also requires a correct mapping from channel ID to electrode/device/batch ID.

**Version caveat:** dataset export here sorts channels/concentration values for deterministic row order and checks frequency alignment; the original script used `set` iteration and applied the Z frequency mask to the phase sheet. Thus its original random split can differ; strict reproduction must supply the **original sample order/split** and dataset version.

## Step 2 — Train and evaluate

Independent-channel evaluation (recommended for prospective generalization claims):

```bash
python src/train.py --dataset data/preprocessed_dataset.csv --split channel --out results/channel
python src/evaluate.py --predictions results/channel/test_predictions.csv
```

Random-sample analysis (a distinct train / validation / test partition, **not the same split** as the original manuscript's train/validation protocol):

```bash
python src/train.py --dataset data/preprocessed_dataset.csv --split random --out results/random
python src/evaluate.py --predictions results/random/test_predictions.csv
```

Both use seed 65 for model training, group split seed 42, two-stage training with 500 pretrain epochs and up to 500 subsequent epochs, Huber loss, Adam 1e-3, batch 16, early stopping patience 30 and LR reduction patience 5. `--pretrain-epochs` and `--epochs` change these.

Generated outputs: `split_manifest.csv`, `scaler_X.joblib`, `scaler_Y.joblib`, `attention_model.keras`, `training_history.csv`, `test_predictions.csv`, `metrics.json`, `feature_columns.json`.

### Included deterministic data splits

The `data/splits/` folder contains row-level split manifests for the cleaned runner with `split_seed=42`: `channel_split_seed42.csv` (channel disjoint) and `random_split_seed42.csv` (two-stage random split with separate validation and test). These reflect **this prepared CSV row order**, not necessarily the original manuscript split. The train script independently writes an equivalent split manifest into its results folder.

### How to rerun the original protocols

The files in `original_scripts/` are reference snapshots of separately supplied analyses. To rerun one, modify its `DOP_FILE`, `GLU_FILE`, and output directory constants. The original random-split analysis fits scalers to all rows before splitting and uses model-error-based outlier filtering; those decisions differ materially from the new leakage-controlled run. The archived channel-only script uses a separate channel-disjoint protocol without that filtering. See `docs/METHOD_DIFFERENCES.md`.

The older `channel_independent_validation.py` covers PLSR / SVR / no-attention / attention comparison; `attention_baselines_faithful_original.py` covers the original-split baseline protocol; `channel_heldout_frequency_ablation.py` is a supplementary analysis that depends on file names and paths in its archived original. Edit local paths and check that its inputs/model are identical to the paper before use.

## Release checklist

- [x] Supply the **full actual preprocessed_dataset.csv**, feature definitions, concentrations, channel IDs, and frequency axis.
- [ ] Confirm channel ID to physically independent electrode/device mapping and acquisition batch structure.
- [ ] Confirm the code and sample/split manifest correspond to every performance figure in the revised manuscript.
- [ ] Include physically recorded serum and interference datasets, if the paper relies on them and sharing is permitted; otherwise specify their availability and limitations.
- [ ] Run the entire pipeline from a clean environment; record exact TensorFlow/Python/NumPy/scikit-learn versions and expected numerical outputs.
- [ ] Check any source workbooks for identifiable information, institutional restrictions, and third-party licenses.
- [ ] Add an appropriate `LICENSE` after confirming project ownership/permissions.
- [ ] Deposit a versioned release in GitHub/Zenodo and update the manuscript with the **real** repository URL and DOI (if any).

## Reproducibility limitations

The accompanying attention weight output is model-specific and is not, by itself, causal validation of physical charge-transfer or polarization mechanisms. This code package does not establish clinical accuracy, real simultaneous mixture detection, or performance in blood/serum without the corresponding measured datasets.

## Actual uploaded data (verified)

- Source: `data/raw/dopa02341.xlsx`, `data/raw/glu02341.xlsx` (sheets `Z`, `phase`); these source data files are included **only for user review** and must not be made public without an ownership/privacy check.
- Export: `data/preprocessed_dataset.csv` (2,677,077 bytes), 832 records, 269 columns: `sample_id`, `channel`, two concentrations, 244 spectral features, 8 role flags, and 13 group flags.
- Input channels: 1 through 104. Each channel has a zero-concentration DA and glucose spectrum. The Cartesian pairing produces 4 records for 88 channels, 30 for 16 channels.
- `data/dataset_metadata.json` includes source checksums and the CSV SHA256; `data/frequency_hz.json` documents exact frequencies.
- Observations using separate DA and glucose measurements are **not** independently measured mixed solutions. A channel-group split only measures independent electrodes if the physical experiment indeed used distinct electrodes for those channel IDs.
- The cleaned random split intentionally differs from the original manuscript's 90/10 train/validation-only split, and the cleaned channel model omits prediction-error-based channel exclusion. Final manuscript metrics still require explicit reproducibility verification.
