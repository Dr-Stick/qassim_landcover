# Al-Qassim Land-Cover Neural Network

A PyTorch multilayer perceptron for classifying seven land-cover classes from 20 m Sentinel-2 and terrain features in the Al-Qassim region. The workflow uses spatial block splits to reduce the overly optimistic evaluation that can result from randomly splitting nearby pixels. The included model card reports a test macro-F1 of **0.792**, compared with **0.771** for the gradient-boosting reference on the same held-out blocks.

The model is intended as a screening map for the Al-Qassim window using 2021 WorldCover labels and February/August 2021 imagery. It has not been validated for other regions, years, or sensors; the labels are themselves a model product rather than ground truth. See [`models/model_card.md`](models/model_card.md) for class-level results and limitations.

## Requirements

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/)

Install the locked project dependencies from the repository root:

```bash
uv sync
```

## Predict from a CSV

The input CSV must include the feature columns used by the model (see `qassim_nn/features.py`), including Sentinel-2 band values for February and August, elevation, slope, aspect, and the February scene-classification value.

```bash
uv run python -m qassim_nn.predict data/sample_pixels.csv --out predictions.csv
```

The command loads `models/qassim_nn_v1.pt` and `models/preprocessor.skops`, then writes the input rows with `predicted` class and `confidence` columns. Use `--models DIR` to load artifacts from another directory.

## Training and evaluation workflow

The checked-in model artifacts are ready for inference. To reproduce or retrain the workflow:

```bash
# Train one configuration and record the validation curve
uv run python -m qassim_nn.train --config configs/base.toml --seed 0 --name baseline

# Search configurations on spatial validation blocks
uv run python -m qassim_nn.tune --config configs/base.toml --trials 20

# Fit the selected configuration and evaluate once on held-out spatial blocks
uv run python -m qassim_nn.evaluate --config configs/base.toml --best runs/best_config.json
```

Training writes run configuration, epoch metrics, and a summary under `runs/`. Tuning writes its selected configuration to `runs/best_config.json`. Final evaluation saves model weights, the fitted preprocessor, and an updated model card under `models/`. The held-out test split should be reserved for final evaluation rather than repeatedly consulted during tuning.

Run automated tests with:

```bash
uv run pytest -q
```

## Data and implementation

- `data/qassim_landcover_2021.csv` — labeled pixel table used by the workflow.
- `data/sample_pixels.csv` — small example input for prediction.
- `configs/base.toml` — region, table, spatial block size, model, and training settings.
- `src/qassim_nn/features.py` — spectral indices, aspect encoding, and shared preprocessing.
- `src/qassim_nn/data.py` — spatial block assignment and stratified grouped splits.
- `src/qassim_nn/train.py` — deterministic training, validation, and early stopping.
- `src/qassim_nn/tune.py` — Optuna search over model and optimizer settings.
- `src/qassim_nn/evaluate.py` — final fit, test report, and artifact export.
- `src/qassim_nn/predict.py` — prediction for new pixel tables.
- `tests/` — training and pipeline tests.
