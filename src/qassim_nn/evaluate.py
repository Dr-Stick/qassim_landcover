"""Final training on the whole training set, ONE test evaluation, model files and a model
card.
Usage: uv run python -m qassim_nn.evaluate --best runs/best_config.json
"""

import argparse
import json
from datetime import date
from pathlib import Path

import skops.io as sio
import torch
from sklearn.metrics import classification_report, f1_score

from qassim_nn.data import load_table, make_arrays, split_blocks
from qassim_nn.train import load_config, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Final training and test evaluation")
    parser.add_argument("--config", default="configs/base.toml")
    parser.add_argument(
        "--best", required=True, help="runs/best_config.json from the tuner"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    chosen = json.loads(Path(args.best).read_text())
    model_cfg, train_cfg, epochs = (
        chosen["model"],
        chosen["train"],
        chosen["best_epoch"],
    )
    print(
        "configuration:",
        json.dumps({"model": model_cfg, "train": train_cfg, "epochs": epochs}),
    )
    # 1. Whole training set (fit + validation blocks) vs the untouched test blocks
    df = load_table(cfg)
    classes = sorted(df["label"].unique())
    train, test = split_blocks(df, cfg["data"]["test_seed"])
    X_train, y_train, X_test, y_test, prep = make_arrays(train, test, classes)
    # 2. Train for the epoch count found during tuning; no validation set, so keep the last epoch
    model, _, _ = train_model(
        X_train,
        y_train,
        n_classes=len(classes),
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        seed=0,
        epochs=epochs,
    )
    # 3. The ONE test evaluation
    with torch.no_grad():
        pred = model(torch.from_numpy(X_test)).argmax(1).numpy()
    test_f1 = round(float(f1_score(y_test, pred, average="macro")), 3)
    report = classification_report(
        y_test, pred, target_names=classes, digits=3, output_dict=True
    )
    ref = cfg["reference"]
    print(
        f"TEST macro F1: {test_f1:.3f} | {ref['model']} on the same test blocks: {ref['test_macro_f1']:.3f}"
    )
    print(classification_report(y_test, pred, target_names=classes, digits=3))
    # 4. Model files: weights + metadata (torch), preprocessing (skops: no code runs whenloading)
    Path("models").mkdir(exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "n_in": int(X_train.shape[1]),
            "model": model_cfg,
            "train": train_cfg,
            "epochs": epochs,
        },
        "models/qassim_nn_v1.pt",
    )
    sio.dump(prep, "models/preprocessor.skops")
    rows = "\n".join(
        f"| {c} | {report[c]['precision']:.3f} | {report[c]['recall']:.3f} | "
        f"{report[c]['f1-score']:.3f} | {int(report[c]['support'])} |"
        for c in classes
    )
    card = f"""# Model card — {cfg["data"]["region"]} land-cover network v1.0.0

## Model
Multi-layer perceptron, hidden layers {model_cfg["hidden"]}, ReLU, dropout
{model_cfg["dropout"]:.2f}.
AdamW, learning rate {train_cfg["lr"]:.2g}, weight decay {train_cfg["weight_decay"]:.2g},
batch {train_cfg["batch_size"]}, {epochs} epochs, seed 0.

## Intended use
Screening map of {len(classes)} WorldCover classes for 20 m pixels in the {cfg["data"]["region"]} window,
Sentinel-2 February + August 2021. Not validated for other years, regions or sensors.

## Training data
{len(train)} pixels in {train["block"].nunique()} blocks of 3 km (Sentinel-2 land-cover
table, WorldCover 2021 labels).
Settings chosen with Optuna on validation blocks inside the training set.

## Evaluation (test set used once, {date.today().isoformat()})
Test macro F1 {test_f1:.3f} on {len(test)} pixels in {test["block"].nunique()} blocks.
{ref["model"]} on the same test blocks: {ref["test_macro_f1"]:.3f}.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{rows}


## Known limitations
- Labels are WorldCover 2021 (a model product, not ground truth); grassland vs cropland is
often ambiguous.
- Shrubland and water are rare; their scores rest on few test pixels.
- Only 35 test blocks: differences of about 0.02 between models are not reliable.
"""

    Path("models/model_card.md").write_text(card)
    print(
        "wrote models/qassim_nn_v1.pt, models/preprocessor.skops, models/model_card.md"
    )


if __name__ == "__main__":
    main()
