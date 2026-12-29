"""Train one network from a configuration file and log every epoch.
Usage: uv run python -m qassim_nn.train --config configs/base.toml --seed 0 --name baseline
"""

import argparse
import copy
import json
import random
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from qassim_nn.data import development_arrays
from qassim_nn.model import make_mlp


def set_seed(seed: int) -> None:
    """Seed every random source so the same seed gives the same numbers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def train_model(
    X_tr,
    y_tr,
    X_ev=None,
    y_ev=None,
    *,
    n_classes: int,
    model_cfg: dict,
    train_cfg: dict,
    seed: int,
    epochs: int | None = None,
    log_file: Path | None = None,
):
    """Train one network. With evaluation data: keep the best epoch and stop early.
    Returns (model, history list, best dict). The model has the best weights restored.
    """
    set_seed(seed)
    model = make_mlp(
        X_tr.shape[1], n_classes, model_cfg["hidden"], model_cfg["dropout"]
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
    )
    loss_fn = nn.CrossEntropyLoss()
    epochs = epochs or train_cfg["epochs"]
    bs = train_cfg["batch_size"]
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    gen = torch.Generator().manual_seed(seed)
    log = open(log_file, "w") if log_file else None
    history, best = [], {"val_f1": -1.0, "epoch": 0, "state": None}
    for epoch in range(1, epochs + 1):
        model.train()
        order, running = torch.randperm(len(Xt), generator=gen), 0.0
        for i in range(0, len(Xt), bs):
            idx = order[i : i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": running / len(Xt)}
        if X_ev is not None:
            # validation after every epoch
            model.eval()
            with torch.no_grad():
                logits = model(torch.from_numpy(X_ev))
                row["val_loss"] = loss_fn(logits, torch.from_numpy(y_ev)).item()
            row["val_f1"] = f1_score(y_ev, logits.argmax(1).numpy(), average="macro")
            if row["val_f1"] > best["val_f1"]:
                # checkpoint the best epoch
                best = {
                    "val_f1": row["val_f1"],
                    "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict()),
                }
        history.append(row)
        if log:
            log.write(json.dumps({k: round(v, 5) for k, v in row.items()}) + "\n")
        if (
            X_ev is not None
            and train_cfg.get("patience")
            and epoch - best["epoch"] >= train_cfg["patience"]
        ):
            break
    # early stopping
    if log:
        log.close()
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    # restore the best epoch
    model.eval()
    return model, history, best


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one land-cover network")
    parser.add_argument("--config", default="configs/base.toml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="baseline")
    args = parser.parse_args()
    cfg = load_config(args.config)
    X_fit, y_fit, X_val, y_val, classes = development_arrays(cfg)
    run_dir = Path("runs") / f"{args.name}-seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({**cfg, "seed": args.seed}, indent=2)
    )
    print(
        f"fit {X_fit.shape} | val {X_val.shape} |{len(classes)} classes | logging to {run_dir}"
    )
    start = time.time()
    _, history, best = train_model(
        X_fit,
        y_fit,
        X_val,
        y_val,
        n_classes=len(classes),
        model_cfg=cfg["model"],
        train_cfg=cfg["train"],
        seed=args.seed,
        log_file=run_dir / "metrics.jsonl",
    )
    for row in history:
        if row["epoch"] % 10 == 0 or row["epoch"] == best["epoch"]:
            mark = " <- best" if row["epoch"] == best["epoch"] else ""
            print(
                f"epoch {row['epoch']:3d} train_loss {row['train_loss']:.3f} val_loss {row['val_loss']:.3f}"
                f" val_f1{row['val_f1']:.3f}{mark}"
            )
    summary = {
        "best_val_f1": round(best["val_f1"], 4),
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "seconds": round(time.time() - start, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
