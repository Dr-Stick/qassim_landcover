import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from qassim_nn.features import INPUT_COLUMNS, make_preprocessor


def load_table(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(cfg["data"]["table"])
    size = cfg["data"]["block_m"]
    df["block"] = (
        (df["x"] // size).astype(int).astype(str)
        + "_"
        + (df["y"] // size).astype(int).astype(str)
    )
    return df


def split_blocks(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One fold of whole blocks (about 20 %) against the rest, stratified by label."""
    keep, held = next(
        StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
            df, df["label"], df["block"]
        )
    )
    return df.iloc[keep].reset_index(drop=True), df.iloc[held].reset_index(drop=True)


def make_arrays(fit_df: pd.DataFrame, eval_df: pd.DataFrame, classes: list[str]):
    """Fit the preprocessing on fit_df only; return float32 arrays and the fitted
    preprocessor."""
    prep = make_preprocessor().fit(fit_df[INPUT_COLUMNS])
    to_int = {c: i for i, c in enumerate(classes)}

    def arrays(d):
        return (
            prep.transform(d[INPUT_COLUMNS]).astype(np.float32),
            d["label"].map(to_int).to_numpy(dtype=np.int64, copy=True),
        )

    return (*arrays(fit_df), *arrays(eval_df), prep)


def development_arrays(cfg: dict):
    """Arrays for tuning: fit part vs validation blocks, both inside the training set."""
    df = load_table(cfg)
    train, _ = split_blocks(df, cfg["data"]["test_seed"])
    fit, val = split_blocks(train, cfg["data"]["val_seed"])
    classes = sorted(df["label"].unique())
    X_fit, y_fit, X_val, y_val, _ = make_arrays(fit, val, classes)
    return X_fit, y_fit, X_val, y_val, classes
