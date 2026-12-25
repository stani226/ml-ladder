from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = ["Age", "Fare", "SibSp", "Parch"]
CATEGORICAL_COLS = ["Sex", "Pclass", "Embarked"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def load_titanic(csv_path: str | Path = "data/train.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.copy()
    df["Ticket_group"] = df["Ticket"].fillna("MISSING_TICKET").astype(str).str.strip()
    df["subgroup"] = df["Sex"].astype(str) + "_P" + df["Pclass"].astype(str)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ]
    )


def get_splits(
    df: pd.DataFrame,
    mode: str = "group_ticket",
    n_splits: int = 5,
    seed: int = 42,
):
    X = df[FEATURE_COLS]
    y = df["Survived"].to_numpy()

    if mode == "random":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(X, y))
    if mode == "group_ticket":
        groups = df["Ticket_group"].to_numpy()
        splitter = GroupKFold(n_splits=n_splits)
        return list(splitter.split(X, y, groups=groups))
    raise ValueError(f"Unknown split mode: {mode!r}. Use 'random' or 'group_ticket'.")
