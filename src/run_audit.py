from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss

from src.models import build_model
from src.splits import FEATURE_COLS, get_splits, load_titanic


def evaluate_mode(df: pd.DataFrame, mode: str, seeds: list[int], models: list[str]):
    y = df["Survived"].to_numpy()
    X = df[FEATURE_COLS]
    subgroups = df["subgroup"].to_numpy()

    rows = []
    subgroup_rows = []

    for model_name in models:
        for seed in seeds:
            splits = get_splits(df, mode=mode, n_splits=5, seed=seed)
            oof_probs = np.zeros(len(df), dtype=float)

            for train_idx, val_idx in splits:
                model = build_model(model_name, seed=seed)
                model.fit(X.iloc[train_idx], y[train_idx])
                oof_probs[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]

            oof_pred = (oof_probs >= 0.5).astype(int)
            acc = accuracy_score(y, oof_pred)
            pr_auc = average_precision_score(y, oof_probs)
            brier = brier_score_loss(y, oof_probs)

            rows.append(
                {
                    "split_mode": mode,
                    "model": model_name,
                    "seed": seed,
                    "accuracy": acc,
                    "pr_auc": pr_auc,
                    "brier": brier,
                }
            )

            for sg in sorted(np.unique(subgroups)):
                mask = subgroups == sg
                subgroup_rows.append(
                    {
                        "split_mode": mode,
                        "model": model_name,
                        "seed": seed,
                        "subgroup": sg,
                        "n": int(mask.sum()),
                        "accuracy": accuracy_score(y[mask], oof_pred[mask]),
                        "brier": brier_score_loss(y[mask], oof_probs[mask]),
                    }
                )

    return pd.DataFrame(rows), pd.DataFrame(subgroup_rows)


def main():
    parser = argparse.ArgumentParser(description="Titanic group leakage & calibration audit.")
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--models", default="sex_rule,logreg,rf")
    parser.add_argument("--out-dir", default="logs")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_titanic(args.data)

    all_runs = []
    all_subgroups = []
    for mode in ("random", "group_ticket"):
        runs_df, sub_df = evaluate_mode(df, mode=mode, seeds=seeds, models=models)
        all_runs.append(runs_df)
        all_subgroups.append(sub_df)

    runs = pd.concat(all_runs, ignore_index=True)
    subgroups = pd.concat(all_subgroups, ignore_index=True)

    summary = (
        runs.groupby(["split_mode", "model"], as_index=False)
        .agg(
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            brier_mean=("brier", "mean"),
            brier_std=("brier", "std"),
        )
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    runs.to_csv(out_dir / "per_seed_runs.csv", index=False)

    sub_summary = (
        subgroups.groupby(["split_mode", "model", "subgroup", "n"], as_index=False)
        .agg(
            acc_mean=("accuracy", "mean"),
            brier_mean=("brier", "mean"),
        )
    )

    lines = [
        "=== OVERALL SUMMARY (5 SEEDS, OUT-OF-FOLD) ===",
        summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== SUBGROUP AUDIT (Sex x Pclass, MEAN ACROSS SEEDS) ===",
        sub_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
    ]
    report = "\n".join(lines)
    (out_dir / "subgroup_audit.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
