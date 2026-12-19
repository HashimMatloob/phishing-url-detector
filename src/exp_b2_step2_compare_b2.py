"""Step 2 (B1 vs B2-lite vs B2): 3-seed validation comparison on the same 32k/8k split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.exp_b2_features import (
    B2_LITE_SHAPE_FEATURE_NAMES,
    build_b1_dataframe,
    build_b2_dataframe,
    build_b2_lite_dataframe,
)
from src.exp_b2_splits import load_exp_b2_indices
from src.exp_b2_step2_b1 import evaluate_models_on_validation


def run_three_seed_validation(results_dir=Path("results"), seeds=(0, 1, 2)):
    """Compare B1, B2-lite, and B2 across 3 model seeds on the fixed 32k/8k split."""
    results_dir = Path(results_dir)
    with open(results_dir / "exp_b2_b1_top20_tlds.json", "r", encoding="utf-8") as fh:
        top20_tlds = json.load(fh)

    train_df, val_df, _ = load_exp_b2_indices(split_seed=0)
    y_train = train_df["is_phishing"].to_numpy()
    y_val = val_df["is_phishing"].to_numpy()

    candidates = [
        ("B1 (Top 20 TLDs)", build_b1_dataframe(train_df, top20_tlds), build_b1_dataframe(val_df, top20_tlds)),
        ("B2-lite (4 shape)", build_b2_lite_dataframe(train_df, top20_tlds), build_b2_lite_dataframe(val_df, top20_tlds)),
        ("B2 (6 shape)", build_b2_dataframe(train_df, top20_tlds), build_b2_dataframe(val_df, top20_tlds)),
    ]

    all_runs = []
    for label, X_tr, X_va in candidates:
        for seed in seeds:
            run_df = evaluate_models_on_validation(X_tr, X_va, y_train, y_val, label, split_seed=seed)
            run_df["seed"] = seed
            all_runs.append(run_df)

    per_seed_df = pd.concat(all_runs, ignore_index=True)
    per_seed_df.to_csv(results_dir / "exp_b2_b2_3seed_per_seed.csv", index=False)

    summary_rows = []
    for label, X_tr, _ in candidates:
        for model_name in ("Naive Bayes", "kNN", "MLP"):
            sub = per_seed_df[
                (per_seed_df["version"] == label) & (per_seed_df["model"] == model_name)
            ]
            summary_rows.append(
                {
                    "version": label,
                    "model": model_name,
                    "n_features": int(X_tr.shape[1]),
                    "f1_0_50_mean": round(float(np.mean(sub["f1_0_50"])), 4),
                    "f1_0_50_std": round(float(np.std(sub["f1_0_50"], ddof=1)), 4),
                    "f1_best_mean": round(float(np.mean(sub["f1_best"])), 4),
                    "f1_best_std": round(float(np.std(sub["f1_best"], ddof=1)), 4),
                    "prec_best_mean": round(float(np.mean(sub["prec_best"])), 4),
                    "rec_best_mean": round(float(np.mean(sub["rec_best"])), 4),
                    "best_thr_median": round(float(np.median(sub["best_thr"])), 2),
                    "train_time_s_mean": round(float(np.mean(sub["train_time_s"])), 3),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "exp_b2_b2_3seed_summary.csv", index=False)
    return per_seed_df, summary_df


def decide_kept_version(summary_df, results_dir=Path("results")):
    """Mechanically apply the keep rule: mean tuned MLP F1 >= B1 + 0.01 and 0 flags."""
    audit_df = pd.read_csv(results_dir / "exp_b2_b2_feature_audit.csv")
    b2_flags = int(audit_df["suspicious_flag"].sum())
    b2_lite_flags = int(
        audit_df[audit_df["feature"].isin(B2_LITE_SHAPE_FEATURE_NAMES)]["suspicious_flag"].sum()
    )

    mlp_sub = summary_df[summary_df["model"] == "MLP"].set_index("version")
    b1_f1 = float(mlp_sub.loc["B1 (Top 20 TLDs)", "f1_best_mean"])
    b2_lite_f1 = float(mlp_sub.loc["B2-lite (4 shape)", "f1_best_mean"])
    b2_f1 = float(mlp_sub.loc["B2 (6 shape)", "f1_best_mean"])

    b2_lite_gain = round(b2_lite_f1 - b1_f1, 4)
    b2_gain = round(b2_f1 - b1_f1, 4)

    b2_lite_pass = b2_lite_gain >= 0.01 and b2_lite_flags == 0
    b2_pass = b2_gain >= 0.01 and b2_flags == 0

    if b2_lite_pass and b2_pass:
        if b2_f1 > b2_lite_f1:
            winner = "B2 (6 shape)"
        else:
            # Tie or B2-lite higher -> choose simpler B2-lite.
            winner = "B2-lite (4 shape)"
    elif b2_pass:
        winner = "B2 (6 shape)"
    elif b2_lite_pass:
        winner = "B2-lite (4 shape)"
    else:
        winner = "B1 (Top 20 TLDs)"

    return {
        "b1_f1": b1_f1,
        "b2_lite_f1": b2_lite_f1,
        "b2_lite_gain": b2_lite_gain,
        "b2_lite_flags": b2_lite_flags,
        "b2_lite_pass": b2_lite_pass,
        "b2_f1": b2_f1,
        "b2_gain": b2_gain,
        "b2_flags": b2_flags,
        "b2_pass": b2_pass,
        "winner": winner,
    }


def main():
    per_seed_df, summary_df = run_three_seed_validation()
    print("=== 3-Seed Validation Comparison on Fixed 32k/8k Split (Seeds 0, 1, 2) ===")
    print(summary_df.to_string(index=False))

    print("\n=== MLP Per-Seed Tuned Validation F1 ===")
    mlp_seeds = per_seed_df[per_seed_df["model"] == "MLP"][
        ["version", "seed", "f1_0_50", "best_thr", "f1_best", "prec_best", "rec_best", "train_time_s"]
    ]
    print(mlp_seeds.to_string(index=False))

    decision = decide_kept_version(summary_df)
    print("\n=== Mechanical Keep Rule Result (mean tuned MLP F1 >= B1 + 0.01 & 0 flags) ===")
    print(f"B1 mean tuned F1:      {decision['b1_f1']:.4f}")
    print(
        f"B2-lite mean tuned F1: {decision['b2_lite_f1']:.4f} "
        f"(gain={decision['b2_lite_gain']:+.4f}, flags={decision['b2_lite_flags']}, PASS={decision['b2_lite_pass']})"
    )
    print(
        f"B2 (6 shape) tuned F1: {decision['b2_f1']:.4f} "
        f"(gain={decision['b2_gain']:+.4f}, flags={decision['b2_flags']}, PASS={decision['b2_pass']})"
    )
    print(f"SELECTED WINNER -> {decision['winner']}")


if __name__ == "__main__":
    main()
