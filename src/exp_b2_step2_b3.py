"""Step 2 (Batch B3): Registered-domain robustness comparison on top of B1 (Top 20 TLDs)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from src.exp_b2_features import build_b1_dataframe, build_b3_dataframe
from src.exp_b2_splits import load_exp_b2_indices
from src.exp_b2_step2_b1 import evaluate_models_on_validation
from src.features import URLFeatureExtractor


TOLERANCE_F1 = 0.02


def audit_b3_features(X_train_df, X_val_df, y_train, y_val, cols, flag_threshold=0.85):
    """Compute per-class mean/median on train and depth-1 tree score on val for B3."""
    rows = []
    for col in cols:
        legit_vals = X_train_df.loc[y_train == 0, col]
        phish_vals = X_train_df.loc[y_train == 1, col]

        tree = DecisionTreeClassifier(max_depth=1, random_state=0)
        tree.fit(X_train_df[[col]], y_train)
        val_pred = tree.predict(X_val_df[[col]])

        acc = float(accuracy_score(y_val, val_pred))
        rec = float(recall_score(y_val, val_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_val, val_pred, pos_label=1, zero_division=0))
        suspicious = acc >= flag_threshold or f1 >= flag_threshold

        bias_note = (
            "Computed from registered domain only; PhiUSIIL class differences reflect "
            "domain/TLD composition rather than subdomain count."
        )
        rows.append(
            {
                "feature": col,
                "legit_mean": round(float(legit_vals.mean()), 4),
                "legit_median": round(float(legit_vals.median()), 4),
                "phish_mean": round(float(phish_vals.mean()), 4),
                "phish_median": round(float(phish_vals.median()), 4),
                "stump_acc": round(acc, 4),
                "stump_rec": round(rec, 4),
                "stump_f1": round(f1, 4),
                "suspicious_flag": suspicious,
                "bias_note": bias_note,
            }
        )
    return pd.DataFrame(rows)


def main():
    results_dir = Path("results")
    with open(results_dir / "exp_b2_b1_top20_tlds.json", "r", encoding="utf-8") as fh:
        top20_tlds = json.load(fh)

    train_df, val_df, _ = load_exp_b2_indices(split_seed=0)
    y_train = train_df["is_phishing"].to_numpy()
    y_val = val_df["is_phishing"].to_numpy()

    X_tr_b1 = build_b1_dataframe(train_df, top20_tlds)
    X_va_b1 = build_b1_dataframe(val_df, top20_tlds)

    X_tr_b3, train_reg_hosts = build_b3_dataframe(train_df, top20_tlds)
    X_va_b3, val_reg_hosts = build_b3_dataframe(val_df, top20_tlds)

    # Check how often registered-domain stripping actually shortened the host, and tld_other shares.
    train_changed = pd.Series(train_reg_hosts) != train_df["normalized_host"]
    val_changed = pd.Series(val_reg_hosts) != val_df["normalized_host"]
    print("=== Registered-Domain Stripping & tld_other Share ===")
    print(
        f"Train hosts shortened (had subdomain stripped): {int(train_changed.sum())} / {len(train_df)} "
        f"({train_changed.mean() * 100:.2f}% | legit={train_changed[y_train == 0].mean() * 100:.2f}%, "
        f"phish={train_changed[y_train == 1].mean() * 100:.2f}%)"
    )
    print(
        f"Val hosts shortened (had subdomain stripped):   {int(val_changed.sum())} / {len(val_df)} "
        f"({val_changed.mean() * 100:.2f}% | legit={val_changed[y_val == 0].mean() * 100:.2f}%, "
        f"phish={val_changed[y_val == 1].mean() * 100:.2f}%)"
    )
    print(
        f"tld_other share (B1 vs B3 train): B1={X_tr_b1['tld_other'].mean() * 100:.2f}% "
        f"| B3={X_tr_b3['tld_other'].mean() * 100:.2f}%"
    )
    print(
        f"tld_other share (B1 vs B3 val):   B1={X_va_b1['tld_other'].mean() * 100:.2f}% "
        f"| B3={X_va_b3['tld_other'].mean() * 100:.2f}% "
        f"(legit={X_va_b3.loc[y_val == 0, 'tld_other'].mean() * 100:.2f}%, "
        f"phish={X_va_b3.loc[y_val == 1, 'tld_other'].mean() * 100:.2f}%)"
    )

    # 3-seed validation comparison (B1 vs B3) on the same fixed 32k/8k split.
    seeds = (0, 1, 2)
    per_seed_rows = []
    for label, X_tr, X_va in (
        ("B1 (Full Host + Top20 TLDs)", X_tr_b1, X_va_b1),
        ("B3 (Registered Domain + Top20 TLDs)", X_tr_b3, X_va_b3),
    ):
        for seed in seeds:
            run_df = evaluate_models_on_validation(X_tr, X_va, y_train, y_val, label, split_seed=seed)
            run_df["seed"] = seed
            per_seed_rows.append(run_df)

    per_seed_df = pd.concat(per_seed_rows, ignore_index=True)
    per_seed_df.to_csv(results_dir / "exp_b2_b3_3seed_per_seed.csv", index=False)

    summary_rows = []
    for label in ("B1 (Full Host + Top20 TLDs)", "B3 (Registered Domain + Top20 TLDs)"):
        for model_name in ("Naive Bayes", "kNN", "MLP"):
            sub = per_seed_df[
                (per_seed_df["version"] == label) & (per_seed_df["model"] == model_name)
            ]
            summary_rows.append(
                {
                    "version": label,
                    "model": model_name,
                    "n_features": int(X_tr_b3.shape[1]),
                    "prec_0_50_mean": round(float(np.mean(sub["prec_0_50"])), 4),
                    "rec_0_50_mean": round(float(np.mean(sub["rec_0_50"])), 4),
                    "f1_0_50_mean": round(float(np.mean(sub["f1_0_50"])), 4),
                    "f1_0_50_std": round(float(np.std(sub["f1_0_50"], ddof=1)), 4),
                    "best_thr_median": round(float(np.median(sub["best_thr"])), 2),
                    "prec_best_mean": round(float(np.mean(sub["prec_best"])), 4),
                    "rec_best_mean": round(float(np.mean(sub["rec_best"])), 4),
                    "f1_best_mean": round(float(np.mean(sub["f1_best"])), 4),
                    "f1_best_std": round(float(np.std(sub["f1_best"], ddof=1)), 4),
                    "train_time_s_mean": round(float(np.mean(sub["train_time_s"])), 3),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "exp_b2_b3_validation.csv", index=False)

    print("\n=== Step 2 (Batch B3) 3-Seed Validation Comparison (32k train / 8k val) ===")
    print(summary_df.to_string(index=False))

    # Single-feature audit of the 9 registered-domain base features (TLD columns were audited in B1).
    audit_cols = list(URLFeatureExtractor.HOST_FEATURE_NAMES) + ["tld_other"]
    audit_df = audit_b3_features(X_tr_b3, X_va_b3, y_train, y_val, audit_cols)
    audit_df.to_csv(results_dir / "exp_b2_b3_feature_audit.csv", index=False)
    print("\n=== Batch B3 Feature Audit (Registered Domain Features on 8k val) ===")
    print(audit_df.to_string(index=False))

    mlp_b1 = summary_df[
        (summary_df["version"] == "B1 (Full Host + Top20 TLDs)") & (summary_df["model"] == "MLP")
    ].iloc[0]
    mlp_b3 = summary_df[
        (summary_df["version"] == "B3 (Registered Domain + Top20 TLDs)") & (summary_df["model"] == "MLP")
    ].iloc[0]

    delta_05 = float(mlp_b3["f1_0_50_mean"] - mlp_b1["f1_0_50_mean"])
    delta_best = float(mlp_b3["f1_best_mean"] - mlp_b1["f1_best_mean"])
    within_tolerance = abs(delta_best) <= TOLERANCE_F1
    suspicious_count = int(audit_df["suspicious_flag"].sum())

    print("\n=== B3 Robustness & Tolerance Check (tolerance = 0.02) ===")
    print(f"MLP B1 mean tuned F1: {mlp_b1['f1_best_mean']:.4f} | B3 mean tuned F1: {mlp_b3['f1_best_mean']:.4f}")
    print(f"Delta @0.50: {delta_05:+.4f} | Delta @best: {delta_best:+.4f}")
    print(
        f"Within 0.02 tolerance? {within_tolerance} | Suspicious flags: {suspicious_count}"
    )


if __name__ == "__main__":
    main()
