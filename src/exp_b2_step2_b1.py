"""Step 2 (Batch B1): Evaluate 9 host features + Top-N one-hot TLDs on validation."""

import json
from pathlib import Path
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from src.exp_b2_features import build_b1_dataframe, select_top_tlds
from src.exp_b2_splits import load_exp_b2_indices, scale_train_val
from src.exp_b2_thresholds import THRESHOLDS, sweep_thresholds_for_model
from src.models import ModelTrainer


# Baseline MLP validation scores from Step 1 (9 features, seed=0).
BASELINE_MLP_F1_AT_05 = 0.7029
BASELINE_MLP_F1_BEST = 0.7131


def evaluate_models_on_validation(X_train_df, X_val_df, y_train, y_val, version_label, split_seed=0):
    """Train NB, kNN, and MLP on 32k train and score @ 0.50 and @ best val threshold."""
    X_train_s, X_val_s, _ = scale_train_val(X_train_df, X_val_df)
    trainer = ModelTrainer(feature_names=list(X_train_df.columns))
    models = trainer.build_models(random_state=split_seed)

    rows = []
    for model_name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train_s, y_train)
        train_time_s = time.perf_counter() - t0

        class1_idx = list(model.classes_).index(1)
        probs = model.predict_proba(X_val_s)[:, class1_idx]
        sweep_df = sweep_thresholds_for_model(model_name, y_val, probs, thresholds=THRESHOLDS)

        row_05 = sweep_df[sweep_df["threshold"] == 0.50].iloc[0]
        best_row = sweep_df.assign(dist=(sweep_df["threshold"] - 0.50).abs()).sort_values(
            by=["f1", "recall", "dist"], ascending=[False, False, True]
        ).iloc[0]

        rows.append(
            {
                "version": version_label,
                "model": model_name,
                "n_features": X_train_df.shape[1],
                "train_time_s": round(train_time_s, 3),
                "prec_0_50": float(row_05["precision"]),
                "rec_0_50": float(row_05["recall"]),
                "f1_0_50": float(row_05["f1"]),
                "best_thr": float(best_row["threshold"]),
                "prec_best": float(best_row["precision"]),
                "rec_best": float(best_row["recall"]),
                "f1_best": float(best_row["f1"]),
            }
        )
    return pd.DataFrame(rows)


def audit_new_features(X_train_df, X_val_df, y_train, y_val, new_cols, flag_threshold=0.85):
    """Compute per-class mean/median on train and depth-1 DecisionTree score on validation."""
    rows = []
    for col in new_cols:
        legit_vals = X_train_df.loc[y_train == 0, col]
        phish_vals = X_train_df.loc[y_train == 1, col]

        tree = DecisionTreeClassifier(max_depth=1, random_state=0)
        tree.fit(X_train_df[[col]], y_train)
        val_pred = tree.predict(X_val_df[[col]])

        acc = float(accuracy_score(y_val, val_pred))
        rec = float(recall_score(y_val, val_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_val, val_pred, pos_label=1, zero_division=0))
        suspicious = acc >= flag_threshold or f1 >= flag_threshold

        # Short plain-language collection-bias reminder for TLD columns.
        if col == "tld_other":
            bias_note = "Warning: rare/country TLDs vary between Tranco legit sites and phishing feeds."
        else:
            bias_note = "Warning: TLD mix reflects how PhiUSIIL sampled popular legit sites vs. phishing feeds."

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
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, _ = load_exp_b2_indices(split_seed=0)
    y_train = train_df["is_phishing"].to_numpy()
    y_val = val_df["is_phishing"].to_numpy()

    all_version_tables = []
    chosen_top_n = None
    best_b1_mlp_f1 = -1.0

    for top_n in (10, 20):
        top_tlds = select_top_tlds(train_df["normalized_host"], top_n=top_n)
        with open(results_dir / f"exp_b2_b1_top{top_n}_tlds.json", "w", encoding="utf-8") as fh:
            json.dump(top_tlds, fh, indent=2)

        X_tr = build_b1_dataframe(train_df, top_tlds)
        X_va = build_b1_dataframe(val_df, top_tlds)
        new_cols = [f"tld_{t}" for t in top_tlds] + ["tld_other"]

        label = f"B1 (Top {top_n} TLDs)"
        ver_df = evaluate_models_on_validation(X_tr, X_va, y_train, y_val, label, split_seed=0)
        all_version_tables.append(ver_df)

        audit_df = audit_new_features(X_tr, X_va, y_train, y_val, new_cols)
        audit_df.to_csv(results_dir / f"exp_b2_b1_top{top_n}_feature_audit.csv", index=False)

        mlp_row = ver_df[ver_df["model"] == "MLP"].iloc[0]
        any_suspicious = bool(audit_df["suspicious_flag"].any())

        print(f"\n=== {label} Top TLDs (from 32k train only) ===")
        print(", ".join(top_tlds))
        print(f"\n=== {label} Single-Feature Audit (depth-1 tree on 8k val) ===")
        print(audit_df.to_string(index=False))

        if mlp_row["f1_best"] > best_b1_mlp_f1 and not any_suspicious:
            best_b1_mlp_f1 = float(mlp_row["f1_best"])
            chosen_top_n = top_n

    combined_df = pd.concat(all_version_tables, ignore_index=True)
    combined_df.to_csv(results_dir / "exp_b2_b1_validation.csv", index=False)

    print("\n=== Step 2 (Batch B1) Validation Results (Baseline MLP: 0.7029 @0.50 / 0.7131 @best) ===")
    print(combined_df.to_string(index=False))

    # Apply selection rule: keep batch only if MLP val F1 improves by >= 0.01 AND no feature flagged suspicious.
    for top_n in (10, 20):
        sub_mlp = combined_df[
            (combined_df["version"] == f"B1 (Top {top_n} TLDs)") & (combined_df["model"] == "MLP")
        ].iloc[0]
        audit_sub = pd.read_csv(results_dir / f"exp_b2_b1_top{top_n}_feature_audit.csv")
        has_flag = bool(audit_sub["suspicious_flag"].any())
        gain_05 = sub_mlp["f1_0_50"] - BASELINE_MLP_F1_AT_05
        gain_best = sub_mlp["f1_best"] - BASELINE_MLP_F1_BEST
        keep = (gain_best >= 0.01 or gain_05 >= 0.01) and (not has_flag)
        print(
            f"\nRule Check B1 (N={top_n}): MLP F1 gain @0.50={gain_05:+.4f}, "
            f"@best={gain_best:+.4f}, suspicious_flags={int(audit_sub['suspicious_flag'].sum())} -> KEEP={keep}"
        )


if __name__ == "__main__":
    main()
