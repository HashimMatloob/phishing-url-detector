"""Step 2 (Batch B2): Evaluate B1 (Top 20 TLDs) + 6 domain text-shape features on validation."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from src.exp_b2_features import B2_SHAPE_FEATURE_NAMES, build_b2_dataframe
from src.exp_b2_splits import load_exp_b2_indices
from src.exp_b2_step2_b1 import evaluate_models_on_validation


# Previous kept version: B1 (Top 20 TLDs), seed=0 validation MLP scores.
PREV_KEEP_MLP_F1_05 = 0.7283
PREV_KEEP_MLP_F1_BEST = 0.7506


def audit_b2_shape_features(X_train_df, X_val_df, y_train, y_val, flag_threshold=0.85):
    """Print per-class mean/median and depth-1 DecisionTree metrics for the 6 B2 features."""
    bias_notes = {
        "host_entropy": "Note: longer or random phishing domains have higher entropy, though legitimate multi-word brands can too.",
        "vowel_ratio": "Note: random consonant strings (e.g., brt-rzc) lower vowel ratio, though abbreviations in PhiUSIIL can vary.",
        "max_consonant_run": "Note: random-looking DGA subdomains push consonant runs up, though some legit brand/acronym hosts also cluster consonants.",
        "max_digit_run": "Note: digit runs strongly reflect generated phishing subdomains vs. clean brand homepages in PhiUSIIL.",
        "token_count": "Note: PhiUSIIL phishing URLs contain more subdomains/hyphens while legitimate Tranco homepages stay shorter.",
        "max_token_length": "Note: reflects brand/keyword chunk length, which can differ between sampled homepages and phishing URLs.",
    }

    rows = []
    for col in B2_SHAPE_FEATURE_NAMES:
        legit_vals = X_train_df.loc[y_train == 0, col]
        phish_vals = X_train_df.loc[y_train == 1, col]

        tree = DecisionTreeClassifier(max_depth=1, random_state=0)
        tree.fit(X_train_df[[col]], y_train)
        val_pred = tree.predict(X_val_df[[col]])

        acc = float(accuracy_score(y_val, val_pred))
        rec = float(recall_score(y_val, val_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_val, val_pred, pos_label=1, zero_division=0))
        suspicious = acc >= flag_threshold or f1 >= flag_threshold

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
                "bias_note": bias_notes[col],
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

    X_tr = build_b2_dataframe(train_df, top20_tlds)
    X_va = build_b2_dataframe(val_df, top20_tlds)

    ver_df = evaluate_models_on_validation(
        X_tr, X_va, y_train, y_val, "B2 (B1-Top20 + Shape)", split_seed=0
    )
    ver_df.to_csv(results_dir / "exp_b2_b2_validation.csv", index=False)

    audit_df = audit_b2_shape_features(X_tr, X_va, y_train, y_val)
    audit_df.to_csv(results_dir / "exp_b2_b2_feature_audit.csv", index=False)

    print("=== Step 2 (Batch B2) Validation Results (Prev B1 MLP: 0.7283 @0.50 / 0.7506 @best) ===")
    print(ver_df.to_string(index=False))

    print("\n=== Batch B2 Single-Feature Audit (depth-1 tree on 8k val) ===")
    print(audit_df.to_string(index=False))

    mlp_row = ver_df[ver_df["model"] == "MLP"].iloc[0]
    gain_05 = float(mlp_row["f1_0_50"] - PREV_KEEP_MLP_F1_05)
    gain_best = float(mlp_row["f1_best"] - PREV_KEEP_MLP_F1_BEST)
    suspicious_count = int(audit_df["suspicious_flag"].sum())
    keep = (gain_best >= 0.01 or gain_05 >= 0.01) and (suspicious_count == 0)

    print(
        f"\nRule Check B2: MLP F1 gain vs B1 @0.50={gain_05:+.4f}, "
        f"@best={gain_best:+.4f}, suspicious_flags={suspicious_count} -> KEEP={keep}"
    )


if __name__ == "__main__":
    main()
