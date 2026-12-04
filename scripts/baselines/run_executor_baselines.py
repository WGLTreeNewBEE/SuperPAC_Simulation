import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


PERIOD = "18-24"
THRESHOLD_GRID = np.arange(0.10, 0.91, 0.05)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {
        "total_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def choose_threshold(y_val, scores):
    best = None
    for threshold in THRESHOLD_GRID:
        pred = (scores >= threshold).astype(int)
        m = metrics(y_val, pred)
        specificity = m["tn"] / max(1, m["tn"] + m["fp"])
        balanced_accuracy = 0.5 * (m["recall"] + specificity)
        if best is None or balanced_accuracy > best["balanced_accuracy"]:
            best = {
                "threshold": float(threshold),
                "balanced_accuracy": float(balanced_accuracy),
                "metrics": m,
            }
    return best


def read_split(root, split):
    path = root / "data" / PERIOD / "pair_data" / f"{split}_pairs.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run build_pair_dataset.py first.")
    return pd.read_csv(path)


def read_pac_weights(root):
    path = root / "results" / PERIOD / "stage2_optimize" / "round_3" / "updated_weights.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run pac_training.py first.")
    cols = [
        "PAC_ID",
        "Investment_Weight",
        "Ideology_Weight",
        "Competitiveness_Weight",
    ]
    return pd.read_csv(path)[cols]


def add_executor_inputs(df, weights):
    df = df.merge(weights, on="PAC_ID", how="inner")
    for col in categorical_candidate_cols():
        df[col] = df[col].fillna("UNK").astype(str)
    for col in numeric_candidate_cols():
        df[col] = df[col].fillna(0).astype(float)
    df["simple_rule_score"] = df.apply(candidate_rule_score, axis=1)
    return df


def pac_weight_cols():
    return [
        "Investment_Weight",
        "Ideology_Weight",
        "Competitiveness_Weight",
    ]


def categorical_candidate_cols():
    return [
        "Candidate_Party",
        "Ideology_Type",
        "Candidate_Office",
        "District_level",
        "Type_of_election",
    ]


def numeric_candidate_cols():
    return [
        "Senior_member_of_Congress",
        "Major_Party",
    ]


def logistic_feature_cols():
    return pac_weight_cols() + numeric_candidate_cols() + categorical_candidate_cols()


def assert_allowed_inputs(feature_cols):
    forbidden = {
        "Candidate_ID",
        "Candidate_Name",
        "Candidate_District",
        "ideology_signal",
        "competitiveness_signal",
        "investment_signal",
        "simple_rule_score",
    }
    overlap = forbidden.intersection(feature_cols)
    if overlap:
        raise ValueError(
            "This validation must use only PAC weights and raw candidate-side fields. Forbidden columns: "
            + ", ".join(sorted(overlap))
        )


def district_rule_score(level):
    text = str(level).lower()
    if "toss" in text:
        return 1.0
    if "tilt" in text:
        return 0.7
    if "lean" in text:
        return 0.4
    return 0.0


def ideology_rule_score(ideology):
    text = str(ideology).lower()
    if "conservative" in text or "liberal" in text:
        return 0.6
    if "moderate" in text:
        return 0.4
    return 0.2


def investment_rule_score(row):
    senior = float(row.get("Senior_member_of_Congress", 0))
    major = float(row.get("Major_Party", 0))
    return 0.5 * min(max(senior, 0), 1) + 0.5 * min(max(major, 0), 1)


def candidate_rule_score(row):
    return float(
        row["Investment_Weight"] * investment_rule_score(row)
        + row["Ideology_Weight"] * ideology_rule_score(row.get("Ideology_Type", "UNK"))
        + row["Competitiveness_Weight"] * district_rule_score(row.get("District_level", "UNK"))
    )


def run_simple_rule(val_df, test_df):
    best = choose_threshold(val_df["label"].values, val_df["simple_rule_score"].values)
    test_scores = test_df["simple_rule_score"].values
    pred = (test_scores >= best["threshold"]).astype(int)
    return {
        "method": "simple_rule_with_candidate_info",
        "description": "Replace the LLM executor with a hand-written rule using only three PAC weights and raw candidate-side fields.",
        "input_columns": pac_weight_cols() + [
            "Ideology_Type",
            "District_level",
            "Senior_member_of_Congress",
            "Major_Party",
        ],
        "selected_threshold_on_val": best,
        "test_metrics": metrics(test_df["label"].values, pred),
    }, pred, test_scores


def run_simple_logistic(train_df, val_df, test_df):
    feature_cols = logistic_feature_cols()
    assert_allowed_inputs(feature_cols)
    numeric_cols = pac_weight_cols() + numeric_candidate_cols()
    categorical_cols = categorical_candidate_cols()

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    model.fit(train_df[feature_cols], train_df["label"])

    val_scores = model.predict_proba(val_df[feature_cols])[:, 1]
    best = choose_threshold(val_df["label"].values, val_scores)
    test_scores = model.predict_proba(test_df[feature_cols])[:, 1]
    pred = (test_scores >= best["threshold"]).astype(int)

    return {
        "method": "simple_logistic_with_candidate_info",
        "description": "Replace the LLM executor with a small logistic regression using only three PAC weights and raw candidate-side fields.",
        "features": feature_cols,
        "selected_threshold_on_val": best,
        "test_metrics": metrics(test_df["label"].values, pred),
    }, pred, test_scores


def read_llm_report(root):
    path = root / "results" / PERIOD / "stage3_test" / "FINAL_REPORT.json"
    if not path.exists():
        return None
    return load_json(path).get("metrics")


def print_one(name, m, llm_metrics=None):
    delta = ""
    if llm_metrics:
        delta = (
            f" | delta_acc={m['accuracy'] - llm_metrics['accuracy']:+.4f}"
            f" delta_f1={m['f1'] - llm_metrics['f1']:+.4f}"
        )
    print(
        f"{name}: acc={m['accuracy']:.4f} precision={m['precision']:.4f} "
        f"recall={m['recall']:.4f} f1={m['f1']:.4f}{delta}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument(
        "--output",
        default=None,
        help="Default: results/18-24/simple_executor_baselines",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_dir = (
        Path(args.output).resolve()
        if args.output
        else root / "results" / PERIOD / "simple_executor_baselines"
    )

    weights = read_pac_weights(root)
    train_df = add_executor_inputs(read_split(root, "train"), weights)
    val_df = add_executor_inputs(read_split(root, "val"), weights)
    test_df = add_executor_inputs(read_split(root, "test"), weights)

    rule_result, rule_pred, rule_score = run_simple_rule(val_df, test_df)
    logistic_result, logistic_pred, logistic_score = run_simple_logistic(
        train_df, val_df, test_df
    )

    llm_metrics = read_llm_report(root)
    summary = {
        "period": PERIOD,
        "purpose": "Reviewer response: verify whether the LLM executor can be replaced by a simple rule or a simpler model.",
        "llm_executor_stage3_test_metrics": llm_metrics,
        "baselines": [rule_result, logistic_result],
    }

    pred_df = test_df[
        [
            "PAC_ID",
            "Candidate_ID",
            "label",
            "Investment_Weight",
            "Ideology_Weight",
            "Competitiveness_Weight",
            "Candidate_Party",
            "Ideology_Type",
            "Candidate_Office",
            "District_level",
            "Type_of_election",
            "Senior_member_of_Congress",
            "Major_Party",
        ]
    ].copy()
    pred_df["simple_rule_score"] = rule_score
    pred_df["simple_rule_pred"] = rule_pred
    pred_df["simple_logistic_score"] = logistic_score
    pred_df["simple_logistic_pred"] = logistic_pred

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, output_dir / "summary.json")
    pred_df.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    print(f"18-24 LLM executor replacement validation")
    if llm_metrics:
        print_one("LLM_executor", llm_metrics)
    print_one("simple_rule_with_candidate_info", rule_result["test_metrics"], llm_metrics)
    print_one("simple_logistic_with_candidate_info", logistic_result["test_metrics"], llm_metrics)
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
