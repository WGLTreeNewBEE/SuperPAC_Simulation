import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

DATA_ROOT = str(Path(__file__).resolve().parents[2])
PERIOD_TO_RUN = "18-24" 

THRESHOLD_GRID = np.arange(0.10, 0.91, 0.05)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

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
        "fn": fn
    }


def pretty_print_metrics(name, metrics):
    print(f"\n[{name}]")
    print(f"  Acc : {metrics['accuracy']:.4f}")
    print(f"  Prec: {metrics['precision']:.4f}")
    print(f"  Rec : {metrics['recall']:.4f}")
    print(f"  F1  : {metrics['f1']:.4f}")
    print(f"  TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}")


def load_pair_data(period):
    pair_dir = os.path.join(DATA_ROOT, "data", period, "pair_data")
    train_csv = os.path.join(pair_dir, "train_pairs.csv")
    val_csv = os.path.join(pair_dir, "val_pairs.csv")
    test_csv = os.path.join(pair_dir, "test_pairs.csv")


    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    return train_df, val_df, test_df


def get_feature_columns(df):
    num_cols = []
    cat_cols = [
        "Candidate_Party",
        "Ideology_Type",
        "District_level",
        "Candidate_Office",
    ]

    num_cols = [c for c in num_cols if c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns]
    return num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNK")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )


def ensure_two_classes(y, split_name):
    uniq = np.unique(y)
    if len(uniq) < 2:
        raise ValueError(f"{split_name} only has one class: {uniq}.")


def choose_best_threshold_on_val(y_val, scores, grid=None):
    if grid is None:
        grid = np.arange(0.10, 0.91, 0.05)

    best_thr = 0.5
    best_bal_acc = -1.0
    best_metrics = None

    for thr in grid:
        pred = (scores >= thr).astype(int)
        metrics = calculate_metrics(y_val, pred)

        tpr = metrics["recall"]
        tnr = metrics["tn"] / max(1, (metrics["tn"] + metrics["fp"]))
        bal_acc = 0.5 * (tpr + tnr)

        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            best_thr = float(thr)
            best_metrics = metrics

    return {
        "threshold": best_thr,
        "balanced_accuracy": float(best_bal_acc),
        "metrics": best_metrics,
        "selection_mode": "balanced_accuracy"
    }


def run_logistic(train_df, val_df, test_df, out_dir):
    num_cols, cat_cols = get_feature_columns(train_df)

    X_train = train_df[num_cols + cat_cols]
    y_train = train_df["label"].values
    X_val = val_df[num_cols + cat_cols]
    y_val = val_df["label"].values
    X_test = test_df[num_cols + cat_cols]
    y_test = test_df["label"].values

    ensure_two_classes(y_train, "train")
    ensure_two_classes(y_val, "val")

    clf = Pipeline(steps=[
        ("preprocessor", build_preprocessor(num_cols, cat_cols)),
        ("model", LogisticRegression(max_iter=500, random_state=42))
    ])

    clf.fit(X_train, y_train)

    val_prob = clf.predict_proba(X_val)[:, 1]
    best_info = choose_best_threshold_on_val(y_val, val_prob, grid=THRESHOLD_GRID)
    best_thr = best_info["threshold"]

    test_prob = clf.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_thr).astype(int)
    metrics = calculate_metrics(y_test, test_pred)

    pred_df = test_df[["PAC_ID", "Candidate_ID", "label"]].copy()
    pred_df["method"] = "logistic"
    pred_df["score"] = test_prob
    pred_df["pred"] = test_pred

    save_json(
        {
            "selected_on": "val",
            "selection_mode": best_info["selection_mode"],
            "threshold": best_thr,
            "val_balanced_accuracy": best_info["balanced_accuracy"],
            "val_metrics_at_selected_threshold": best_info["metrics"],
            "test_metrics": metrics,
            "features": cat_cols
        },
        os.path.join(out_dir, "logistic_metrics.json")
    )
    return metrics, pred_df


def run_xgboost_or_gbdt(train_df, val_df, test_df, out_dir):
    num_cols, cat_cols = get_feature_columns(train_df)

    X_train = train_df[num_cols + cat_cols]
    y_train = train_df["label"].values
    X_val = val_df[num_cols + cat_cols]
    y_val = val_df["label"].values
    X_test = test_df[num_cols + cat_cols]
    y_test = test_df["label"].values

    ensure_two_classes(y_train, "train")
    ensure_two_classes(y_val, "val")

    if HAS_XGBOOST:
        model = XGBClassifier(
            n_estimators=50,
            max_depth=2,
            learning_rate=0.15,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        )
        method_name = "xgboost"
    else:
        model = GradientBoostingClassifier(
            n_estimators=50,
            learning_rate=0.15,
            max_depth=2,
            random_state=42
        )
        method_name = "gbdt_fallback"

    clf = Pipeline(steps=[
        ("preprocessor", build_preprocessor(num_cols, cat_cols)),
        ("model", model)
    ])

    clf.fit(X_train, y_train)

    val_prob = clf.predict_proba(X_val)[:, 1]
    best_info = choose_best_threshold_on_val(y_val, val_prob, grid=THRESHOLD_GRID)
    best_thr = best_info["threshold"]

    test_prob = clf.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_thr).astype(int)
    metrics = calculate_metrics(y_test, test_pred)

    pred_df = test_df[["PAC_ID", "Candidate_ID", "label"]].copy()
    pred_df["method"] = method_name
    pred_df["score"] = test_prob
    pred_df["pred"] = test_pred

    save_json(
        {
            "selected_on": "val",
            "selection_mode": best_info["selection_mode"],
            "threshold": best_thr,
            "val_balanced_accuracy": best_info["balanced_accuracy"],
            "val_metrics_at_selected_threshold": best_info["metrics"],
            "test_metrics": metrics,
            "features": cat_cols
        },
        os.path.join(out_dir, f"{method_name}_metrics.json")
    )
    return method_name, metrics, pred_df


def party_score(candidate_party):
    s = str(candidate_party).strip().upper()
    if s in ["REP", "DEM"]:
        return 0.6
    elif s == "IND":
        return 0.3
    return 0.1


def ideology_score(ideology_type):
    s = str(ideology_type).strip().lower()
    if "conservative" in s or "liberal" in s:
        return 0.5
    elif "moderate" in s:
        return 0.3
    return 0.1


def district_score(level):
    s = str(level).strip().lower()
    if "toss-up" in s:
        return 1.0
    elif "tilt" in s:
        return 0.5
    elif "lean" in s:
        return 0.2
    else:
        return 0.0


def office_score(office):
    s = str(office).strip().upper()
    if s == "S":
        return 0.4
    elif s == "H":
        return 0.3
    elif s == "P":
        return 0.2
    return 0.1


def rule_score_one_row(row):
    d = district_score(row.get("District_level", "UNK"))
    p = party_score(row.get("Candidate_Party", "UNK"))
    i = ideology_score(row.get("Ideology_Type", "UNK"))
    o = office_score(row.get("Candidate_Office", "UNK"))

    score = 0.5 * d + 0.2 * p + 0.2 * i + 0.1 * o
    return float(score)


def run_rule_only(train_df, val_df, test_df, out_dir):
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    ensure_two_classes(y_val, "val")

    val_scores = val_df.apply(rule_score_one_row, axis=1).values
    best_info = choose_best_threshold_on_val(y_val, val_scores, grid=THRESHOLD_GRID)
    best_thr = best_info["threshold"]

    test_scores = test_df.apply(rule_score_one_row, axis=1).values
    test_pred = (test_scores >= best_thr).astype(int)
    metrics = calculate_metrics(y_test, test_pred)

    pred_df = test_df[["PAC_ID", "Candidate_ID", "label"]].copy()
    pred_df["method"] = "rule_only"
    pred_df["score"] = test_scores
    pred_df["pred"] = test_pred

    save_json(
        {
            "selected_on": "val",
            "selection_mode": best_info["selection_mode"],
            "threshold": best_thr,
            "val_balanced_accuracy": best_info["balanced_accuracy"],
            "val_metrics_at_selected_threshold": best_info["metrics"],
            "test_metrics": metrics,
            "features": ["Candidate_Party", "Ideology_Type", "District_level", "Candidate_Office"]
        },
        os.path.join(out_dir, "rule_only_metrics.json")
    )
    return metrics, pred_df


def main():
    period = PERIOD_TO_RUN
    train_df, val_df, test_df = load_pair_data(period)

    out_dir = os.path.join(DATA_ROOT, "results", period, "ml_rule_baselines")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"RUN ML + RULE BASELINES | period={period}")
    print(f"{'='*60}")

    results = {}
    pred_list = []

    try:
        logistic_metrics, logistic_pred = run_logistic(train_df, val_df, test_df, out_dir)
        pretty_print_metrics("Logistic Regression", logistic_metrics)
        results["logistic"] = logistic_metrics
        pred_list.append(logistic_pred)
    except Exception as e:
        print(f"\n[Logistic Regression] skipped: {e}")

    try:
        xgb_name, xgb_metrics, xgb_pred = run_xgboost_or_gbdt(train_df, val_df, test_df, out_dir)
        pretty_print_metrics(xgb_name, xgb_metrics)
        results[xgb_name] = xgb_metrics
        pred_list.append(xgb_pred)
    except Exception as e:
        print(f"\n[XGBoost/GBDT] skipped: {e}")

    try:
        rule_metrics, rule_pred = run_rule_only(train_df, val_df, test_df, out_dir)
        pretty_print_metrics("Rule-only", rule_metrics)
        results["rule_only"] = rule_metrics
        pred_list.append(rule_pred)
    except Exception as e:
        print(f"\n[Rule-only] skipped: {e}")

    if pred_list:
        all_pred = pd.concat(pred_list, axis=0, ignore_index=True)
        all_pred.to_csv(os.path.join(out_dir, "all_predictions.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "period": period,
        "threshold_selection": {
            "grid": [float(x) for x in THRESHOLD_GRID],
            "criterion": "balanced_accuracy_on_val"
        },
        "results": results
    }
    save_json(summary, os.path.join(out_dir, "summary.json"))

    print(f"\n[DONE] Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
