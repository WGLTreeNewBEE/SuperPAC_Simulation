import os
import json
import copy
import random
import sys
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "simulation"))
from pac_training import train_from_csv, predict_weights_to_df
from pac_simulation import run_simulation_full
from optimize import optimize_rule_matrix_dual


DATA_ROOT = str(PROJECT_ROOT)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-4o-mini"

PERIOD = "18-24"

#"prior", "earlystop", "both"
RUN_MODE = "both"

NUM_OPT_ROUNDS = 10
DEFAULT_EARLY_STOP_PATIENCE = 2
DEFAULT_MIN_IMPROVEMENT = 0.01

INIT_EPOCHS = 200
INIT_BATCH_SIZE = 16
RETRAIN_EPOCHS = 100
RETRAIN_BATCH_SIZE = 8
LEARNING_RATE = 3e-4

DEFAULT_RULE = {
    "Investment": [1.0, 0.4, 0.4, 0.6, 0.6, 0.8],
    "Ideology": [0.4, 1.0, 0.6, 0.6, 0.4, 0.2],
    "Competitiveness": [0.4, 0.4, 1.0, 0.8, 0.6, 0.2],
}


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def make_uniform_rule(val: float = 0.5) -> Dict[str, List[float]]:
    return {
        "Investment": [val] * 6,
        "Ideology": [val] * 6,
        "Competitiveness": [val] * 6,
    }


def make_perturbed_rule(rule: Dict[str, List[float]], noise: float = 0.1, seed: int = 42) -> Dict[str, List[float]]:
    rng = random.Random(seed)
    new_rule = {}
    for k, arr in rule.items():
        new_rule[k] = [round(clip01(v + rng.uniform(-noise, noise)), 2) for v in arr]
    return new_rule


def ensure_exists(path: str, name: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} file missing: {path}")


def save_json(obj: Dict[str, Any], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def summarize_result(tag: str, result: Dict[str, Any]):
    print(f"\n[{tag}]")
    print(f"  best_round : {result['best_round']}")
    print(f"  stop_round : {result['stop_round']}")
    print(f"  best_val_f1: {result['best_val_f1']:.4f}")
    if result["val_history"]:
        last = result["val_history"][-1]
        print(f"  last_val_f1: {last['f1']:.4f}")
        print(f"  last_val_p : {last['precision']:.4f}")
        print(f"  last_val_r : {last['recall']:.4f}")
        print(f"  last_val_a : {last['accuracy']:.4f}")


def run_single_period_val_only(
    period: str,
    tag: str,
    init_rule: Dict[str, List[float]],
    min_improvement: float,
    early_stop_patience: int,
    disable_early_stop: bool = False,
) -> Dict[str, Any]:
    print(f"\n{'=' * 80}")
    print(f"RUNNING PERIOD={period} | TAG={tag}")
    print(f"min_improvement={min_improvement}, patience={early_stop_patience}, disable_early_stop={disable_early_stop}")
    print(f"{'=' * 80}")

    base = os.path.join(DATA_ROOT, "data", period)
    train_json = os.path.join(base, "train.json")
    val_json = os.path.join(base, "val.json")
    feature_csv = os.path.join(DATA_ROOT, f"pac_features_{period}.csv")

    ensure_exists(train_json, "Train")
    ensure_exists(val_json, "Val")
    ensure_exists(feature_csv, "Feature CSV")

    results_dir = os.path.join(DATA_ROOT, "results", period, f"sensitivity_{tag}")
    os.makedirs(results_dir, exist_ok=True)

    print("\n[Stage 1] Initial training")
    stage1_dir = os.path.join(results_dir, "stage1_train")
    os.makedirs(stage1_dir, exist_ok=True)

    model, df_train, _ = train_from_csv(
        csv_file_path=feature_csv,
        rule_matrix=copy.deepcopy(init_rule),
        epochs=INIT_EPOCHS,
        batch_size=INIT_BATCH_SIZE,
        learning_rate=LEARNING_RATE
    )

    df_weights = predict_weights_to_df(model, df_train)
    weights_csv = os.path.join(stage1_dir, "initial_pac_weights.csv")
    df_weights.to_csv(weights_csv, index=False)

    print("\n[Stage 2] Validation optimization")
    stage2_dir = os.path.join(results_dir, "stage2_optimize")
    os.makedirs(stage2_dir, exist_ok=True)

    current_rule = copy.deepcopy(init_rule)
    best_rule = copy.deepcopy(init_rule)
    best_f1 = -1.0
    best_round = 0
    patience = 0
    stop_round = 0
    val_history = []

    for r in range(1, NUM_OPT_ROUNDS + 1):
        stop_round = r
        round_dir = os.path.join(stage2_dir, f"round_{r}")
        os.makedirs(round_dir, exist_ok=True)

        print(f"\n  [Round {r}/{NUM_OPT_ROUNDS}] Simulating on validation set...")

        sim_res = run_simulation_full(
            extracted_data_path=val_json,
            weights_csv_path=weights_csv,
            output_dir=round_dir,
            openai_api_key=OPENAI_API_KEY,
            model_name=MODEL_NAME,
            temperature=0.0
        )

        cur_metrics = sim_res["metrics"]
        cur_f1 = float(cur_metrics["f1"])
        val_history.append({
            "round": r,
            "f1": cur_f1,
            "precision": float(cur_metrics["precision"]),
            "recall": float(cur_metrics["recall"]),
            "accuracy": float(cur_metrics["accuracy"])
        })

        print(
            f"    Val F1={cur_f1:.4f} | "
            f"P={cur_metrics['precision']:.4f} | "
            f"R={cur_metrics['recall']:.4f} | "
            f"Acc={cur_metrics['accuracy']:.4f}"
        )

        if cur_f1 > best_f1 + min_improvement:
            best_f1 = cur_f1
            best_rule = copy.deepcopy(current_rule)
            best_round = r
            patience = 0
            print(f"    New best validation F1: {best_f1:.4f}")
        else:
            if not disable_early_stop:
                patience += 1
                print(f"    No significant improvement. patience={patience}/{early_stop_patience}")
                if patience >= early_stop_patience:
                    print("    Early stop triggered.")
                    break
            else:
                print("    No significant improvement. Continue (early stop disabled).")

        if sim_res["false_negatives"] or sim_res["false_positives"]:
            current_rule = optimize_rule_matrix_dual(
                sim_res["false_negatives"],
                sim_res["false_positives"],
                current_rule,
                round_num=r
            )

            save_json(current_rule, os.path.join(round_dir, "rule_matrix.json"))

            model, _, _ = train_from_csv(
                csv_file_path=feature_csv,
                rule_matrix=current_rule,
                epochs=RETRAIN_EPOCHS,
                batch_size=RETRAIN_BATCH_SIZE,
                learning_rate=LEARNING_RATE
            )

            df_weights = predict_weights_to_df(model, df_train)
            weights_csv = os.path.join(round_dir, "updated_weights.csv")
            df_weights.to_csv(weights_csv, index=False)
        else:
            print("    No FN/FP found, stop optimization.")
            break

    save_json(best_rule, os.path.join(stage2_dir, "best_rule_matrix.json"))

    result = {
        "tag": tag,
        "period": period,
        "init_rule": init_rule,
        "min_improvement": min_improvement,
        "early_stop_patience": early_stop_patience,
        "disable_early_stop": disable_early_stop,
        "best_round": best_round,
        "stop_round": stop_round,
        "best_val_f1": best_f1,
        "val_history": val_history,
    }

    save_json(result, os.path.join(results_dir, "summary_val_only.json"))
    summarize_result(tag, result)
    return result


def run_prior_sensitivity():
    print("\n" + "#" * 100)
    print("PRIOR INITIALIZATION SENSITIVITY (VAL ONLY)")
    print("#" * 100)

    configs = {
        "prior_original": copy.deepcopy(DEFAULT_RULE),
        "prior_uniform": make_uniform_rule(0.5),
    }

    all_results = {}

    for tag, init_rule in configs.items():
        result = run_single_period_val_only(
            period=PERIOD,
            tag=tag,
            init_rule=init_rule,
            min_improvement=DEFAULT_MIN_IMPROVEMENT,
            early_stop_patience=DEFAULT_EARLY_STOP_PATIENCE,
            disable_early_stop=True, 
        )
        all_results[tag] = result

    save_path = os.path.join(DATA_ROOT, "results", PERIOD, f"sensitivity_prior_val_{PERIOD}.json")
    save_json(all_results, save_path)
    print(f"\n✅ Saved prior sensitivity results to: {save_path}")

def run_earlystop_sensitivity():
    print("\n" + "#" * 100)
    print("EARLY-STOP SENSITIVITY (VAL ONLY, PATIENCE)")
    print("#" * 100)

    configs = [
        {"tag": "earlystop_patience_2", "min_improvement": DEFAULT_MIN_IMPROVEMENT, "patience": 2},
        {"tag": "earlystop_patience_3", "min_improvement": DEFAULT_MIN_IMPROVEMENT, "patience": 3},
        {"tag": "earlystop_patience_5", "min_improvement": DEFAULT_MIN_IMPROVEMENT, "patience": 5},
    ]

    all_results = {}

    for cfg in configs:
        result = run_single_period_val_only(
            period=PERIOD,
            tag=cfg["tag"],
            init_rule=copy.deepcopy(DEFAULT_RULE),   
            min_improvement=cfg["min_improvement"], 
            early_stop_patience=cfg["patience"],    
            disable_early_stop=False,         
        )
        all_results[cfg["tag"]] = result

    save_path = os.path.join(DATA_ROOT, "results", PERIOD, f"sensitivity_earlystop_val_{PERIOD}.json")
    save_json(all_results, save_path)
    print(f"\n✅ Saved early-stop sensitivity results to: {save_path}")


if __name__ == "__main__":
    print(f"Running validation-only sensitivity analysis on period: {PERIOD}")
    print(f"RUN_MODE = {RUN_MODE}")

    if RUN_MODE == "prior":
        run_prior_sensitivity()
    elif RUN_MODE == "earlystop":
        run_earlystop_sensitivity()
    elif RUN_MODE == "both":
        run_prior_sensitivity()
        run_earlystop_sensitivity()
    else:
        raise ValueError("RUN_MODE must be one of: 'prior', 'earlystop', 'both'")

    print("\n✅ Validation-only sensitivity analysis completed.")
