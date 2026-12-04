import os, json, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "simulation"))
from pac_training import train_from_csv, predict_weights_to_df
from pac_simulation import run_simulation_full
from optimize import optimize_rule_matrix_dual
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

DATA_ROOT = str(PROJECT_ROOT)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-4o-mini"

PERIODS = ["18-24"] # or 10-16

NUM_OPT_ROUNDS = 10
EARLY_STOP_PATIENCE = 2
MIN_IMPROVEMENT = 0.01

def plot_confusion_matrix(metrics, path, title):
    cm = np.array([[metrics['tp'], metrics['fn']], [metrics['fp'], metrics['tn']]])
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predict YES', 'Predict NO'],
                yticklabels=['Actual YES', 'Actual NO'])
    plt.title(title); plt.tight_layout()
    plt.savefig(path, dpi=200); plt.close()

def save_final_report(metrics, path, period):
    report = {
        "period": period,
        "metrics": {k: round(v,4) if isinstance(v,float) else v for k,v in metrics.items()},
        "summary": f"F1={metrics['f1']:.4f} | Prec={metrics['precision']:.4f} | Rec={metrics['recall']:.4f} | Acc={metrics['accuracy']:.4f}"
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

def run_single_period(period):
    print(f"\n{'='*60}")
    print(f"🚀 STARTING FULL PIPELINE FOR PERIOD: {period}")
    print(f"   Train → Val Optimization → Test Evaluation (ALL IN {period})")
    print(f"{'='*60}")
    
    base = os.path.join(DATA_ROOT, "data", period)
    TRAIN_JSON = os.path.join(base, "train.json")
    VAL_JSON = os.path.join(base, "val.json")
    TEST_JSON = os.path.join(base, "test.json")
    FEATURE_CSV = os.path.join(DATA_ROOT, f"pac_features_{period}.csv") 
    
    for name, path in [("Train", TRAIN_JSON), ("Val", VAL_JSON), ("Test", TEST_JSON), ("Features", FEATURE_CSV)]:
        if not os.path.exists(path):
            return False
    
    RESULTS_DIR = os.path.join(DATA_ROOT, "results", period)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    stage1_dir = os.path.join(RESULTS_DIR, "stage1_train")
    os.makedirs(stage1_dir, exist_ok=True)
    
    model, df_train, _ = train_from_csv(
        csv_file_path=FEATURE_CSV,
        rule_matrix={
            "Investment": [1.0, 0.4, 0.4, 0.6, 0.6, 0.8],
            "Ideology": [0.4, 1.0, 0.6, 0.6, 0.4, 0.2],
            "Competitiveness": [0.4, 0.4, 1.0, 0.8, 0.6, 0.2],
        },
        epochs=200,
        batch_size=16,
        learning_rate=3e-4
    )
    
    df_weights = predict_weights_to_df(model, df_train)
    weights_csv = os.path.join(stage1_dir, "initial_pac_weights.csv")
    df_weights.to_csv(weights_csv, index=False)
    
    stage2_dir = os.path.join(RESULTS_DIR, "stage2_optimize")
    os.makedirs(stage2_dir, exist_ok=True)
    
    current_rule = {
        "Investment": [1.0, 0.4, 0.4, 0.6, 0.6, 0.8],
        "Ideology": [0.4, 1.0, 0.6, 0.6, 0.4, 0.2],
        "Competitiveness": [0.4, 0.4, 1.0, 0.8, 0.6, 0.2],
    }
    best_f1, best_rule, best_round = 0, current_rule, 0
    patience = 0
    metrics_history = []
    
    for r in range(1, NUM_OPT_ROUNDS + 1):
        round_dir = os.path.join(stage2_dir, f"round_{r}")
        os.makedirs(round_dir, exist_ok=True)
        
        sim_res = run_simulation_full(
            extracted_data_path=VAL_JSON,
            weights_csv_path=weights_csv,
            output_dir=round_dir,
            openai_api_key=OPENAI_API_KEY,
            model_name=MODEL_NAME,
            temperature=0.0
        )
        
        cur_metrics = sim_res["metrics"]
        metrics_history.append(cur_metrics)
        print(f"    Val Metrics → F1: {cur_metrics['f1']:.4f} | Prec: {cur_metrics['precision']:.4f} | Rec: {cur_metrics['recall']:.4f}")
        plot_confusion_matrix(cur_metrics, os.path.join(round_dir, "cm_val.png"), f"Val Confusion Matrix (Round {r})")
        
        if cur_metrics['f1'] > best_f1 + MIN_IMPROVEMENT:
            best_f1, best_rule, best_round = cur_metrics['f1'], current_rule, r
            patience = 0
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                break
        
        if sim_res["false_negatives"] or sim_res["false_positives"]:
            current_rule = optimize_rule_matrix_dual(
                sim_res["false_negatives"],
                sim_res["false_positives"],
                current_rule,
                round_num=r
            )
            with open(os.path.join(round_dir, "rule_matrix.json"), "w") as f:
                json.dump(current_rule, f, indent=2)
            
            model, _, _ = train_from_csv(
                csv_file_path=FEATURE_CSV,
                rule_matrix=current_rule,
                epochs=100,
                batch_size=8,
                learning_rate=3e-4
            )
            df_weights = predict_weights_to_df(model, df_train)
            weights_csv = os.path.join(round_dir, "updated_weights.csv")
            df_weights.to_csv(weights_csv, index=False)
        else:
            break
    
    best_rule_path = os.path.join(stage2_dir, "best_rule_matrix.json")
    with open(best_rule_path, "w") as f:
        json.dump(best_rule, f, indent=2)
    
    stage3_dir = os.path.join(RESULTS_DIR, "stage3_test")
    os.makedirs(stage3_dir, exist_ok=True)
    
    best_weights_csv = os.path.join(stage2_dir, f"round_{best_round}", "updated_weights.csv")
    if not os.path.exists(best_weights_csv):
        best_weights_csv = os.path.join(stage1_dir, "initial_pac_weights.csv")
    
    test_res = run_simulation_full(
        extracted_data_path=TEST_JSON,
        weights_csv_path=best_weights_csv,
        output_dir=stage3_dir,
        openai_api_key=OPENAI_API_KEY,
        model_name=MODEL_NAME,
        temperature=0.0
    )
    
    final_metrics = test_res["metrics"]
    save_final_report(final_metrics, os.path.join(stage3_dir, "FINAL_REPORT.json"), period)
    plot_confusion_matrix(final_metrics, os.path.join(stage3_dir, "cm_test_final.png"), f"Test Confusion Matrix ({period})")
    return True

if __name__ == "__main__":
    for period in PERIODS:
        success = run_single_period(period)
        if not success:
            sys.exit(1)
