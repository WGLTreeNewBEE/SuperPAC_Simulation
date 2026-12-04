import argparse
import json
import os
import sys
from pathlib import Path

SWAP_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulation"))

from pac_simulation import run_simulation_full

PERIOD = "18-24"
WEIGHT_SOURCE_PERIOD = "10-16"
TEST_JSON = SWAP_DIR / "test_18-24_common_superpacs.json"
WEIGHTS_CSV = SWAP_DIR / "weights_10-16_on_18-24_common_superpacs.csv"
ORIGINAL_WEIGHTS_CSV = ROOT / "results" / PERIOD / "stage2_optimize" / "round_3" / "updated_weights.csv"
OUTPUT_DIR = SWAP_DIR / "results_10-16_weights_on_18-24_test"


def rounded_metrics(metrics):
    return {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in metrics.items()
    }


def save_final_report(metrics, path, weight_source_period, weights_csv):
    report = {
        "target_test_period": PERIOD,
        "weight_source_period": weight_source_period,
        "test_json": str(TEST_JSON),
        "weights_csv": str(weights_csv),
        "metrics": rounded_metrics(metrics),
        "summary": (
            f"F1={metrics['f1']:.4f} | Prec={metrics['precision']:.4f} | "
            f"Rec={metrics['recall']:.4f} | Acc={metrics['accuracy']:.4f}"
        ),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def metric_delta(swapped, original):
    return {
        metric: round(swapped[metric] - original[metric], 4)
        for metric in ["accuracy", "precision", "recall", "f1"]
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            f"Run cross-period weight swap: compare {PERIOD} original optimized "
            f"weights with {WEIGHT_SOURCE_PERIOD} optimized weights on {PERIOD} common-SuperPAC test set."
        )
    )
    parser.add_argument("--api-key", default=None, help="OpenAI API key. If omitted, OPENAI_API_KEY is used.")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def run_one(weights_csv, output_dir, api_key, model, temperature, weight_source_period):
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_simulation_full(
        extracted_data_path=str(TEST_JSON),
        weights_csv_path=str(weights_csv),
        output_dir=str(output_dir),
        openai_api_key=api_key,
        model_name=model,
        temperature=temperature,
        include_negative_samples=True,
    )
    save_final_report(result["metrics"], output_dir / "FINAL_REPORT.json", weight_source_period, weights_csv)
    return result["metrics"]


def main():
    args = parse_args()
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Please provide --api-key or set OPENAI_API_KEY.")

    output_dir = Path(args.output_dir).resolve() if args.output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    original_output_dir = output_dir / f"original_{PERIOD}_weights"
    swapped_output_dir = output_dir / f"swapped_{WEIGHT_SOURCE_PERIOD}_weights"

    original_metrics = run_one(
        ORIGINAL_WEIGHTS_CSV,
        original_output_dir,
        api_key,
        args.model,
        args.temperature,
        PERIOD,
    )
    swapped_metrics = run_one(
        WEIGHTS_CSV,
        swapped_output_dir,
        api_key,
        args.model,
        args.temperature,
        WEIGHT_SOURCE_PERIOD,
    )

    print(f"Done: original {PERIOD} weights vs swapped {WEIGHT_SOURCE_PERIOD} weights on {PERIOD} test")
    print(f"Original report: {original_output_dir / 'FINAL_REPORT.json'}")
    print(f"Swapped report : {swapped_output_dir / 'FINAL_REPORT.json'}")
    print(
        f"Original Acc={original_metrics['accuracy']:.4f}, "
        f"Precision={original_metrics['precision']:.4f}, "
        f"Recall={original_metrics['recall']:.4f}, "
        f"F1={original_metrics['f1']:.4f}"
    )
    print(
        f"Swapped  Acc={swapped_metrics['accuracy']:.4f}, "
        f"Precision={swapped_metrics['precision']:.4f}, "
        f"Recall={swapped_metrics['recall']:.4f}, "
        f"F1={swapped_metrics['f1']:.4f}"
    )
    delta = metric_delta(swapped_metrics, original_metrics)
    print(
        f"Delta swapped-original: Acc={delta['accuracy']:+.4f}, "
        f"Precision={delta['precision']:+.4f}, "
        f"Recall={delta['recall']:+.4f}, "
        f"F1={delta['f1']:+.4f}"
    )


if __name__ == "__main__":
    main()
