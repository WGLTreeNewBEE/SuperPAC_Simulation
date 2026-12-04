import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd


PERIOD = "18-24"
REQUIRED_WEIGHT_COLUMNS = [
    "PAC_ID",
    "Investment_Weight",
    "Ideology_Weight",
    "Competitiveness_Weight",
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def rounded_metrics(metrics):
    if metrics is None:
        return None
    return {
        key: round(value, 4) if isinstance(value, float) else value
        for key, value in metrics.items()
    }


def load_baseline_metrics(root):
    path = root / "results" / PERIOD / "stage3_test" / "FINAL_REPORT.json"
    if not path.exists():
        return None
    return load_json(path).get("metrics")


def metric_delta(baseline_metrics, shuffled_metrics):
    if baseline_metrics is None or shuffled_metrics is None:
        return None
    return {
        metric: round(shuffled_metrics[metric] - baseline_metrics[metric], 4)
        for metric in ["accuracy", "precision", "recall", "f1"]
    }


def metric_row(method, metrics):
    if metrics is None:
        return None
    return {
        "method": method,
        "total_samples": metrics.get("total_samples"),
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "tp": metrics.get("tp"),
        "fp": metrics.get("fp"),
        "tn": metrics.get("tn"),
        "fn": metrics.get("fn"),
    }


def validate_shuffled_weights(path):
    weights = pd.read_csv(path)
    missing = [col for col in REQUIRED_WEIGHT_COLUMNS if col not in weights.columns]
    if missing:
        raise ValueError(f"Missing required columns in shuffled weights: {missing}")

    if "Within_PAC_Weight_Permutation" not in weights.columns:
        print(
            "[WARN] Within_PAC_Weight_Permutation column not found. "
            "The script will still run, but cannot verify how weights were shuffled."
        )
    return weights


def save_experiment_results(config, baseline_metrics, shuffled_metrics, output_dir, status):
    result = {
        "status": status,
        "experiment": config,
        "baseline_stage3_test_metrics": rounded_metrics(baseline_metrics),
        "shuffled_weight_metrics": rounded_metrics(shuffled_metrics),
        "delta_vs_baseline": metric_delta(baseline_metrics, shuffled_metrics),
        "interpretation": (
            "The shuffled-weight run keeps the same test candidates, prompt, model, "
            "and simulator, but replaces the original PAC view weights with the "
            "pre-generated within-PAC shuffled weights. A performance drop indicates "
            "that the semantic assignment of PAC weights to views constrains the "
            "LLM executor's decision logic."
        ),
    }
    save_json(result, output_dir / "experiment_results.json")

    rows = []
    baseline_row = metric_row("original_weights_llm_executor", baseline_metrics)
    shuffled_row = metric_row("shuffled_weights_llm_executor", shuffled_metrics)
    if baseline_row:
        rows.append(baseline_row)
    if shuffled_row:
        rows.append(shuffled_row)
    if rows:
        pd.DataFrame(rows).to_csv(
            output_dir / "experiment_results.csv",
            index=False,
            encoding="utf-8-sig",
        )


def parse_args():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Run 18-24 LLM simulation using an already shuffled PAC weight CSV."
        )
    )
    parser.add_argument("--root", default=str(root), help="Project root.")
    parser.add_argument(
        "--shuffled-weights",
        default=None,
        help=(
            "Pre-generated shuffled weight CSV. Default: "
            "shuffled_weight_dry_run_18_24/shuffled_weights.csv"
        ),
    )
    parser.add_argument(
        "--test-json",
        default=None,
        help="Test data JSON. Default: data/18-24/test.json",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Default: shuffled_weight_simulation_18_24",
    )
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--api-key",
        default=None,
        help="OpenAI API key. If omitted, OPENAI_API_KEY is used.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths and write experiment config/results without calling the API.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    shuffled_weights = (
        Path(args.shuffled_weights).resolve()
        if args.shuffled_weights
        else root / "shuffled_weight_simulation_18_24" / "shuffled_weights.csv"
    )
    test_json = (
        Path(args.test_json).resolve()
        if args.test_json
        else root / "data" / PERIOD / "test.json"
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else root / "shuffled_weight_simulation_18_24"
    )

    if not shuffled_weights.exists():
        raise FileNotFoundError(f"Missing shuffled weights file: {shuffled_weights}")
    if not test_json.exists():
        raise FileNotFoundError(f"Missing test JSON: {test_json}")

    validate_shuffled_weights(shuffled_weights)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_metrics = load_baseline_metrics(root)
    config = {
        "period": PERIOD,
        "purpose": (
            "Faithfulness sanity check: rerun the same LLM simulation with the "
            "already shuffled PAC view weights."
        ),
        "shuffle_mode": "use pre-generated within-PAC shuffled weights",
        "shuffled_weights": str(shuffled_weights),
        "test_json": str(test_json),
        "output_dir": str(output_dir),
        "model": args.model,
        "temperature": args.temperature,
        "unchanged_components": [
            "18-24 test candidates",
            "prompt and decision-chain instruction",
            "LLM model",
            "temperature",
            "simulation code",
        ],
        "changed_component": "PAC view weights are replaced by shuffled_weights.csv",
    }
    save_json(config, output_dir / "config.json")

    if args.dry_run:
        save_experiment_results(
            config=config,
            baseline_metrics=baseline_metrics,
            shuffled_metrics=None,
            output_dir=output_dir,
            status="dry_run_no_api_call",
        )
        print("[DRY RUN] Shuffled-weight simulation config written.")
        print(f"Using shuffled weights: {shuffled_weights}")
        print(f"Output: {output_dir}")
        return

    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Please provide --api-key or set OPENAI_API_KEY.")

    sys.path.insert(0, str(root / "simulation"))
    from pac_simulation import run_simulation_full

    sim_res = run_simulation_full(
        extracted_data_path=str(test_json),
        weights_csv_path=str(shuffled_weights),
        output_dir=str(output_dir),
        openai_api_key=api_key,
        model_name=args.model,
        temperature=args.temperature,
        include_negative_samples=True,
    )

    shuffled_metrics = sim_res["metrics"]
    final_report = {
        "period": PERIOD,
        "baseline_stage3_test_metrics": rounded_metrics(baseline_metrics),
        "shuffled_weight_metrics": rounded_metrics(shuffled_metrics),
        "delta_vs_baseline": metric_delta(baseline_metrics, shuffled_metrics),
    }
    save_json(final_report, output_dir / "FINAL_REPORT.json")
    save_experiment_results(
        config=config,
        baseline_metrics=baseline_metrics,
        shuffled_metrics=shuffled_metrics,
        output_dir=output_dir,
        status="completed",
    )

    print("18-24 shuffled-weight simulation finished.")
    print(f"Using shuffled weights: {shuffled_weights}")
    print(f"Output: {output_dir}")
    print(
        "Shuffled metrics: "
        f"Acc={shuffled_metrics['accuracy']:.4f}, "
        f"Precision={shuffled_metrics['precision']:.4f}, "
        f"Recall={shuffled_metrics['recall']:.4f}, "
        f"F1={shuffled_metrics['f1']:.4f}"
    )
    delta = final_report["delta_vs_baseline"]
    if delta:
        print(
            "Delta vs original stage3: "
            f"Acc={delta['accuracy']:+.4f}, "
            f"Precision={delta['precision']:+.4f}, "
            f"Recall={delta['recall']:+.4f}, "
            f"F1={delta['f1']:+.4f}"
        )


if __name__ == "__main__":
    main()
