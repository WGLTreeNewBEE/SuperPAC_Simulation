import os, json, sys, random
from pathlib import Path
import numpy as np
from tqdm import tqdm
from openai import OpenAI
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

DATA_ROOT = str(Path(__file__).resolve().parents[2])
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-4o-mini"

PERIOD_TO_RUN = "18-24"  
RUN_IO_BASELINE = True   
RUN_IO_FEWSHOT = False    
RUN_COT_BASELINE = False 
RUN_SELF_REFINE = False 


NUM_EXAMPLES_FOR_FEWSHOT = 6  
TEMPERATURE = 0.0             
FEWSHOT_RANDOM_SEED = 42      


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def parse_gpt_response(raw, baseline_type):
    clean = raw.strip().replace("**", "")
    prediction, reason = "", clean

    if baseline_type in {"cot", "self_refine"}:
        if "Final Answer:" in clean:
            prediction_part = clean.split("Final Answer:", 1)[1].strip()
            prediction = prediction_part.split("\n")[0].strip()
        elif "Answer:" in clean:
            prediction = clean.split("Answer:", 1)[1].strip().split("\n")[0].strip()
    else:
        if "Prediction:" in clean:
            prediction = clean.split("Prediction:", 1)[1].split("\n")[0].strip()
        elif "Output:" in clean:
            prediction = clean.split("Output:", 1)[1].split("\n")[0].strip()
        elif "Decision:" in clean:
            prediction = clean.split("Decision:", 1)[1].split("\n")[0].strip()

    p = prediction.upper()
    pred_result = "YES" if "YES" in p else ("NO" if "NO" in p else "")

    if baseline_type == "self_refine" and "Refined Reasoning:" in clean:
        reason = clean.split("Refined Reasoning:", 1)[1]
        if "Final Answer:" in reason:
            reason = reason.split("Final Answer:", 1)[0]
        reason = reason.strip()
    elif "Reason:" in clean:
        reason = clean.split("Reason:", 1)[1].strip()
    elif "Explanation:" in clean:
        reason = clean.split("Explanation:", 1)[1].strip()

    return pred_result, reason

def parse_self_refine_sections(raw):
    clean = raw.strip().replace("**", "")

    def extract(start_marker, end_markers):
        if start_marker not in clean:
            return ""
        section = clean.split(start_marker, 1)[1]
        end_positions = [section.find(marker) for marker in end_markers if marker in section]
        if end_positions:
            section = section[:min(end_positions)]
        return section.strip()

    return {
        "initial_reasoning": extract(
            "Initial Reasoning:",
            ["Initial Answer:", "Self-Critique:", "Refined Reasoning:", "Final Answer:"]
        ),
        "initial_answer": extract(
            "Initial Answer:",
            ["Self-Critique:", "Refined Reasoning:", "Final Answer:"]
        ).split("\n")[0].strip(),
        "self_critique": extract(
            "Self-Critique:",
            ["Refined Reasoning:", "Final Answer:"]
        ),
        "refined_reasoning": extract(
            "Refined Reasoning:",
            ["Final Answer:"]
        )
    }

def calculate_metrics(confusion):
    tp = confusion['tp']
    fp = confusion['fp']
    tn = confusion['tn']
    fn = confusion['fn']
    total = tp + fp + tn + fn

    accuracy = (tp + tn) / max(1, total)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(0.001, precision + recall)

    return {
        "total_samples": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn
    }

def plot_confusion_matrix(metrics, path, title):
    cm = np.array([[metrics['tp'], metrics['fn']],
                   [metrics['fp'], metrics['tn']]])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predict YES', 'Predict NO'],
                yticklabels=['Actual YES', 'Actual NO'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def save_final_report(metrics, predictions, errors, path, baseline_name, period):
    report = {
        "baseline": baseline_name,
        "period": period,
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        "summary": f"F1={metrics['f1']:.4f} | Prec={metrics['precision']:.4f} | Rec={metrics['recall']:.4f} | Acc={metrics['accuracy']:.4f}",
        "samples_analyzed": len(predictions),
        "error_analysis": {
            "false_negatives_count": len(errors['false_negatives']),
            "false_positives_count": len(errors['false_positives'])
        }
    }
    save_json(report, path)

    error_dir = os.path.dirname(path)
    save_json(errors['false_negatives'], os.path.join(error_dir, f"fn_{baseline_name.lower().replace(' ', '_')}.json"))
    save_json(errors['false_positives'], os.path.join(error_dir, f"fp_{baseline_name.lower().replace(' ', '_')}.json"))

def make_pac_line(pac_info):
    return (
        f"PAC ID: {pac_info['pac_info']['PAC ID']}, "
        f"Name: {pac_info['pac_info']['PAC Name']}, "
        f"City: {pac_info['pac_info']['PAC City']}, "
        f"State: {pac_info['pac_info']['PAC State']}, "
        f"Total Donation: {pac_info['pac_info'].get('Total donation amount', 'UNKNOWN')}"
    )

def make_candidate_line(candidate_info):
    return (
        f"Candidate ID: {candidate_info['Candidate ID']}, Candidate Name: {candidate_info['Candidate Name']}, "
        f"Senior member of Congress: {candidate_info['Senior member of Congress']}, "
        f"Ideology Type: {candidate_info['Ideology Type']}, "
        f"Office: {candidate_info['Candidate Office']}, District: {candidate_info['Candidate District']}, "
        f"District Competitive Level: {candidate_info['District level']}, "
        f"Party: {candidate_info['Candidate Party']}, Major Party: {candidate_info['Major Party']}"
    )

def get_true_label(donation):
    true_label = "YES" if int(str(donation["contribution"]["AMOUNT"]).replace("$", "").replace(",", "")) > 0 else "NO"
    if "label" in donation and donation["label"] == 0:
        true_label = "NO"
    return true_label

def build_pac_example_pool(train_data, val_data):
    pac_example_pool = defaultdict(list)

    for split_name, split_data in [("train", train_data), ("val", val_data)]:
        if not split_data:
            continue
        for pac_name, pac_info in split_data.items():
            pac_id = pac_info["pac_info"]["PAC ID"]
            pac_line = make_pac_line(pac_info)

            for donation in pac_info["donations"]:
                true_label = get_true_label(donation)
                c = donation["candidate_info"]
                cand_line = make_candidate_line(c)

                pac_example_pool[pac_id].append({
                    "source_split": split_name,
                    "pac_id": pac_id,
                    "pac_line": pac_line,
                    "candidate_id": c["Candidate ID"],
                    "candidate_line": cand_line,
                    "label": true_label
                })

    return pac_example_pool

def sample_fewshot_examples_for_pac(pac_id, pac_example_pool, num_examples=6, seed=42):
    rng = random.Random(f"{seed}_{pac_id}_{num_examples}")
    pool = pac_example_pool.get(pac_id, [])

    if not pool:
        return []

    pos_pool = [x for x in pool if x["label"] == "YES"]
    neg_pool = [x for x in pool if x["label"] == "NO"]

    target_pos = int(round(num_examples * 2 / 3))
    target_neg = num_examples - target_pos

    sampled = []

    pos_take = min(target_pos, len(pos_pool))
    neg_take = min(target_neg, len(neg_pool))

    if pos_take > 0:
        sampled.extend(rng.sample(pos_pool, pos_take))
    if neg_take > 0:
        sampled.extend(rng.sample(neg_pool, neg_take))

    remaining_needed = num_examples - len(sampled)
    if remaining_needed > 0:
        used_keys = {(x["candidate_id"], x["source_split"]) for x in sampled}
        remaining_pool = [
            x for x in pool
            if (x["candidate_id"], x["source_split"]) not in used_keys
        ]
        if remaining_pool:
            extra_take = min(remaining_needed, len(remaining_pool))
            sampled.extend(rng.sample(remaining_pool, extra_take))

    rng.shuffle(sampled)
    return sampled

def format_fewshot_examples(examples):
    if not examples:
        return ""

    text = "FEW-SHOT EXAMPLES:\n"
    for i, ex in enumerate(examples, 1):
        text += (
            f"Example {i}:\n"
            f"PAC INFORMATION:\n{ex['pac_line']}\n"
            f"CANDIDATE INFORMATION:\n{ex['candidate_line']}\n"
            f"Decision: {ex['label']}\n\n"
        )
    return text


def run_io_baseline(test_data, client, output_dir, model_name, temperature=0.0):
    print("\n[.BASELINE] Running IO Baseline (Direct Input-Output)")
    predictions = []
    confusion = defaultdict(int)

    for pac_name, pac_info in tqdm(test_data.items(), desc="IO Baseline"):
        pac_id = pac_info["pac_info"]["PAC ID"]
        pac_line = make_pac_line(pac_info)

        for donation in pac_info["donations"]:

            true_label = get_true_label(donation)

            c = donation["candidate_info"]
            cand_line = make_candidate_line(c)

            io_prompt = (
                "You are a PAC donation allocation analyst. Given a PAC's information and a candidate's information, "
                "determine whether this PAC donated to this candidate in the current election cycle.\n\n"
                "PAC INFORMATION:\n"
                f"{pac_line}\n\n"
                "CANDIDATE INFORMATION:\n"
                f"{cand_line}\n\n"
                "Your task: Decide if this PAC donated to this candidate.\n"
                "Output format:\n"
                "Prediction: YES or NO\n"
                "Reason: [Brief explanation]\n\n"
                "Do NOT use markdown formatting. Use plain text only."
            )

            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": io_prompt}],
                    temperature=temperature,
                )
                raw = resp.choices[0].message.content.strip()
                pred, reason = parse_gpt_response(raw, "io")
                pred = pred.upper()

                is_correct = (pred == true_label)
                if true_label == "YES" and pred == "YES":
                    confusion['tp'] += 1
                elif true_label == "NO" and pred == "YES":
                    confusion['fp'] += 1
                elif true_label == "NO" and pred == "NO":
                    confusion['tn'] += 1
                elif true_label == "YES" and pred == "NO":
                    confusion['fn'] += 1

                item = {
                    "PAC": pac_id,
                    "PAC_Line": pac_line,
                    "Candidate": c["Candidate ID"],
                    "Candidate_Line": cand_line,
                    "Prediction": pred,
                    "True_Label": true_label,
                    "Correct": is_correct,
                    "Reason": reason,
                    "Raw_Response": raw,
                    "Donation_Amount": donation["contribution"]["AMOUNT"],
                    "Error_Type": "FN" if true_label == "YES" and pred == "NO" else ("FP" if true_label == "NO" and pred == "YES" else "Correct")
                }
                predictions.append(item)

            except Exception as e:
                print(f"[IO] Error processing {pac_id} -> {c.get('Candidate ID', 'UNKNOWN')}: {e}")
                continue

    metrics = calculate_metrics(confusion)

    false_negatives = [item for item in predictions if item["Error_Type"] == "FN"]
    false_positives = [item for item in predictions if item["Error_Type"] == "FP"]

    result_path = os.path.join(output_dir, "io_baseline_results.json")
    save_json({
        "metrics": metrics,
        "predictions": predictions
    }, result_path)

    print(f"[IO] Completed! Total samples: {metrics['total_samples']}")
    print(f"    Accuracy: {metrics['accuracy']:.4f}, Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}")
    print(f"    Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, TN={metrics['tn']}, FN={metrics['fn']}")

    return metrics, predictions, {"false_negatives": false_negatives, "false_positives": false_positives}

def run_io_fewshot_baseline(test_data, train_data, val_data, client, output_dir, model_name, temperature=0.0, num_examples=3):
    print("\n[.BASELINE] Running IO Few-shot Baseline")
    predictions = []
    confusion = defaultdict(int)

    pac_example_pool = build_pac_example_pool(train_data, val_data)

    for pac_name, pac_info in tqdm(test_data.items(), desc="IO Few-shot"):
        pac_id = pac_info["pac_info"]["PAC ID"]
        pac_line = make_pac_line(pac_info)

        examples = sample_fewshot_examples_for_pac(
            pac_id, pac_example_pool, num_examples=num_examples, seed=FEWSHOT_RANDOM_SEED
        )
        examples_text = format_fewshot_examples(examples)

        for donation in pac_info["donations"]:
            true_label = get_true_label(donation)

            c = donation["candidate_info"]
            cand_line = make_candidate_line(c)

            fewshot_prompt = (
                "You are a PAC donation allocation analyst. Given a PAC's information, some examples of its past donation decisions, "
                "and a candidate's information, determine whether this PAC donated to this candidate.\n\n"
                "PAC INFORMATION:\n"
                f"{pac_line}\n\n"
                f"{examples_text}"
                "CANDIDATE TO EVALUATE:\n"
                f"{cand_line}\n\n"
                "Your task: Decide if this PAC donated to this candidate.\n"
                "Output format:\n"
                "Prediction: YES or NO\n"
                "Reason: [Brief explanation]\n\n"
                "Do NOT use markdown formatting. Use plain text only."
            )

            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": fewshot_prompt}],
                    temperature=temperature,
                )
                raw = resp.choices[0].message.content.strip()
                pred, reason = parse_gpt_response(raw, "io_fewshot")
                pred = pred.upper()

                is_correct = (pred == true_label)
                if true_label == "YES" and pred == "YES":
                    confusion['tp'] += 1
                elif true_label == "NO" and pred == "YES":
                    confusion['fp'] += 1
                elif true_label == "NO" and pred == "NO":
                    confusion['tn'] += 1
                elif true_label == "YES" and pred == "NO":
                    confusion['fn'] += 1

                item = {
                    "PAC": pac_id,
                    "PAC_Line": pac_line,
                    "Candidate": c["Candidate ID"],
                    "Candidate_Line": cand_line,
                    "Prediction": pred,
                    "True_Label": true_label,
                    "Correct": is_correct,
                    "Reason": reason,
                    "Raw_Response": raw,
                    "Donation_Amount": donation["contribution"]["AMOUNT"],
                    "Error_Type": "FN" if true_label == "YES" and pred == "NO" else ("FP" if true_label == "NO" and pred == "YES" else "Correct")
                }
                predictions.append(item)

            except Exception as e:
                print(f"[IO-Fewshot] Error processing {pac_id} -> {c.get('Candidate ID', 'UNKNOWN')}: {e}")
                continue

    metrics = calculate_metrics(confusion)

    false_negatives = [item for item in predictions if item["Error_Type"] == "FN"]
    false_positives = [item for item in predictions if item["Error_Type"] == "FP"]

    result_path = os.path.join(output_dir, "io_fewshot_baseline_results.json")
    save_json({
        "metrics": metrics,
        "predictions": predictions
    }, result_path)

    print(f"[IO-Fewshot] Completed! Total samples: {metrics['total_samples']}")
    print(f"    Accuracy: {metrics['accuracy']:.4f}, Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}")
    print(f"    Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, TN={metrics['tn']}, FN={metrics['fn']}")

    return metrics, predictions, {"false_negatives": false_negatives, "false_positives": false_positives}

def run_cot_baseline(test_data, train_data, val_data, client, output_dir, model_name, temperature=0.0, num_examples=3):
    print("\n[.BASELINE] Running Chain-of-Thought (CoT) Baseline")
    predictions = []
    confusion = defaultdict(int)

    pac_example_pool = build_pac_example_pool(train_data, val_data)

    for pac_name, pac_info in tqdm(test_data.items(), desc="CoT Baseline"):
        pac_id = pac_info["pac_info"]["PAC ID"]
        pac_line = make_pac_line(pac_info)

        examples = sample_fewshot_examples_for_pac(
            pac_id, pac_example_pool, num_examples=num_examples, seed=FEWSHOT_RANDOM_SEED
        )
        examples_text = format_fewshot_examples(examples)

        for donation in pac_info["donations"]:
            true_label = get_true_label(donation)

            c = donation["candidate_info"]
            cand_line = make_candidate_line(c)

            cot_prompt = (
                "You are a PAC donation allocation analyst. Given a PAC's information, some examples of its past donation decisions, "
                "and a candidate's information, determine whether this PAC donated to this candidate using STEP-BY-STEP REASONING.\n\n"
                "PAC INFORMATION:\n"
                f"{pac_line}\n\n"
                f"{examples_text}"
                "CANDIDATE TO EVALUATE:\n"
                f"{cand_line}\n\n"
                "Your task: Use the following reasoning steps to make your decision:\n"
                "1) Compare with examples: How similar is this candidate to the examples where the PAC donated or did not donate?\n"
                "2) Check the ideology and party alignment: Does the candidate's party match the PAC's political orientation?\n"
                "3) Check district competitiveness: Is the candidate running in a competitive district (Toss-Up or Tilt)?\n"
                "4) Check candidate seniority: Is the candidate a senior member of Congress or in a leadership position?\n"
                "5) Make final decision based on the above analysis.\n\n"
                "Output format:\n"
                "reasoning: [Your step-by-step reasoning here]\n"
                "Final Answer: YES or NO\n\n"
                "Be detailed and logical in your reasoning. Do NOT use markdown formatting. Use plain text only."
            )

            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": cot_prompt}],
                    temperature=temperature,
                )
                raw = resp.choices[0].message.content.strip()
                pred, reason = parse_gpt_response(raw, "cot")
                pred = pred.upper()

                is_correct = (pred == true_label)
                if true_label == "YES" and pred == "YES":
                    confusion['tp'] += 1
                elif true_label == "NO" and pred == "YES":
                    confusion['fp'] += 1
                elif true_label == "NO" and pred == "NO":
                    confusion['tn'] += 1
                elif true_label == "YES" and pred == "NO":
                    confusion['fn'] += 1

                item = {
                    "PAC": pac_id,
                    "PAC_Line": pac_line,
                    "Candidate": c["Candidate ID"],
                    "Candidate_Line": cand_line,
                    "Prediction": pred,
                    "True_Label": true_label,
                    "Correct": is_correct,
                    "Reason": reason,
                    "Raw_Response": raw,
                    "Donation_Amount": donation["contribution"]["AMOUNT"],
                    "Error_Type": "FN" if true_label == "YES" and pred == "NO" else ("FP" if true_label == "NO" and pred == "YES" else "Correct")
                }
                predictions.append(item)

            except Exception as e:
                print(f"[CoT] Error processing {pac_id} -> {c.get('Candidate ID', 'UNKNOWN')}: {e}")
                continue

    metrics = calculate_metrics(confusion)

    false_negatives = [item for item in predictions if item["Error_Type"] == "FN"]
    false_positives = [item for item in predictions if item["Error_Type"] == "FP"]

    result_path = os.path.join(output_dir, "cot_baseline_results.json")
    save_json({
        "metrics": metrics,
        "predictions": predictions
    }, result_path)

    print(f"[CoT] Completed! Total samples: {metrics['total_samples']}")
    print(f"    Accuracy: {metrics['accuracy']:.4f}, Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}")
    print(f"    Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, TN={metrics['tn']}, FN={metrics['fn']}")

    return metrics, predictions, {"false_negatives": false_negatives, "false_positives": false_positives}


def run_self_refine_baseline(test_data, train_data, val_data, client, output_dir, model_name, temperature=0.0, num_examples=3):
    print("\n[.BASELINE] Running Self-Refine Baseline")
    predictions = []
    confusion = defaultdict(int)

    pac_example_pool = build_pac_example_pool(train_data, val_data)

    for pac_name, pac_info in tqdm(test_data.items(), desc="Self-Refine"):
        pac_id = pac_info["pac_info"]["PAC ID"]
        pac_line = make_pac_line(pac_info)

        examples = sample_fewshot_examples_for_pac(
            pac_id, pac_example_pool, num_examples=num_examples, seed=FEWSHOT_RANDOM_SEED
        )
        examples_text = format_fewshot_examples(examples)
        examples_text = examples_text.replace("FEW-SHOT EXAMPLES:\n", "", 1)

        for donation in pac_info["donations"]:
            true_label = get_true_label(donation)

            c = donation["candidate_info"]
            cand_line = make_candidate_line(c)

            self_refine_prompt = (
                "You are a PAC donation allocation analyst. Given a PAC's information, examples of its past donation decisions, "
                "and a candidate's information, determine whether this PAC donated to this candidate through an initial prediction, "
                "self-critique, and refinement.\n\n"
                "PAC INFORMATION:\n"
                f"{pac_line}\n\n"
                "PAST EXAMPLES:\n"
                f"{examples_text}\n"
                "CANDIDATE TO EVALUATE:\n"
                f"{cand_line}\n\n"
                "Complete the following steps:\n\n"
                "1. Initial Prediction\n"
                "Compare the candidate with the past examples and determine whether the pattern is more similar to donated or "
                "non-donated cases. Consider ideology and party alignment, district competitiveness, and candidate seniority or "
                "leadership status. Then make an initial YES or NO prediction.\n\n"
                "2. Self-Critique\n"
                "Critically review the initial prediction. Identify any overlooked evidence, unsupported assumptions, conflicting "
                "signals, or inconsistencies between the reasoning and prediction.\n\n"
                "3. Refined Prediction\n"
                "Revise the reasoning based on the self-critique and make a final YES or NO decision. The final decision may retain "
                "or change the initial prediction.\n\n"
                "Output format:\n"
                "Initial Reasoning: [Step-by-step reasoning]\n"
                "Initial Answer: YES or NO\n"
                "Self-Critique: [Weaknesses, missing evidence, or inconsistencies]\n"
                "Refined Reasoning: [Revised reasoning based on the critique]\n"
                "Final Answer: YES or NO\n\n"
                "Use plain text only."
            )

            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": self_refine_prompt}],
                    temperature=temperature,
                )
                raw = resp.choices[0].message.content.strip()
                pred, reason = parse_gpt_response(raw, "self_refine")
                sections = parse_self_refine_sections(raw)
                pred = pred.upper()

                is_correct = (pred == true_label)
                if true_label == "YES" and pred == "YES":
                    confusion["tp"] += 1
                elif true_label == "NO" and pred == "YES":
                    confusion["fp"] += 1
                elif true_label == "NO" and pred == "NO":
                    confusion["tn"] += 1
                elif true_label == "YES" and pred == "NO":
                    confusion["fn"] += 1

                item = {
                    "PAC": pac_id,
                    "PAC_Line": pac_line,
                    "Candidate": c["Candidate ID"],
                    "Candidate_Line": cand_line,
                    "Prediction": pred,
                    "Initial_Answer": sections["initial_answer"],
                    "Initial_Reasoning": sections["initial_reasoning"],
                    "Self_Critique": sections["self_critique"],
                    "Refined_Reasoning": sections["refined_reasoning"],
                    "True_Label": true_label,
                    "Correct": is_correct,
                    "Reason": reason,
                    "Raw_Response": raw,
                    "Donation_Amount": donation["contribution"]["AMOUNT"],
                    "Error_Type": (
                        "FN" if true_label == "YES" and pred == "NO"
                        else "FP" if true_label == "NO" and pred == "YES"
                        else "Correct"
                    )
                }
                predictions.append(item)

            except Exception as e:
                print(f"[Self-Refine] Error processing {pac_id} -> {c.get('Candidate ID', 'UNKNOWN')}: {e}")
                continue

    metrics = calculate_metrics(confusion)

    false_negatives = [item for item in predictions if item["Error_Type"] == "FN"]
    false_positives = [item for item in predictions if item["Error_Type"] == "FP"]

    result_path = os.path.join(output_dir, "self_refine_baseline_results.json")
    save_json({
        "metrics": metrics,
        "predictions": predictions
    }, result_path)

    print(f"[Self-Refine] Completed! Total samples: {metrics['total_samples']}")
    print(
        f"    Accuracy: {metrics['accuracy']:.4f}, Precision: {metrics['precision']:.4f}, "
        f"Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}"
    )
    print(
        f"    Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, "
        f"TN={metrics['tn']}, FN={metrics['fn']}"
    )

    return metrics, predictions, {
        "false_negatives": false_negatives,
        "false_positives": false_positives
    }

def evaluate_baselines(period, baseline_config):
    print(f"\n{'='*60}")
    print(f"📊 BASELINE EVALUATION FOR PERIOD: {period}")
    print(f" Baselines to run: {', '.join([k for k, v in baseline_config.items() if v])}")
    print(f"{'='*60}")

    base = os.path.join(DATA_ROOT, "data", period)
    TRAIN_JSON = os.path.join(base, "train.json")
    VAL_JSON = os.path.join(base, "val.json")
    TEST_JSON = os.path.join(base, "test.json")

    if not os.path.exists(TEST_JSON):
        print(f"❌ Test file missing: {TEST_JSON}")
        return False
    print(f"✅ Test file ready: {TEST_JSON}")

    if baseline_config["io_fewshot"] or baseline_config["cot"] or baseline_config["self_refine"]:
        if not os.path.exists(TRAIN_JSON):
            print(f"❌ Train file missing: {TRAIN_JSON}")
            return False
        if not os.path.exists(VAL_JSON):
            print(f"❌ Val file missing: {VAL_JSON}")
            return False
        print(f"✅ Train file ready: {TRAIN_JSON}")
        print(f"✅ Val file ready: {VAL_JSON}")

    RESULTS_DIR = os.path.join(DATA_ROOT, "results", period, "baselines")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    test_data = load_json(TEST_JSON)
    print(f"✅ Loaded test data with {len(test_data)} PACs")

    train_data, val_data = {}, {}
    if baseline_config["io_fewshot"] or baseline_config["cot"] or baseline_config["self_refine"]:
        train_data = load_json(TRAIN_JSON)
        val_data = load_json(VAL_JSON)
        print(f"✅ Loaded train data with {len(train_data)} PACs")
        print(f"✅ Loaded val data with {len(val_data)} PACs")

    client = OpenAI(api_key=OPENAI_API_KEY)

    results = {}

    if baseline_config["io"]:
        metrics, preds, errors = run_io_baseline(
            test_data, client, RESULTS_DIR,
            MODEL_NAME, TEMPERATURE
        )
        plot_confusion_matrix(metrics, os.path.join(RESULTS_DIR, "cm_io.png"), "IO Baseline Confusion Matrix")
        save_final_report(metrics, preds, errors, os.path.join(RESULTS_DIR, "FINAL_REPORT_io.json"), "IO", period)
        results["io"] = metrics

    if baseline_config["io_fewshot"]:
        metrics, preds, errors = run_io_fewshot_baseline(
            test_data, train_data, val_data, client, RESULTS_DIR,
            MODEL_NAME, TEMPERATURE, NUM_EXAMPLES_FOR_FEWSHOT
        )
        plot_confusion_matrix(metrics, os.path.join(RESULTS_DIR, "cm_io_fewshot.png"), "IO Few-shot Baseline Confusion Matrix")
        save_final_report(metrics, preds, errors, os.path.join(RESULTS_DIR, "FINAL_REPORT_io_fewshot.json"), "IO Few-shot", period)
        results["io_fewshot"] = metrics

    if baseline_config["cot"]:
        metrics, preds, errors = run_cot_baseline(
            test_data, train_data, val_data, client, RESULTS_DIR,
            MODEL_NAME, TEMPERATURE, NUM_EXAMPLES_FOR_FEWSHOT
        )
        plot_confusion_matrix(metrics, os.path.join(RESULTS_DIR, "cm_cot.png"), "CoT Baseline Confusion Matrix")
        save_final_report(metrics, preds, errors, os.path.join(RESULTS_DIR, "FINAL_REPORT_cot.json"), "CoT", period)
        results["cot"] = metrics

    if baseline_config["self_refine"]:
        metrics, preds, errors = run_self_refine_baseline(
            test_data, train_data, val_data, client, RESULTS_DIR,
            MODEL_NAME, TEMPERATURE, NUM_EXAMPLES_FOR_FEWSHOT
        )
        plot_confusion_matrix(
            metrics,
            os.path.join(RESULTS_DIR, "cm_self_refine.png"),
            "Self-Refine Baseline Confusion Matrix"
        )
        save_final_report(
            metrics,
            preds,
            errors,
            os.path.join(RESULTS_DIR, "FINAL_REPORT_self_refine.json"),
            "Self-Refine",
            period
        )
        results["self_refine"] = metrics

    return True

if __name__ == "__main__":
    baseline_config = {
        "io": RUN_IO_BASELINE,
        "io_fewshot": RUN_IO_FEWSHOT,
        "cot": RUN_COT_BASELINE,
        "self_refine": RUN_SELF_REFINE
    }

    enabled = [k for k, v in baseline_config.items() if v]
    if not enabled:
        sys.exit(1)

    success = evaluate_baselines(PERIOD_TO_RUN, baseline_config)

    if success:
        print(f"\n{'='*70}")
        print(f"   {os.path.join(DATA_ROOT, 'results', PERIOD_TO_RUN, 'baselines')}")
        print(f"{'='*70}\n")
    else:
        sys.exit(1)
