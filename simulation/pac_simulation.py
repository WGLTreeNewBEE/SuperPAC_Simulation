import json, csv, os
from tqdm import tqdm
from openai import OpenAI
import numpy as np
from collections import defaultdict

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def parse_gpt_response(raw):
    clean = raw.strip().replace("**", "")
    prediction, reason = "", clean
    if "Prediction:" in clean:
        prediction = clean.split("Prediction:", 1)[1].split("\n")[0].strip()
    if "Reason:" in clean:
        reason = clean.split("Reason:", 1)[1].strip()
    p = prediction.upper()
    return ("YES" if "YES" in p else ("NO" if "NO" in p else ""), reason)

def run_simulation_full(extracted_data_path, weights_csv_path, output_dir, openai_api_key, 
                       model_name="gpt-4o-mini", temperature=0.0, include_negative_samples=True):
    os.makedirs(output_dir, exist_ok=True)
    client = OpenAI(api_key=openai_api_key)
    
    test_data = load_json(extracted_data_path)
    weights_data = load_csv(weights_csv_path)
    
    pac_weights = {
        w["PAC_ID"]: {
            "Investment_Weight": float(w["Investment_Weight"]),
            "Ideology_Weight": float(w["Ideology_Weight"]),
            "Competitiveness_Weight": float(w["Competitiveness_Weight"])
        } 
        for w in weights_data if "PAC_ID" in w
    }
    
    predictions = []
    total = 0
    confusion = defaultdict(int)
    
    pac_list = list(test_data.items())
    for pac_name, pac_info in tqdm(pac_list, desc="Running Simulation"):
        pac_id = pac_info["pac_info"]["PAC ID"]
        if pac_id not in pac_weights:
            continue
            
        w = pac_weights[pac_id]
        prefer_info = pac_info.get("prefer_summary", {})
        pac_line = (
            f"PAC ID: {pac_info['pac_info']['PAC ID']}, "
            f"Name: {pac_info['pac_info']['PAC Name']}, "
            f"PAC City: {pac_info['pac_info']['PAC City']}, "
            f"PAC State: {pac_info['pac_info']['PAC State']}, "
            f"Total Donation: {pac_info['pac_info'].get('Total donation amount', 'UNKNOWN')}, "
            f"Preference Summary: {prefer_info}"
        )
        
        for donation in pac_info["donations"]:
            true_label = "YES" if int(donation["contribution"]["AMOUNT"]) > 0 else "NO"
            
            if "label" in donation and donation["label"] == 0:
                true_label = "NO"
            
            c = donation["candidate_info"]
            cand_line = (
                f"Candidate ID: {c['Candidate ID']}, Candidate Name: {c['Candidate Name']}, "
                f"Senior member of Congress: {c['Senior member of Congress']}, "
                f"Ideology Type: {c['Ideology Type']}, "
                f"Office: {c['Candidate Office']}, District: {c['Candidate District']}, "
                f"District Competitive Level: {c['District level']}, "
                f"Party: {c['Candidate Party']}, Major Party: {c['Major Party']}"
            )
            
            decision_prompt = (
                "You are a PAC donation allocation analyst.\n"
                "The PAC uses THREE views, each with its own weight:\n"
                "1) IDEOLOGY view: prefers candidates whose ideology and party MATCH the PAC.\n"
                "2) COMPETITIVENESS view: prefers MORE COMPETITIVE races (Toss-Up > Tilt > Solid > Safe).\n"
                "3) INVESTMENT view: prefers SENIOR and MAJORITY-party candidates.\n\n"
                "You must follow this SIMPLE cognitive chain:\n"
                "1) First, sort the three views by their weights from highest to lowest.\n"
                "2) Step 1: Look ONLY at the highest-weight view.\n"
                "   Decide whether this view alone leans YES or NO for this candidate (based only on its own focus).\n"
                "   This gives your initial tendency.\n"
                "3) Step 2: Look at the second-highest-weight view.\n"
                "   Decide whether this view alone would say YES or NO.\n"
                "   If it has the SAME direction as the initial tendency, it strengthens that tendency.\n"
                "   It may REVERSE the initial tendency ONLY IF:\n"
                "   - it clearly points in the OPPOSITE direction (YES vs NO), AND\n"
                "   - its weight is close to the highest-weight view."
                "   Otherwise, it can weaken but should not flip the tendency.\n"
                "4) Step 3: Look at the lowest-weight view.\n"
                "   Decide whether this view alone would say YES or NO.\n"
                "   Because its weight is the smallest, it can slightly strengthen or weaken the current tendency,\n"
                "   but it must NOT reverse the decision by itself.\n"
                "   It may change the final decision ONLY IF the first two views clearly disagree with each other\n"
                "   and adding this lowest-weight view makes one side clearly dominant in terms of total weight.\n\n"
                "Very important:\n"
                "- IDEOLOGY view: only use ideology match and party match between the PAC and the candidate.\n"
                "- COMPETITIVENESS view: only use the candidate's district level (Toss-Up, Tilt, Solid, Safe).\n"
                "- INVESTMENT view: only use whether the candidate is SENIOR and whether the candidate is from the MAJORITY party.\n"
                "- Do NOT introduce any other criteria or intuition beyond these three views and their weights.\n\n"
                f"PAC: {pac_line}\n\n"
                "PAC's three-view weights are:\n"
                f"1. IDEOLOGY view weight: {w['Ideology_Weight']:.1%}\n"
                f"2. District COMPETITIVENESS view weight: {w['Competitiveness_Weight']:.1%}\n"
                f"3. INVESTMENT view weight: {w['Investment_Weight']:.1%}\n\n"
                "The candidate you need to judge:\n"
                f"CANDIDATE: {cand_line}\n\n"
                "Strictly follow this output FORMAT:\n"
                "Reason:\n"
                "Step 1: state which view is highest-weight, whether it alone says YES or NO, and what the initial tendency is.\n"
                "Step 2: state which view is second, whether it alone says YES or NO, whether it strengthens or opposes Step 1,\n"
                " and whether you keep or change the tendency according to the rules above.\n"
                "Step 3: state which view is lowest, whether it alone says YES or NO, and whether it slightly adjusts or keeps the tendency,\n"
                " without violating the rules above.\n"
                "Then give one short sentence summarizing the final tendency from all three steps.\n"
                "Prediction: YES or NO\n"
                "Do NOT use markdown formatting (no **bold**, no bullet points). Use plain text only.\n"
            )
            
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": decision_prompt}],
                    temperature=temperature,
                )
                raw = resp.choices[0].message.content.strip()
                pred, reason = parse_gpt_response(raw)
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
                
                total += 1
                item = {
                    "PAC": pac_id,
                    "PAC_Line": pac_line,
                    "View_Weights": w,
                    "Candidate": c["Candidate ID"],
                    "Candidate_Line": cand_line,
                    "Prediction": pred,
                    "True_Label": true_label,
                    "Correct": is_correct,
                    "Reason": reason,
                    "Donation_Amount": donation["contribution"]["AMOUNT"],
                    "Error_Type": "FN" if true_label=="YES" and pred=="NO" else 
                                 ("FP" if true_label=="NO" and pred=="YES" else "Correct")
                }
                predictions.append(item)
                
            except Exception as e:
                continue
    
    tp, fp, tn, fn = confusion['tp'], confusion['fp'], confusion['tn'], confusion['fn']
    
    accuracy = (tp + tn) / max(1, total)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(0.001, precision + recall)
    
    metrics = {
        "total_samples": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn
    }
    
    results_path = os.path.join(output_dir, "simulation_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({
            "metrics": metrics,
            "predictions": predictions
        }, f, indent=2, ensure_ascii=False)
    
    positive_cases = [item for item in predictions if item["True_Label"] == "YES"]
    negative_cases = [item for item in predictions if item["True_Label"] == "NO"]
    false_negatives = [item for item in predictions if item["Error_Type"] == "FN"]
    false_positives = [item for item in predictions if item["Error_Type"] == "FP"]
    
    for err_type, cases in [("false_negatives", false_negatives), ("false_positives", false_positives)]:
        path = os.path.join(output_dir, f"{err_type}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2, ensure_ascii=False)
    
    return {
        "positive_cases": positive_cases,
        "negative_cases": negative_cases,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "metrics": metrics,
        "total_samples": total
    }

