import json
import os
from openai import OpenAI

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-4o-mini"
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

FEATURE_NAMES = [
    "Investment_Ratio", "Ideology_Ratio", "Competitiveness_Ratio",
    "Avg_Amount_Normalized_Ratio", "Total_Count_Normalized_Ratio", "Incumbent_Ratio"
]


BASE_RULE_MATRIX = {
    "Investment": [1.0, 0.4, 0.4, 0.6, 0.6, 0.8],
    "Ideology": [0.4, 1.0, 0.6, 0.6, 0.4, 0.2],
    "Competitiveness": [0.4, 0.4, 1.0, 0.8, 0.6, 0.2],
}

def sanitize_matrix(initial_matrix, llm_matrix):
    sanitized = {}
    for view, init_row in initial_matrix.items():
        row = llm_matrix.get(view, init_row)
        if not isinstance(row, list) or len(row) != len(init_row):
            row = init_row
        new_row = []
        for x in row:
            try:
                v = float(x)
            except Exception:
                v = 0.0
            v = max(0.0, min(1.0, v))
            new_row.append(v)
        sanitized[view] = new_row
    return sanitized

def extract_json_block(text: str) -> str:
    text = text.strip()
    try:
        json.loads(text)
        return text
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and start < end:
        candidate = text[start:end + 1].strip()
        return candidate
    return text

def optimize_rule_matrix_dual(false_negatives, false_positives, current_rule, round_num=1):
    if client is None:
        raise ValueError("Set OPENAI_API_KEY before running rule-matrix optimization.")
    
    prompt = (
        f"We are in optimization round {round_num} of a PAC donation decision model.\n\n"
        "We model decisions using a 3×6 RULE MATRIX:\n"
        "Rows = [Investment, Ideology, Competitiveness] views.\n"
        "Columns = features: " + ", ".join(FEATURE_NAMES) + ".\n\n"
        "CURRENT MATRIX:\n" + json.dumps(current_rule, indent=2) + "\n\n"
        "KEY DESIGN PRINCIPLES:\n"
        "- Investment view should mainly care about Investment_Ratio, Incumbent_Ratio, and Avg_Amount.\n"
        "- Ideology view should mainly care about Ideology_Ratio, and secondarily about Investment_Ratio and Incumbent_Ratio.\n"
        "- Competitiveness view should care almost exclusively about Competitiveness_Ratio and only slightly about Avg_Amount/Total_Count.\n\n"
        
        "=== ERROR ANALYSIS CONTEXT ===\n"
        "We have two types of errors from our validation set:\n\n"
        
        "1) FALSE NEGATIVES (FN): Cases where the PAC DID donate (ground truth=YES), but our model predicted NO.\n"
        "   This means the model is TOO CONSERVATIVE or MISSES IMPORTANT SIGNALS.\n"
        "   Strategy: Identify which views are UNDERWEIGHTED or which features are IGNORED.\n\n"
        
        "2) FALSE POSITIVES (FP): Cases where the PAC did NOT donate (ground truth=NO), but our model predicted YES.\n"
        "   This means the model is TOO AGGRESSIVE or OVERWEIGHTS CERTAIN SIGNALS.\n"
        "   Strategy: Identify which views are OVEREMPHASIZED or which features are OVERUSED.\n\n"
        
        "=== REPRESENTATIVE FALSE NEGATIVES (FN) ===\n"
    )
    
    for i, c in enumerate(false_negatives[:6]):
        prompt += (
            f"FN Sample {i+1}:\n"
            f"- PAC: {c['PAC_Line']}\n"
            f"- Candidate: {c['Candidate_Line']}\n"
            f"- View Weights: {c['View_Weights']}\n"
            f"- Model Reason: {c['Reason'][:200]}...\n"
            f"- Actual Donation: ${c['Donation_Amount']}\n\n"
        )
    
    prompt += (
        "=== REPRESENTATIVE FALSE POSITIVES (FP) ===\n"
    )
    
    for i, c in enumerate(false_positives[:6]):
        prompt += (
            f"FP Sample {i+1}:\n"
            f"- PAC: {c['PAC_Line']}\n"
            f"- Candidate: {c['Candidate_Line']}\n"
            f"- View Weights: {c['View_Weights']}\n"
            f"- Model Reason: {c['Reason'][:200]}...\n"
            f"- Actual Donation: $0 (NO donation)\n\n"
        )
    
    prompt += (
        "=== OPTIMIZATION TASK ===\n"
        "Analyze the patterns across these FN and FP cases to identify systematic issues:\n\n"
        
        "For FALSE NEGATIVES (model too conservative):\n"
        "- Which view(s) are consistently UNDERWEIGHTED when they should be strong signals?\n"
        "- Which features are being ignored that actually matter for donation decisions?\n"
        "- What adjustment would make the model more sensitive to real donation opportunities?\n\n"
        
        "For FALSE POSITIVES (model too aggressive):\n"
        "- Which view(s) are consistently OVEREMPHASIZED, causing false donation predictions?\n"
        "- Which features are being overused as signals when they shouldn't trigger donations?\n"
        "- What adjustment would make the model more selective and reduce false alarms?\n\n"
        
        "CRITICAL RULES FOR ADJUSTMENT:\n"
        "1. BALANCE: Any increase to reduce FN must be offset by decreases elsewhere to avoid increasing FP, and vice versa.\n"
        "2. MODERATION: Adjust weights by ±0.2 at most per round to avoid drastic swings.\n"
        "3. PRINCIPLE PRESERVATION: Maintain the core design principles (e.g., Competitiveness view should remain focused on Competitiveness_Ratio).\n"
        "4. PATTERN-BASED: Only adjust features/views that show consistent problems across multiple samples, not isolated cases.\n\n"
        
        "=== OUTPUT FORMAT ===\n"
        "Propose a NEW 3×6 RULE MATRIX that addresses both FN and FP errors while maintaining balance.\n"
        "Output ONLY the JSON object in EXACTLY this format:\n"
        "{\n"
        '    "Investment": [6 numbers between 0 and 1],\n'
        '    "Ideology": [6 numbers between 0 and 1],\n'
        '    "Competitiveness": [6 numbers between 0 and 1]\n'
        "}\n"
        "Do NOT add explanations, comments, or extra keys. Just the JSON object.\n"
    )
    
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1000
        )
        raw = resp.choices[0].message.content.strip()
        
        pure_json = extract_json_block(raw)
        llm_matrix = json.loads(pure_json)
        optimized_matrix = sanitize_matrix(current_rule, llm_matrix)
        
        os.makedirs("optimization_logs", exist_ok=True)
        log_path = os.path.join("optimization_logs", f"round_{round_num}_raw_response.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(raw)
        
        return optimized_matrix
        
    except Exception as e:
        return current_rule
