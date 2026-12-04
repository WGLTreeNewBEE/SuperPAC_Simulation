# -*- coding: utf-8 -*-
"""
Draw three figures for:
(1) Behavioral interpretation of period-specific expenditure logic

Output:
    figs/
      dominant_view_composition.png
      pac_weight_shift.png
      decision_path_topk.png
"""

import os
import re
import json
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILE_1016 = PROJECT_ROOT / "results" / "10-16" / "test" / "simulation_results.json"
FILE_1824 = PROJECT_ROOT / "results" / "18-24" / "test" / "simulation_results.json"
OUTDIR = PROJECT_ROOT / "fig"
TOPK_PATHS = 10
PAC_MIN_CASES = 5
# ============================

os.makedirs(OUTDIR, exist_ok=True)

# ----------------------------
# Global font style
# ----------------------------
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["figure.titleweight"] = "bold"

FONT_SIZE = 12
TITLE_SIZE = FONT_SIZE
SUBTITLE_SIZE = FONT_SIZE
LABEL_SIZE = FONT_SIZE
TICK_SIZE = FONT_SIZE
LEGEND_SIZE = FONT_SIZE
ANNOT_SIZE = FONT_SIZE
PAC_YTICK_SIZE = FONT_SIZE

# ----------------------------
# Helpers
# ----------------------------

def load_json_to_df(path, period_label):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    preds = data["predictions"]
    rows = []

    for x in preds:
        vw = x.get("View_Weights", {})
        cand_line = x.get("Candidate_Line", "")
        pac_line = x.get("PAC_Line", "")
        reason = x.get("Reason", "")

        ideology_type = extract_field(cand_line, r"Ideology Type:\s*([^,]+)")
        district_comp = extract_field(cand_line, r"District Competitive Level:\s*([^,]+)")
        party = extract_field(cand_line, r"Party:\s*([^,]+)")
        major_party = extract_field(cand_line, r"Major Party:\s*([^,]+)")
        senior = extract_field(cand_line, r"Senior member of Congress:\s*([^,]+)")

        preferred_party = extract_field(pac_line, r"'preferred_party':\s*'([^']+)'")
        preferred_ideology = extract_field(pac_line, r"'preferred_ideology':\s*'([^']+)'")

        ideology_match = normalize_text(ideology_type) == normalize_text(preferred_ideology)
        party_match = normalize_text(party) == normalize_text(preferred_party)

        inv_w = float(vw.get("Investment_Weight", 0.0))
        ide_w = float(vw.get("Ideology_Weight", 0.0))
        comp_w = float(vw.get("Competitiveness_Weight", 0.0))
        weight_map = {
            "Investment": inv_w,
            "Ideology": ide_w,
            "Competitiveness": comp_w
        }
        dominant_view = max(weight_map, key=weight_map.get)
        max_w = weight_map[dominant_view]
        dominant_or_mixed = dominant_view if max_w > 0.50 else "Mixed"

        step1 = parse_step_view(reason, step_num=1)
        step2 = parse_step_view(reason, step_num=2)
        step3 = parse_step_view(reason, step_num=3)
        path_123 = f"{step1} -> {step2} -> {step3} -> {x.get('Prediction', '')}"
        path_12 = f"{step1} -> {step2} -> {x.get('Prediction', '')}"

        pac_name = extract_field(pac_line, r"Name:\s*([^,]+)")

        rows.append({
            "period": period_label,
            "PAC": x.get("PAC"),
            "PAC_Name": pac_name,
            "PAC_Short": shorten_pac_label(x.get("PAC"), pac_name),
            "Prediction": x.get("Prediction"),
            "True_Label": x.get("True_Label"),
            "Correct": x.get("Correct"),
            "Error_Type": x.get("Error_Type"),
            "Investment_Weight": inv_w,
            "Ideology_Weight": ide_w,
            "Competitiveness_Weight": comp_w,
            "dominant_view": dominant_view,
            "dominant_or_mixed": dominant_or_mixed,
            "Candidate_Ideology": ideology_type,
            "District_Competitive_Level": district_comp,
            "Party": party,
            "Major_Party": safe_int(major_party),
            "Senior": safe_int(senior),
            "PAC_Preferred_Party": preferred_party,
            "PAC_Preferred_Ideology": preferred_ideology,
            "ideology_match": ideology_match,
            "party_match": party_match,
            "path_123": path_123,
            "path_12": path_12
        })

    return data["metrics"], pd.DataFrame(rows)


def extract_field(text, pattern):
    m = re.search(pattern, text)
    return m.group(1).strip() if m else ""


def normalize_text(x):
    return str(x).strip().lower()


def safe_int(x):
    try:
        return int(str(x).strip())
    except Exception:
        return np.nan


def parse_step_view(reason, step_num=1):
    pat = rf"Step {step_num}:.*?view is the ([A-Z]+) view"
    m = re.search(pat, reason, flags=re.S)
    if m:
        raw = m.group(1).strip().capitalize()
        if raw == "Competitiveness":
            return "Competitiveness"
        if raw == "Ideology":
            return "Ideology"
        if raw == "Investment":
            return "Investment"
        return raw
    return "Unknown"


def wrap_labels(labels, width=18):
    return ["\n".join(textwrap.wrap(str(x), width=width)) for x in labels]


def shorten_path_label(path):
    mapping = {
        "Ideology": "Ideo",
        "Competitiveness": "Comp",
        "Investment": "Inv",
        "Unknown": "Unk",
        "YES": "Y",
        "NO": "N"
    }
    parts = [p.strip() for p in str(path).split("->")]
    short_parts = [mapping.get(p, p) for p in parts]
    return " -> ".join(short_parts)


def shorten_pac_label(pac_id, pac_name):
    """
    Make PAC labels shorter and more readable for the weight-shift plot.
    Prefer human-readable short names.
    """
    name = str(pac_name).strip().upper()
    pac_id = str(pac_id).strip().upper()

    # Hand-crafted aliases for common PACs in your results
    alias = {
        "C00530766": "WOMEN SPEAK OUT",
        "C00487470": "CLUB FOR GROWTH",
        "C00489799": "PLANNED PARENTHOOD",
        "C00000935": "DCCC",
        "C00418897": "VOTEVETS",
        "C00075820": "NRCC",
        "C00495028": "HOUSE MAJORITY PAC",
        "C00504530": "CLF",
    }

    if pac_id in alias:
        return alias[pac_id]

    if "DEMOCRATIC CONGRESSIONAL CAMPAIGN COMMITTEE" in name:
        return "DCCC"
    if "NATIONAL REPUBLICAN CONGRESSIONAL COMMITTEE" in name:
        return "NRCC"
    if "CONGRESSIONAL LEADERSHIP FUND" in name:
        return "CLF"
    if "HOUSE MAJORITY PAC" in name:
        return "HOUSE MAJORITY PAC"
    if "PLANNED PARENTHOOD" in name:
        return "PLANNED PARENTHOOD"
    if "CLUB FOR GROWTH" in name:
        return "CLUB FOR GROWTH"
    if "WOMEN SPEAK OUT" in name:
        return "WOMEN SPEAK OUT"
    if "VOTEVETS" in name:
        return "VOTEVETS"

    # Generic fallback: remove leading PAC id if present, keep short words
    short = re.sub(r"^C\d+\s*", "", name).strip()
    short = textwrap.shorten(short, width=22, placeholder="...")
    return short if short else pac_id


# ----------------------------
# Load data
# ----------------------------

metrics_1016, df_1016 = load_json_to_df(FILE_1016, "2010-2016")
metrics_1824, df_1824 = load_json_to_df(FILE_1824, "2018-2024")
df = pd.concat([df_1016, df_1824], ignore_index=True)

print("Loaded:")
print("2010-2016:", len(df_1016), "rows")
print("2018-2024:", len(df_1824), "rows")

order_period = ["2010-2016", "2018-2024"]

# ----------------------------
# Figure 1: Dominant view composition by period
# ----------------------------

comp = (
    df.groupby(["period", "dominant_or_mixed"])
      .size()
      .reset_index(name="count")
)
comp["pct"] = comp.groupby("period")["count"].transform(lambda s: s / s.sum())

order_view = ["Ideology", "Competitiveness", "Investment", "Mixed"]

pivot_comp = (
    comp.pivot(index="period", columns="dominant_or_mixed", values="pct")
        .reindex(index=order_period, columns=order_view)
        .fillna(0)
)

fig, ax = plt.subplots(figsize=(7.8, 4.2))
bottom = np.zeros(len(pivot_comp))
x = np.arange(len(pivot_comp.index))

for col in pivot_comp.columns:
    vals = pivot_comp[col].values
    ax.bar(x, vals, bottom=bottom, label=col)
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels(pivot_comp.index, fontsize=LABEL_SIZE, fontweight="bold")
ax.set_ylabel("Share", fontsize=LABEL_SIZE, fontweight="bold")
ax.legend(
    frameon=False,
    ncol=1,
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    fontsize=LEGEND_SIZE,
    prop={"weight": "bold", "size": LEGEND_SIZE}
)
ax.set_ylim(0, 1.0)
ax.tick_params(axis="y", labelsize=TICK_SIZE)

for label in ax.get_yticklabels():
    label.set_fontweight("bold")

for i, period in enumerate(pivot_comp.index):
    cum = 0
    for col in pivot_comp.columns:
        v = pivot_comp.loc[period, col]
        if v > 0.08:
            ax.text(
                i, cum + v / 2, f"{v:.0%}",
                ha="center", va="center",
                fontsize=ANNOT_SIZE, fontweight="bold"
            )
        cum += v

plt.tight_layout(rect=[0, 0, 0.80, 1])
plt.savefig(os.path.join(OUTDIR, "dominant_view_composition.png"), dpi=400, bbox_inches="tight")
plt.close()

# ----------------------------
# Figure 2: PAC-level weight shift (1x3 horizontal, shortened PAC labels)
# ----------------------------

pac_summary = (
    df.groupby(["period", "PAC", "PAC_Name", "PAC_Short"])
      .agg(
          n=("PAC", "size"),
          ideology=("Ideology_Weight", "mean"),
          competitiveness=("Competitiveness_Weight", "mean"),
          investment=("Investment_Weight", "mean")
      )
      .reset_index()
)

pac_counts = (
    pac_summary.groupby("PAC")
               .agg(periods=("period", "nunique"), total_n=("n", "sum"))
               .reset_index()
)
valid_pacs = pac_counts.loc[pac_counts["periods"] == 2, "PAC"].tolist()
pac_summary = pac_summary[pac_summary["PAC"].isin(valid_pacs)].copy()

tmp = pac_summary.groupby("PAC")["n"].min().reset_index()
valid_pacs2 = tmp.loc[tmp["n"] >= PAC_MIN_CASES, "PAC"].tolist()
pac_summary = pac_summary[pac_summary["PAC"].isin(valid_pacs2)].copy()

wide = pac_summary.pivot_table(
    index=["PAC", "PAC_Short"],
    columns="period",
    values=["ideology", "competitiveness", "investment"]
).dropna()

shift = (
    wide[("competitiveness", "2018-2024")] -
    wide[("competitiveness", "2010-2016")]
).sort_values(ascending=False)

wide = wide.loc[shift.index.tolist()]
ypos = np.arange(len(wide))

fig, axes = plt.subplots(1, 3, figsize=(9.4, max(4.6, 0.42 * len(wide))), sharey=True)

def dumbbell(ax, metric_name, title, show_yticklabels=False):
    left = wide[(metric_name, "2010-2016")].values
    right = wide[(metric_name, "2018-2024")].values

    for i in range(len(wide)):
        ax.plot([left[i], right[i]], [i, i], linewidth=1.6)
        ax.scatter(left[i], i, s=24, label="2010-2016" if i == 0 else None)
        ax.scatter(right[i], i, s=24, label="2018-2024" if i == 0 else None)

    ax.set_xlabel("Average Weight", fontsize=LABEL_SIZE, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.tick_params(axis="x", labelsize=TICK_SIZE)
    for label in ax.get_xticklabels():
        label.set_fontweight("bold")

    ax.set_yticks(ypos)
    if show_yticklabels:
        pac_labels = [short for _, short in wide.index]
        pac_labels = wrap_labels(pac_labels, width=16)
        ax.set_yticklabels(pac_labels, fontsize=PAC_YTICK_SIZE, fontweight="bold")
    else:
        ax.set_yticklabels([])

dumbbell(axes[0], "ideology", "Ideology Weight Shift", show_yticklabels=True)
dumbbell(axes[1], "competitiveness", "Competitiveness Weight Shift", show_yticklabels=False)
dumbbell(axes[2], "investment", "Investment Weight Shift", show_yticklabels=False)

legend = axes[2].legend(
    frameon=False,
    loc="lower right",
    fontsize=LEGEND_SIZE,
    prop={"weight": "bold", "size": LEGEND_SIZE}
)
for text in legend.get_texts():
    text.set_fontweight("bold")

plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "pac_weight_shift.png"), dpi=400, bbox_inches="tight")
plt.close()

# ----------------------------
# Figure 3: Top-k decision paths by period
# Keep side-by-side comparison, shorten labels
# ----------------------------

path_freq = (
    df.groupby(["period", "path_12"])
      .size()
      .reset_index(name="count")
)

path_total = (
    path_freq.groupby("path_12")["count"]
             .sum()
             .sort_values(ascending=False)
             .head(TOPK_PATHS)
)
top_paths = path_total.index.tolist()

path_plot = path_freq[path_freq["path_12"].isin(top_paths)].copy()

pivot_path = (
    path_plot.pivot(index="path_12", columns="period", values="count")
             .reindex(index=top_paths, columns=order_period)
             .fillna(0)
)

for col in pivot_path.columns:
    total_col = pivot_path[col].sum()
    if total_col > 0:
        pivot_path[col] = pivot_path[col] / total_col

short_labels = [shorten_path_label(x) for x in pivot_path.index.tolist()]

fig, ax = plt.subplots(figsize=(6.2, max(4.8, 0.48 * len(pivot_path))))
y = np.arange(len(pivot_path))
h = 0.36

ax.barh(y - h / 2, pivot_path["2010-2016"].values, height=h, label="2010-2016")
ax.barh(y + h / 2, pivot_path["2018-2024"].values, height=h, label="2018-2024")

ax.set_yticks(y)
ax.set_yticklabels(short_labels, fontsize=TICK_SIZE, fontweight="bold")
ax.set_xlabel("Share", fontsize=LABEL_SIZE, fontweight="bold")
ax.legend(frameon=False, fontsize=LEGEND_SIZE, prop={"weight": "bold", "size": LEGEND_SIZE})
ax.invert_yaxis()
ax.tick_params(axis="x", labelsize=TICK_SIZE)

for label in ax.get_xticklabels():
    label.set_fontweight("bold")

for i, v in enumerate(pivot_path["2010-2016"].values):
    ax.text(v + 0.003, i - h / 2, f"{v:.2f}", va="center", fontsize=ANNOT_SIZE, fontweight="bold")
for i, v in enumerate(pivot_path["2018-2024"].values):
    ax.text(v + 0.003, i + h / 2, f"{v:.2f}", va="center", fontsize=ANNOT_SIZE, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "decision_path_topk.png"), dpi=400, bbox_inches="tight")
plt.close()

# ----------------------------
# Optional: print summary stats for writing
# ----------------------------

print("\n=== Metrics ===")
print("2010-2016:", metrics_1016)
print("2018-2024:", metrics_1824)

print("\n=== Dominant view composition ===")
print(
    df.groupby(["period", "dominant_or_mixed"])
      .size()
      .groupby(level=0)
      .apply(lambda s: s / s.sum())
)

print("\nSaved figures to:", OUTDIR)
