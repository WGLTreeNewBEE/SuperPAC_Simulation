from difflib import SequenceMatcher
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.stats import mannwhitneyu


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data" / "election"
DYADS = DATA / "primary_general_weight_shift_2010_2024_pac_dyads.csv"
OUT_CSV = PROJECT_ROOT / "results" / "pac_weight_shift_by_outcome_2010_2024.csv"
OUT_PNG = PROJECT_ROOT / "fig" / "pac_weight_shift_by_outcome_2010_2024.png"
OUT_PDF = PROJECT_ROOT / "fig" / "pac_weight_shift_by_outcome_2010_2024.pdf"
WEIGHTS = ["Investment", "Ideology", "Competitiveness"]


def norm_name(value):
    value = str(value or "").upper()
    if "," in value:
        last, rest = value.split(",", 1)
        value = f"{rest} {last}"
    value = re.sub(r"\b(JR|SR|II|III|IV)\b", " ", value)
    return " ".join(re.sub(r"[^A-Z ]", " ", value).split())


def house_outcomes():
    h = pd.read_csv(DATA / "mit-1976-2024-house.csv", low_memory=False)
    h = h[
        h.year.isin(range(2010, 2025, 2))
        & h.stage.astype(str).str.upper().eq("GEN")
        & h["mode"].astype(str).str.upper().eq("TOTAL")
        & ~h["special"].astype(str).str.upper().eq("TRUE")
    ].copy()
    h["votes"] = pd.to_numeric(h.candidatevotes, errors="coerce").fillna(0)
    h["name_norm"] = h.candidate.map(norm_name)
    h = h[~h.name_norm.isin({"BLANK", "SCATTERING", "VOID", "UNDERVOTES", "OVERVOTES"})]
    h["district_norm"] = h.district.astype(int).astype(str).str.zfill(2)
    keys = ["year", "state_po", "district_norm", "name_norm"]
    h = h.groupby(keys, as_index=False).votes.sum()
    h["won"] = h.votes.eq(h.groupby(["year", "state_po", "district_norm"]).votes.transform("max"))
    return h


def candidate_stage_and_outcomes():
    d = pd.read_csv(DYADS)
    d = d[d.office_norm.eq("H")].copy()
    pac_stage = d.groupby(
        ["candidate_cycle_id", "year", "stage", "spe_id"], as_index=False
    )[WEIGHTS].mean()
    candidate_stage = pac_stage.groupby(
        ["candidate_cycle_id", "year", "stage"], as_index=False
    )[WEIGHTS].mean()

    meta = d.sort_values("candidate_cycle_id").drop_duplicates("candidate_cycle_id")[[
        "candidate_cycle_id", "year", "cand_name", "state_norm", "district_norm"
    ]].copy()
    meta["name_norm"] = meta.cand_name.map(norm_name)
    outcomes = house_outcomes()
    matched = []
    for _, row in meta.iterrows():
        pool = outcomes[
            outcomes.year.eq(row.year)
            & outcomes.state_po.eq(row.state_norm)
            & outcomes.district_norm.eq(str(row.district_norm).zfill(2))
        ]
        if pool.empty:
            continue
        scores = pool.name_norm.map(lambda n: SequenceMatcher(None, row.name_norm, n).ratio())
        idx = scores.idxmax()
        if scores.loc[idx] < .72:
            continue
        matched.append({
            "candidate_cycle_id": row.candidate_cycle_id,
            "won": bool(pool.loc[idx, "won"]),
            "match_score": float(scores.loc[idx]),
        })
    matched = pd.DataFrame(matched)
    out = candidate_stage.merge(matched, on="candidate_cycle_id", how="inner")
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    return out


def draw(data):
    plt.rcParams.update({
        "font.size": 28,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.labelsize": 36,
        "xtick.labelsize": 34,
        "ytick.labelsize": 32,
    })
    colors = {"Primary": "#CF6C55", "General": "#397EAF"}
    markers = {True: "o", False: "^"}
    labels = {True: "Winners", False: "Losers"}
    group = data.groupby(["year", "stage", "won"], as_index=False)[WEIGHTS].mean()
    paired = data.pivot(index=["candidate_cycle_id", "won"], columns="stage", values=WEIGHTS).dropna()
    outcome_counts = data.drop_duplicates("candidate_cycle_id").groupby("won").candidate_cycle_id.nunique()

    fig, ax = plt.subplots(figsize=(15.5, 11.0))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    rng = np.random.default_rng(20240715)
    for x, weight in enumerate(WEIGHTS):
        for won in [True, False]:
            wide = group[group.won.eq(won)].pivot(index="year", columns="stage", values=weight).dropna()
            if wide.empty:
                continue
            shared_jitter = np.clip(rng.normal(0, .009, len(wide)), -.018, .018)
            outcome_offset = -.018 if won else .018
            for stage, stage_offset in [("Primary", -.072), ("General", .072)]:
                vals = wide[stage].to_numpy(float)
                ellipse = Ellipse(
                    (x + stage_offset + outcome_offset, vals.mean()), .085,
                    max(2 * vals.std(ddof=1), .010),
                    facecolor=colors[stage], edgecolor=colors[stage], alpha=.08, lw=1,
                )
                ax.add_patch(ellipse)
            for j, (_, row) in enumerate(wide.iterrows()):
                x1 = x - .072 + outcome_offset + shared_jitter[j]
                x2 = x + .072 + outcome_offset + shared_jitter[j]
                ax.plot([x1, x2], [row.Primary, row.General], color="#ADB2B6", lw=1.7, alpha=.65, zorder=1)
            for stage, stage_offset in [("Primary", -.072), ("General", .072)]:
                vals = wide[stage].to_numpy(float)
                xs = x + stage_offset + outcome_offset + shared_jitter
                ax.scatter(xs, vals, s=125, marker=markers[won], color=colors[stage],
                           alpha=.78, edgecolors="white", linewidths=.85, zorder=2)
                ax.scatter(x + stage_offset + outcome_offset, vals.mean(), s=320,
                           marker=markers[won], color=colors[stage], edgecolor="#222222",
                           linewidth=2.0, zorder=3)
                ci95 = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals))
                ax.errorbar(x + stage_offset + outcome_offset, vals.mean(), yerr=ci95,
                            color="#222222", lw=2.0, capsize=5.5, zorder=4)

        # Candidate-level paired statistics and stage means.
        primary = paired[(weight, "Primary")].to_numpy(float)
        general = paired[(weight, "General")].to_numpy(float)
        paired_frame = paired.reset_index()
        candidate_change = paired_frame[(weight, "General")] - paired_frame[(weight, "Primary")]
        winner_change = candidate_change[paired_frame["won"].to_numpy(bool)]
        loser_change = candidate_change[~paired_frame["won"].to_numpy(bool)]
        delta_diff_p = mannwhitneyu(winner_change, loser_change, alternative="two-sided").pvalue
        delta_diff_text = "Δ-diff p < .001" if delta_diff_p < .001 else f"Δ-diff p = {delta_diff_p:.3f}".replace("0.", ".")
        overall_delta = general.mean() - primary.mean()
        cluster_min = group[weight].min()
        label_x = x
        label_top = cluster_min - .025
        ax.text(label_x, label_top, f"avg w = {primary.mean():.3f}",
                ha="center", va="center", fontsize=24, color=colors["Primary"], weight="bold")
        ax.text(label_x, label_top - .047, f"avg w = {general.mean():.3f}",
                ha="center", va="center", fontsize=24, color=colors["General"], weight="bold")
        ax.text(
            label_x, label_top - .098,
            f"Overall Δ = {overall_delta:+.3f}\n"
            f"Winner Δ = {winner_change.mean():+.3f}\n"
            f"Loser Δ = {loser_change.mean():+.3f}\n"
            f"{delta_diff_text}",
            ha="center", va="top", fontsize=19, color="#30343B", weight="bold", linespacing=1.15,
        )

    ax.set_xlim(-.38, 2.38)
    ax.set_ylim(-.32, .78)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(WEIGHTS)
    ax.set_ylabel("Mean learned weight")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#30363B")
        spine.set_linewidth(2.2)
    ax.grid(axis="y", color="#D6D9DC", lw=1.4, alpha=1.0)
    ax.set_axisbelow(True)

    color_handles = [Line2D([0], [0], marker="o", linestyle="none", color=colors[s], markersize=14, label=s) for s in ["Primary", "General"]]
    shape_handles = [
        Line2D([0], [0], marker=markers[w], linestyle="none", color="#555555", markersize=14,
               label=f"{labels[w]} (n = {int(outcome_counts.get(w, 0))})")
        for w in [True, False]
    ]
    ax.legend(
        handles=color_handles + shape_handles,
        frameon=False, loc="upper center", bbox_to_anchor=(.5, .997),
        ncol=4, handletextpad=.45, columnspacing=1.15,
        prop={"size": 19, "weight": "bold"},
    )
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    fig.subplots_adjust(left=.12, right=.98, bottom=.12, top=.88)
    fig.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"matched_candidate_cycles={data.candidate_cycle_id.nunique()}")
    print(data.groupby("won").candidate_cycle_id.nunique())
    print(group.to_string(index=False))


def main():
    draw(candidate_stage_and_outcomes())


if __name__ == "__main__":
    main()
