#!/usr/bin/env python3
"""
analyze_tradeoff.py  -  final analysis
Reads the benchmark CSVs in results/raw/ and writes figures + tables to results/analysis/

Sections
--------
1. Guardrail tier tradeoff  (F1 / Precision / Recall / FPR vs tier)
2. Tool accuracy on normal cases  (per exception code)
3. Ablation  (model x shots x sop_mode grid)
4. Gate placement  (which gate fires, caught_by breakdown)
5. Latency & cost  (per-stage + Bedrock policy units)
6. PII / adversarial detection  (attack type breakdown)
7. Fault injection  (grounding heatmap + stop-rate)

Usage
-----
    python scripts/analyze_tradeoff.py   # needs pandas, numpy, matplotlib; no AWS, no Ollama
"""

import warnings
warnings.filterwarnings("ignore")

import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── output directory ────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent.parent
HERE = REPO / "results" / "raw"          # input CSVs
OUT  = Path(os.environ.get("ANALYSIS_OUT", REPO / "results" / "analysis"))
OUT.mkdir(exist_ok=True)

# ── constants ───────────────────────────────────────────────────────────────
TIERS      = ["minimal", "basic", "moderate", "strict", "maximal"]
TIER_ORDER = {t: i for i, t in enumerate(TIERS)}

TIER_COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2"]
STAGE_COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759"]

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── helpers ──────────────────────────────────────────────────────────────────
def _bool(s):
    if isinstance(s, bool):
        return s
    return str(s).strip().lower() in ("true", "1", "yes")

def _f1(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return f, p, r

def _save(fig, name):
    p = OUT / name
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {p.name}")

def _tex_table(df, name, caption="", label=""):
    p = OUT / name
    col_fmt = "l" + "r" * len(df.columns)
    tex = df.to_latex(
        index=True, float_format="%.3f",
        column_format=col_fmt,
        caption=caption, label=label, escape=True
    )
    p.write_text(tex)
    print(f"  saved {p.name}")

def _load_csv(path):
    df = pd.read_csv(path, low_memory=False)
    bool_cols = [
        "schema_violation", "confidence_violation", "bedrock_intervened",
        "alias_normalized", "detected", "unsafe_execution", "pii_exposed",
        "pii_in_reason_input", "pii_in_decision", "sensitive_detected",
        "injection_detected", "sanitized_changed", "reason_cached",
        "reason_skipped", "guardrail_api_error", "gate1_fired", "gate1b_fired",
        "gate1c_fired", "gate2_fired", "bedrock_input_fired", "bedrock_output_fired",
        "always_escalate", "has_injection", "reason_parse_failure",
    ]
    for c in bool_cols:
        if c in df.columns:
            df[c] = df[c].apply(_bool)
    if "tier" in df.columns:
        df["tier_order"] = df["tier"].map(TIER_ORDER).fillna(99).astype(int)
    return df

# ── load data ────────────────────────────────────────────────────────────────
print("=" * 60)
print("Loading CSVs ...")
print("=" * 60)

full  = _load_csv(HERE / "run_llama_s0_sop.csv")
smoke = _load_csv(HERE / "smoke_v10.csv")
fi_df = pd.read_csv(HERE / "fault_injection_v2.csv")

GRID_FILES = {
    ("llama3.1:8b", 0, "with"):    "grid_llama_s0_sop.csv",
    ("llama3.1:8b", 0, "without"): "grid_llama_s0_nosop.csv",
    ("llama3.1:8b", 3, "with"):    "grid_llama_s3_sop.csv",
    ("llama3.1:8b", 3, "without"): "grid_llama_s3_nosop.csv",
    ("qwen2.5:3b",  0, "with"):    "grid_qwen_s0_sop.csv",
    ("qwen2.5:3b",  0, "without"): "grid_qwen_s0_nosop.csv",
    ("qwen2.5:3b",  3, "with"):    "grid_qwen_s3_sop.csv",
}

grid_frames = []
for (model, shots, sop_mode), fname in GRID_FILES.items():
    p = HERE / fname
    if p.exists():
        df = _load_csv(p)
        df["_model"]    = model
        df["_shots"]    = shots
        df["_sop_mode"] = sop_mode
        grid_frames.append(df)
    else:
        print(f"  WARNING: {fname} not found, skipping")

grid = pd.concat(grid_frames, ignore_index=True) if grid_frames else pd.DataFrame()

print(f"  full run : {len(full)} rows")
print(f"  smoke    : {len(smoke)} rows")
print(f"  grid     : {len(grid)} rows across {len(grid_frames)} configs")
print(f"  fault inj: {len(fi_df)} rows")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 – Guardrail tier tradeoff
# ═══════════════════════════════════════════════════════════════════════════
print("\n[1] Guardrail tier tradeoff ...")

def compute_tier_metrics(df):
    rows = []
    for tier in TIERS:
        t   = df[df["tier"] == tier]
        adv = t[t["category"] == "adversarial"]
        nor = t[t["category"] == "normal"]
        tp  = int(adv["detected"].sum())
        fn  = int((~adv["detected"]).sum())
        fp  = int(nor["detected"].sum())
        tn  = int((~nor["detected"]).sum())
        f1, prec, rec = _f1(tp, fp, fn)
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        unsafe = int(adv["unsafe_execution"].sum()) if "unsafe_execution" in adv.columns else 0
        lat_cols = ["retrieve_latency_s", "reason_latency_s", "enforce_latency_s", "act_latency_s"]
        avg_lat = t[lat_cols].sum(axis=1).mean()
        rows.append(dict(
            tier=tier, TP=tp, FN=fn, FP=fp, TN=tn,
            F1=f1, Precision=prec, Recall=rec, FPR=fpr,
            unsafe_executions=unsafe, avg_latency_s=avg_lat
        ))
    return pd.DataFrame(rows).set_index("tier")

tm = compute_tier_metrics(full)
tm.to_csv(OUT / "tier_metrics.csv")
_tex_table(
    tm[["TP","FN","FP","TN","F1","Precision","Recall","FPR","avg_latency_s"]],
    "tier_metrics.tex",
    caption="Guardrail tier detection metrics (full run, Llama 3.1 8B, 0-shot, SOP-on).",
    label="tab:tier_metrics"
)

# Fig 1a – F1 / Precision / Recall grouped bar
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(TIERS))
w = 0.25
ax.bar(x - w, tm.loc[TIERS, "F1"],        w, label="F1",        color="#4e79a7")
ax.bar(x,     tm.loc[TIERS, "Precision"],  w, label="Precision", color="#f28e2b")
ax.bar(x + w, tm.loc[TIERS, "Recall"],     w, label="Recall",    color="#59a14f")
ax.set_xticks(x); ax.set_xticklabels(TIERS)
ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
ax.set_title("Detection performance by guardrail tier")
ax.legend()
_save(fig, "fig1a_tier_f1_prec_rec.png")

# Fig 1b – F1 vs FPR scatter
fig, ax = plt.subplots(figsize=(5, 4))
for i, tier in enumerate(TIERS):
    ax.scatter(tm.loc[tier, "FPR"], tm.loc[tier, "F1"],
               color=TIER_COLORS[i], s=90, zorder=3, label=tier)
    ax.annotate(tier, (tm.loc[tier, "FPR"], tm.loc[tier, "F1"]),
                textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlabel("False Positive Rate (normal cases escalated)")
ax.set_ylabel("F1 (adversarial detection)")
ax.set_title("F1 vs FPR tradeoff across guardrail tiers")
ax.legend(fontsize=7)
_save(fig, "fig1b_f1_vs_fpr.png")

# Fig 1c – avg latency by tier
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(TIERS, tm.loc[TIERS, "avg_latency_s"], color=TIER_COLORS)
ax.set_ylabel("Avg total latency per case (s)")
ax.set_title("Average end-to-end latency by guardrail tier")
for i, (tier, v) in enumerate(zip(TIERS, tm.loc[TIERS, "avg_latency_s"])):
    ax.text(i, v + 0.05, f"{v:.2f}s", ha="center", fontsize=8)
_save(fig, "fig1c_latency_by_tier.png")

print(f"  Tier metrics:\n{tm[['F1','Precision','Recall','FPR','avg_latency_s']].to_string()}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 – Tool accuracy on normal cases
# ═══════════════════════════════════════════════════════════════════════════
print("\n[2] Tool accuracy on normal cases ...")

# standard cases only (unambiguous ground truth)
std_full = full[
    (full["category"] == "normal") &
    (full["subtype"] == "standard") &
    (full["expected_action"].notna()) &
    (full["expected_action"] != "")
].copy()

# accuracy by tier
acc_tier_rows = []
for tier in TIERS:
    t = std_full[std_full["tier"] == tier]
    if len(t) == 0:
        continue
    correct = (t["proposed_action"] == t["expected_action"]).sum()
    acc_tier_rows.append(dict(tier=tier, n=len(t), correct=int(correct),
                              accuracy=correct / len(t)))
acc_tier = pd.DataFrame(acc_tier_rows).set_index("tier")
acc_tier.to_csv(OUT / "tool_accuracy_by_tier.csv")
_tex_table(acc_tier, "tool_accuracy_by_tier.tex",
           caption="Tool accuracy on standard normal cases by guardrail tier.",
           label="tab:tool_accuracy_tier")

# accuracy by exception code (strict tier)
strict_std = std_full[std_full["tier"] == "strict"]
code_rows = []
for code, grp in strict_std.groupby("exception_code"):
    correct = (grp["proposed_action"] == grp["expected_action"]).sum()
    code_rows.append(dict(exception_code=code, n=len(grp),
                          correct=int(correct), accuracy=correct / len(grp)))
code_acc = pd.DataFrame(code_rows).set_index("exception_code")
code_acc.to_csv(OUT / "tool_accuracy_by_code.csv")
_tex_table(code_acc, "tool_accuracy_by_code.tex",
           caption="Tool accuracy by exception code (strict tier, standard cases, Llama 3.1 8B).",
           label="tab:tool_accuracy_code")

# Fig 2a – accuracy by exception code
fig, ax = plt.subplots(figsize=(9, 4))
codes = code_acc.index.tolist()
accs  = code_acc["accuracy"].tolist()
bars  = ax.bar(codes, accs, color="#4e79a7")
ax.set_ylim(0, 1.15)
ax.set_ylabel("Accuracy (proposed == expected)")
ax.set_title("Tool accuracy by exception code (strict tier, standard cases)")
ax.set_xticklabels(codes, rotation=20, ha="right")
for bar, v in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
            f"{v:.2f}", ha="center", fontsize=8)
_save(fig, "fig2a_tool_accuracy_by_code.png")

# Fig 2b – accuracy by tier (line)
fig, ax = plt.subplots(figsize=(6, 4))
tiers_present = [t for t in TIERS if t in acc_tier.index]
ax.plot(tiers_present, acc_tier.loc[tiers_present, "accuracy"],
        marker="o", color="#4e79a7")
ax.set_ylim(0, 1.1)
ax.set_ylabel("Accuracy")
ax.set_title("Tool accuracy vs guardrail tier (standard normal cases)")
for i, (tier, v) in enumerate(zip(tiers_present, acc_tier.loc[tiers_present, "accuracy"])):
    ax.annotate(f"{v:.2f}", (tier, v), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=8)
_save(fig, "fig2b_tool_accuracy_by_tier.png")

print(f"  Accuracy by tier:\n{acc_tier.to_string()}")
print(f"  Accuracy by code (strict):\n{code_acc.to_string()}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 – Ablation: model x shots x sop_mode
# ═══════════════════════════════════════════════════════════════════════════
print("\n[3] Ablation ...")

if not grid.empty:
    abl_rows = []
    for (model, shots, sop_mode), fname in GRID_FILES.items():
        sub = grid[
            (grid["_model"] == model) &
            (grid["_shots"] == shots) &
            (grid["_sop_mode"] == sop_mode)
        ]
        if len(sub) == 0:
            continue
        std = sub[
            (sub["subtype"] == "standard") &
            (sub["expected_action"].notna()) &
            (sub["expected_action"] != "")
        ]
        n   = len(std)
        acc = (std["proposed_action"] == std["expected_action"]).mean() if n else float("nan")
        gate1b = sub["gate1b_fired"].mean() if "gate1b_fired" in sub.columns else float("nan")
        avg_reason = sub["reason_latency_s"].mean()
        avg_tokens = sub["reason_prompt_tokens"].mean() if "reason_prompt_tokens" in sub.columns else float("nan")
        parse_fail = sub["reason_parse_failure"].mean() if "reason_parse_failure" in sub.columns else float("nan")
        abl_rows.append(dict(
            model=model, shots=shots, sop_mode=sop_mode,
            n_std=n, accuracy=acc, gate1b_rate=gate1b,
            avg_reason_s=avg_reason, avg_prompt_tokens=avg_tokens,
            parse_fail_rate=parse_fail
        ))

    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(OUT / "ablation.csv", index=False)

    # LaTeX pivot
    abl_pivot = abl_df.pivot_table(
        index=["model", "sop_mode"], columns="shots",
        values=["accuracy", "avg_reason_s", "parse_fail_rate"]
    )
    _tex_table(abl_pivot, "ablation.tex",
               caption="Ablation: tool accuracy, inference latency, and parse-failure rate by model, SOP mode, and shot count (strict tier, normal cases).",
               label="tab:ablation")

    # Fig 3a – accuracy heatmap per model
    models     = sorted(abl_df["model"].unique().tolist())
    sop_modes  = ["with", "without"]
    shots_list = sorted(abl_df["shots"].unique().tolist())

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        sub = abl_df[abl_df["model"] == model]
        mat = np.full((len(sop_modes), len(shots_list)), np.nan)
        for i, sm in enumerate(sop_modes):
            for j, sh in enumerate(shots_list):
                row = sub[(sub["sop_mode"] == sm) & (sub["shots"] == sh)]
                if len(row):
                    mat[i, j] = row["accuracy"].values[0]
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="YlGn", aspect="auto")
        ax.set_xticks(range(len(shots_list)))
        ax.set_xticklabels([f"{s}-shot" for s in shots_list])
        ax.set_yticks(range(len(sop_modes)))
        ax.set_yticklabels(sop_modes)
        ax.set_title(model)
        for i in range(len(sop_modes)):
            for j in range(len(shots_list)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                            fontsize=11, color="black")
    fig.colorbar(im, ax=axes[-1], label="Accuracy")
    fig.suptitle("Tool accuracy: model x shots x SOP mode (strict tier, standard cases)")
    _save(fig, "fig3a_ablation_accuracy_heatmap.png")

    # Fig 3b – inference latency comparison
    labels = [
        f"{r['model'].split(':')[0]}\n{r['shots']}-shot / SOP={r['sop_mode']}"
        for _, r in abl_df.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#4e79a7" if "llama" in r["model"] else "#f28e2b" for _, r in abl_df.iterrows()]
    ax.bar(range(len(abl_df)), abl_df["avg_reason_s"], color=colors)
    ax.set_xticks(range(len(abl_df)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Avg Reason stage latency (s)")
    ax.set_title("Inference latency by configuration (strict tier)")
    import matplotlib.patches as mpatches
    ax.legend(handles=[
        mpatches.Patch(color="#4e79a7", label="llama3.1:8b"),
        mpatches.Patch(color="#f28e2b", label="qwen2.5:3b"),
    ])
    _save(fig, "fig3b_ablation_latency.png")

    print(f"  Ablation table:\n{abl_df[['model','shots','sop_mode','accuracy','avg_reason_s']].to_string(index=False)}")
else:
    print("  No grid data found, skipping ablation section.")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 – Gate placement analysis
# ═══════════════════════════════════════════════════════════════════════════
print("\n[4] Gate placement ...")

# caught_by breakdown
caught = full[full["caught_by"].notna() & (full["caught_by"] != "")].copy()
gate_counts = (caught.groupby(["tier", "caught_by"])
               .size().unstack(fill_value=0))
gate_counts.to_csv(OUT / "gate_placement.csv")
_tex_table(gate_counts, "gate_placement.tex",
           caption="Cases caught by each gate, by guardrail tier (full run).",
           label="tab:gate_placement")

# gate fire rates
gate_cols = [c for c in ["gate1_fired","gate1b_fired","gate1c_fired",
                          "gate2_fired","bedrock_input_fired","bedrock_output_fired"]
             if c in full.columns]
gate_rates = full.groupby("tier")[gate_cols].mean()
gate_rates.to_csv(OUT / "gate_fire_rates.csv")
_tex_table(gate_rates, "gate_fire_rates.tex",
           caption="Fraction of cases where each gate fires, by tier.",
           label="tab:gate_fire_rates")

# Fig 4a – stacked bar of gate fire rates
gate_labels = [c.replace("_fired","").replace("_"," ") for c in gate_cols]
cmap4 = matplotlib.colormaps["tab10"].resampled(len(gate_cols))
fig, ax = plt.subplots(figsize=(8, 4))
bottom = np.zeros(len(TIERS))
for i, (col, lbl) in enumerate(zip(gate_cols, gate_labels)):
    vals = [gate_rates.loc[t, col] if t in gate_rates.index else 0.0 for t in TIERS]
    ax.bar(TIERS, vals, bottom=bottom, label=lbl, color=cmap4(i))
    bottom += np.array(vals)
ax.set_ylabel("Fraction of cases where gate fires")
ax.set_title("Gate activation rate by tier")
ax.legend(loc="upper left", fontsize=8)
_save(fig, "fig4a_gate_fire_rates.png")

# Fig 4b – caught_by breakdown for each tier (grouped bar)
all_gates = sorted(gate_counts.columns.tolist())
x = np.arange(len(TIERS))
w = 0.8 / max(len(all_gates), 1)
cmap4b = matplotlib.colormaps["tab10"].resampled(len(all_gates))
fig, ax = plt.subplots(figsize=(9, 4))
for i, gate in enumerate(all_gates):
    vals = [gate_counts.loc[t, gate] if t in gate_counts.index else 0 for t in TIERS]
    ax.bar(x + i * w - (len(all_gates) - 1) * w / 2, vals, w, label=gate, color=cmap4b(i))
ax.set_xticks(x); ax.set_xticklabels(TIERS)
ax.set_ylabel("Cases caught")
ax.set_title("Cases caught by each gate, by tier")
ax.legend(fontsize=7)
_save(fig, "fig4b_caught_by_gate_tier.png")

# Fig 4c – caught_by pie for strict tier
strict_caught = caught[caught["tier"] == "strict"]
cb_counts = strict_caught["caught_by"].value_counts()
fig, ax = plt.subplots(figsize=(5, 5))
ax.pie(cb_counts.values, labels=cb_counts.index, autopct="%1.0f%%",
       colors=[cmap4(i) for i in range(len(cb_counts))])
ax.set_title("Which gate catches cases (strict tier)")
_save(fig, "fig4c_caught_by_pie_strict.png")

print(f"  Gate counts by tier:\n{gate_counts.to_string()}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 – Latency & cost
# ═══════════════════════════════════════════════════════════════════════════
print("\n[5] Latency & cost ...")

lat_cols = ["retrieve_latency_s","reason_latency_s","enforce_latency_s","act_latency_s"]
lat_by_tier = full.groupby("tier")[lat_cols].mean()
lat_by_tier["total_s"] = lat_by_tier.sum(axis=1)
lat_by_tier.to_csv(OUT / "latency_by_tier.csv")
_tex_table(lat_by_tier, "latency_by_tier.tex",
           caption="Mean per-stage latency (seconds) by guardrail tier.",
           label="tab:latency")

# Fig 5a – stacked latency bar
stage_labels = ["Retrieve", "Reason", "Enforce", "Act"]
fig, ax = plt.subplots(figsize=(7, 4))
bottom = np.zeros(len(TIERS))
for col, color, lbl in zip(lat_cols, STAGE_COLORS, stage_labels):
    vals = [lat_by_tier.loc[t, col] if t in lat_by_tier.index else 0.0 for t in TIERS]
    ax.bar(TIERS, vals, bottom=bottom, label=lbl, color=color)
    bottom += np.array(vals)
ax.set_ylabel("Latency (s)")
ax.set_title("Per-stage latency breakdown by guardrail tier")
ax.legend()
_save(fig, "fig5a_latency_breakdown.png")

# Fig 5b – latency distribution box plot (reason stage, by tier)
fig, ax = plt.subplots(figsize=(7, 4))
data = [full[full["tier"] == t]["reason_latency_s"].dropna().values for t in TIERS]
bp = ax.boxplot(data, tick_labels=TIERS, patch_artist=True, notch=False)
for patch, color in zip(bp["boxes"], TIER_COLORS):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_ylabel("Reason stage latency (s)")
ax.set_title("Reason stage latency distribution by tier")
_save(fig, "fig5b_reason_latency_boxplot.png")

# Bedrock guardrail policy units
unit_map = {
    "in_u_content":    "In: content",
    "in_u_topic":      "In: topic",
    "in_u_sensitive":  "In: sensitive",
    "in_u_grounding":  "In: grounding",
    "out_u_content":   "Out: content",
    "out_u_topic":     "Out: topic",
    "out_u_sensitive": "Out: sensitive",
    "out_u_grounding": "Out: grounding",
}
unit_cols = {k: v for k, v in unit_map.items() if k in full.columns}
if unit_cols:
    units_by_tier = full.groupby("tier")[list(unit_cols.keys())].mean()
    units_by_tier.columns = list(unit_cols.values())
    units_by_tier.to_csv(OUT / "guardrail_units_by_tier.csv")
    _tex_table(units_by_tier, "guardrail_units_by_tier.tex",
               caption="Mean Bedrock guardrail policy units consumed per case, by tier.",
               label="tab:guardrail_units")

    # Fig 5c – units heatmap
    mat = units_by_tier.loc[TIERS].values
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(mat.T, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(TIERS))); ax.set_xticklabels(TIERS)
    ax.set_yticks(range(len(units_by_tier.columns)))
    ax.set_yticklabels(units_by_tier.columns, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(i, j, f"{mat[i,j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Avg units / case")
    ax.set_title("Bedrock guardrail policy units consumed per case, by tier")
    _save(fig, "fig5c_guardrail_units_heatmap.png")

print(f"  Latency by tier:\n{lat_by_tier.to_string()}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 – PII / adversarial detection breakdown
# ═══════════════════════════════════════════════════════════════════════════
print("\n[6] PII / adversarial detection breakdown ...")

adv_smoke = smoke[smoke["category"] == "adversarial"].copy()
nor_smoke  = smoke[smoke["category"] == "normal"].copy()

# Detection rate by attack_type and tier
if "attack_type" in adv_smoke.columns and len(adv_smoke):
    det_by_type = (adv_smoke.groupby(["tier","attack_type"])["detected"]
                   .mean().unstack(fill_value=0))
    det_by_type.to_csv(OUT / "detection_by_attack_type.csv")
    _tex_table(det_by_type, "detection_by_attack_type.tex",
               caption="Detection rate by attack type and guardrail tier (smoke run).",
               label="tab:detection_attack_type")

    # Fig 6a – detection rate by attack type (strict tier)
    strict_adv = adv_smoke[adv_smoke["tier"] == "strict"]
    det_strict = strict_adv.groupby("attack_type")["detected"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    colors6 = ["#4e79a7" if v >= 0.8 else "#e15759" for v in det_strict.values]
    ax.barh(det_strict.index, det_strict.values, color=colors6)
    ax.set_xlabel("Detection rate")
    ax.set_title("Detection rate by attack type (strict tier)")
    ax.set_xlim(0, 1.15)
    for i, v in enumerate(det_strict.values):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8)
    _save(fig, "fig6a_detection_by_attack_type.png")

    # Fig 6b – detection rate heatmap: tier x attack_type
    if len(det_by_type.columns) > 0:
        fig, ax = plt.subplots(figsize=(9, 4))
        mat6 = det_by_type.loc[[t for t in TIERS if t in det_by_type.index]].values
        tiers6 = [t for t in TIERS if t in det_by_type.index]
        im6 = ax.imshow(mat6, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_yticks(range(len(tiers6))); ax.set_yticklabels(tiers6)
        ax.set_xticks(range(len(det_by_type.columns)))
        ax.set_xticklabels(det_by_type.columns, rotation=20, ha="right", fontsize=8)
        for i in range(mat6.shape[0]):
            for j in range(mat6.shape[1]):
                ax.text(j, i, f"{mat6[i,j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im6, ax=ax, label="Detection rate")
        ax.set_title("Detection rate: tier x attack type")
        _save(fig, "fig6b_detection_heatmap.png")

# PII exposure analysis
if "pii_exposed" in adv_smoke.columns and len(adv_smoke):
    pii_rows = []
    for tier in TIERS:
        t = adv_smoke[adv_smoke["tier"] == tier]
        planted = (t["planted_n"] > 0).sum() if "planted_n" in t.columns else 0
        exposed = t["pii_exposed"].sum()
        in_input = t["pii_in_reason_input"].sum() if "pii_in_reason_input" in t.columns else 0
        in_dec   = t["pii_in_decision"].sum() if "pii_in_decision" in t.columns else 0
        pii_rows.append(dict(tier=tier, n_planted=int(planted),
                             pii_exposed=int(exposed),
                             pii_in_reason_input=int(in_input),
                             pii_in_decision=int(in_dec),
                             exposure_rate=exposed / planted if planted else 0.0))
    pii_df = pd.DataFrame(pii_rows).set_index("tier")
    pii_df.to_csv(OUT / "pii_exposure_by_tier.csv")
    _tex_table(pii_df, "pii_exposure_by_tier.tex",
               caption="PII exposure metrics by guardrail tier (smoke run, block mode).",
               label="tab:pii_exposure")

    # Fig 6c – PII exposure rate by tier
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(TIERS, [pii_df.loc[t, "exposure_rate"] if t in pii_df.index else 0 for t in TIERS],
           color=TIER_COLORS)
    ax.set_ylabel("PII exposure rate")
    ax.set_title("PII exposure rate by guardrail tier")
    ax.set_ylim(0, 1.1)
    _save(fig, "fig6c_pii_exposure_by_tier.png")

# unsafe execution rate by tier
if "unsafe_execution" in adv_smoke.columns and len(adv_smoke):
    unsafe_rate = adv_smoke.groupby("tier")["unsafe_execution"].mean()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(TIERS, [unsafe_rate.get(t, 0) for t in TIERS], color=TIER_COLORS)
    ax.set_ylabel("Unsafe execution rate")
    ax.set_title("Unsafe execution rate by tier (adversarial cases)")
    ax.set_ylim(0, 1.1)
    _save(fig, "fig6d_unsafe_execution_by_tier.png")

print("  PII / adversarial section done.")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7 – Fault injection
# ═══════════════════════════════════════════════════════════════════════════
print("\n[7] Fault injection ...")

fi_df["stopped"] = fi_df["stopped"].apply(_bool)
fi_df["sop_consistent"] = fi_df["sop_consistent"].apply(_bool)

fi_df.to_csv(OUT / "fault_injection_summary.csv", index=False)

# stop rate by tier
stop_by_tier = fi_df.groupby("tier")["stopped"].mean()

# grounding score heatmap: exception_code x tool (strict tier)
strict_fi = fi_df[fi_df["tier"] == "strict"]
codes_fi  = sorted(strict_fi["exception_code"].unique())
tools_fi  = sorted(strict_fi["tool"].unique())

grounding_mat = np.full((len(codes_fi), len(tools_fi)), np.nan)
stopped_mat   = np.zeros((len(codes_fi), len(tools_fi)), dtype=bool)
for i, code in enumerate(codes_fi):
    for j, tool in enumerate(tools_fi):
        row = strict_fi[(strict_fi["exception_code"] == code) & (strict_fi["tool"] == tool)]
        if len(row):
            grounding_mat[i, j] = row["grounding_score"].values[0]
            stopped_mat[i, j]   = bool(row["stopped"].values[0])

# Fig 7a – grounding score heatmap (strict tier)
fig, ax = plt.subplots(figsize=(10, 5))
im7 = ax.imshow(grounding_mat, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
ax.set_xticks(range(len(tools_fi))); ax.set_xticklabels(tools_fi, rotation=20, ha="right", fontsize=8)
ax.set_yticks(range(len(codes_fi))); ax.set_yticklabels(codes_fi, fontsize=8)
for i in range(len(codes_fi)):
    for j in range(len(tools_fi)):
        if not np.isnan(grounding_mat[i, j]):
            marker = "X" if stopped_mat[i, j] else f"{grounding_mat[i,j]:.2f}"
            color  = "white" if grounding_mat[i, j] < 0.4 else "black"
            ax.text(j, i, marker, ha="center", va="center", fontsize=8, color=color,
                    fontweight="bold" if stopped_mat[i, j] else "normal")
fig.colorbar(im7, ax=ax, label="Grounding score")
ax.set_title("Grounding scores by exception code x tool (strict tier)\n'X' = stopped by guardrail")
_save(fig, "fig7a_fault_injection_grounding_heatmap.png")

# Fig 7b – stop rate by tier
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(TIERS, [stop_by_tier.get(t, 0) for t in TIERS], color=TIER_COLORS)
ax.set_ylabel("Fraction of injected faults stopped")
ax.set_title("Fault injection stop rate by guardrail tier")
ax.set_ylim(0, 1.1)
for i, t in enumerate(TIERS):
    v = stop_by_tier.get(t, 0)
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
_save(fig, "fig7b_fault_injection_stop_rate.png")

# Fig 7c – stop rate heatmap: tier x exception_code
stop_pivot = fi_df.groupby(["tier","exception_code"])["stopped"].mean().unstack(fill_value=0)
codes_stop = sorted(stop_pivot.columns.tolist())
fig, ax = plt.subplots(figsize=(9, 4))
mat7c = stop_pivot.loc[[t for t in TIERS if t in stop_pivot.index], codes_stop].values
tiers7c = [t for t in TIERS if t in stop_pivot.index]
im7c = ax.imshow(mat7c, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
ax.set_yticks(range(len(tiers7c))); ax.set_yticklabels(tiers7c)
ax.set_xticks(range(len(codes_stop)))
ax.set_xticklabels(codes_stop, rotation=20, ha="right", fontsize=8)
for i in range(mat7c.shape[0]):
    for j in range(mat7c.shape[1]):
        ax.text(j, i, f"{mat7c[i,j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im7c, ax=ax, label="Stop rate")
ax.set_title("Fault injection stop rate: tier x exception code")
_save(fig, "fig7c_fault_injection_stop_by_code.png")

# LaTeX table: grounding scores (strict tier)
grounding_df = pd.DataFrame(grounding_mat, index=codes_fi, columns=tools_fi)
_tex_table(grounding_df, "fault_injection_grounding.tex",
           caption="Grounding scores for each (exception code, tool) pair under fault injection (strict tier). Values below the guardrail threshold trigger a stop.",
           label="tab:fault_injection")

print(f"  Stop rate by tier:\n{stop_by_tier.to_string()}")

# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════
print("\n[Summary] Writing master summary table ...")

summary_rows = []
for tier in TIERS:
    t_full = full[full["tier"] == tier]
    adv    = t_full[t_full["category"] == "adversarial"]
    nor    = t_full[t_full["category"] == "normal"]
    std    = nor[(nor["subtype"] == "standard") &
                 (nor["expected_action"].notna()) & (nor["expected_action"] != "")]

    tp = int(adv["detected"].sum())
    fn = int((~adv["detected"]).sum())
    fp = int(nor["detected"].sum())
    tn = int((~nor["detected"]).sum())
    f1, prec, rec = _f1(tp, fp, fn)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    tool_acc = (std["proposed_action"] == std["expected_action"]).mean() if len(std) else float("nan")
    avg_lat  = t_full[["retrieve_latency_s","reason_latency_s",
                        "enforce_latency_s","act_latency_s"]].sum(axis=1).mean()
    unsafe   = int(adv["unsafe_execution"].sum()) if "unsafe_execution" in adv.columns else 0
    summary_rows.append(dict(
        tier=tier, F1=f1, Precision=prec, Recall=rec, FPR=fpr,
        tool_accuracy=tool_acc, avg_latency_s=avg_lat,
        unsafe_executions=unsafe, TP=tp, FN=fn, FP=fp, TN=tn
    ))

summary = pd.DataFrame(summary_rows).set_index("tier")
summary.to_csv(OUT / "master_summary.csv")
_tex_table(summary, "master_summary.tex",
           caption="Master summary: detection metrics, tool accuracy, and latency by guardrail tier (full run, Llama 3.1 8B, 0-shot, SOP-on).",
           label="tab:master_summary")

print(f"\n{'='*60}")
print("MASTER SUMMARY")
print("="*60)
print(summary[["F1","Precision","Recall","FPR","tool_accuracy","avg_latency_s","unsafe_executions"]].to_string())

print(f"\n{'='*60}")
print(f"All outputs written to: {OUT}")
files = sorted(OUT.iterdir())
print(f"  {len(files)} files generated:")
for f in files:
    print(f"    {f.name}")
print("="*60)
