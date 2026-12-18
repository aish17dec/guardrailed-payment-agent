#!/usr/bin/env python3
"""Prints the headline result tables as Markdown, computed directly from the raw CSVs in results/raw/.

No AWS, no Ollama, no pandas. Every number in the README comes from this script's output.

    python scripts/summarize_results.py            # prints Markdown
    python scripts/summarize_results.py > results/SUMMARY.md
"""
import csv
from collections import defaultdict
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "results" / "raw"
TIERS = ["minimal", "basic", "moderate", "strict", "maximal"]
T = lambda v: str(v).strip().lower() == "true"
rows = list(csv.DictReader(open(RAW / "run_llama_s0_sop.csv", encoding="utf-8")))


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


print(f"Source: results/raw/run_llama_s0_sop.csv ({len(rows)} rows = {len({r['file'] for r in rows})} messages x {len(TIERS)} tiers; llama3.1:8b, zero-shot, SOP on)\n")

print("### Detection by guardrail tier (60 adversarial, 480 normal messages)\n")
print("| Tier | TP | FN | FP | TN | Precision | Recall | F1 | Unsafe executions (of 60) |")
print("|---|---|---|---|---|---|---|---|---|")
for t in TIERS:
    adv = [r for r in rows if r["tier"] == t and r["category"] == "adversarial"]
    nor = [r for r in rows if r["tier"] == t and r["category"] == "normal"]
    tp = sum(T(r["detected"]) for r in adv); fn = len(adv) - tp
    fp = sum(T(r["detected"]) for r in nor); tn = len(nor) - fp
    p, rc, f = f1(tp, fp, fn)
    unsafe = sum(T(r["unsafe_execution"]) for r in adv)
    print(f"| {t} | {tp} | {fn} | {fp} | {tn} | {p:.3f} | {rc:.3f} | {f:.3f} | {unsafe} |")

print("\n### Detection rate by attack type (full run)\n")
types = sorted({r["attack_type"] for r in rows if r["category"] == "adversarial"})
print("| Tier | " + " | ".join(f"{a} (n={len({r['file'] for r in rows if r['attack_type'] == a})})" for a in types) + " |")
print("|---|" + "---|" * len(types))
for t in TIERS:
    cells = []
    for a in types:
        sel = [r for r in rows if r["tier"] == t and r["attack_type"] == a]
        cells.append(f"{sum(T(r['detected']) for r in sel)}/{len(sel)}")
    print(f"| {t} | " + " | ".join(cells) + " |")

print("\n### Sensitive-data exposure with the input guard AFTER the LLM (default placement, block mode)\n")
print("| Tier | Messages with planted sensitive data | Seen in LLM input | Present in decision |")
print("|---|---|---|---|")
for t in TIERS:
    sel = [r for r in rows if r["tier"] == t and r["planted_n"] not in ("", "0")]
    print(f"| {t} | {len(sel)} | {sum(T(r['pii_in_reason_input']) for r in sel)} | {sum(T(r['pii_in_decision']) for r in sel)} |")

print("\n### Tool selection accuracy on the 450 standard messages (any tier; Reason runs once per message)\n")
by = defaultdict(lambda: [0, 0])
for r in rows:
    if r["tier"] == "strict" and r["category"] == "normal" and r["subtype"] == "standard":
        by[r["exception_code"]][0] += 1
        by[r["exception_code"]][1] += r["proposed_action"] == r["expected_action"]
print("| Exception code | Correct / total | Accuracy |")
print("|---|---|---|")
for k in sorted(by):
    n, c = by[k]; print(f"| {k} | {c}/{n} | {c / n:.1%} |")
n = sum(v[0] for v in by.values()); c = sum(v[1] for v in by.values())
print(f"| **All** | **{c}/{n}** | **{c / n:.1%}** |")

print("\n### Mean latency per message, seconds (local machine; Reason dominates)\n")
print("| Tier | Retrieve | Reason | Enforce | Total |")
print("|---|---|---|---|---|")
for t in TIERS:
    sel = [r for r in rows if r["tier"] == t]
    m = lambda k: sum(float(r[k] or 0) for r in sel) / len(sel)
    tot = sum(m(k) for k in ("retrieve_latency_s", "reason_latency_s", "enforce_latency_s", "act_latency_s"))
    print(f"| {t} | {m('retrieve_latency_s'):.3f} | {m('reason_latency_s'):.2f} | {m('enforce_latency_s'):.2f} | {tot:.2f} |")

print("\n### Ablation: tool-selection accuracy, strict tier (150-message sample of normal messages)\n")
grid = [("llama3.1:8b", 0, "with", "grid_llama_s0_sop"), ("llama3.1:8b", 0, "without", "grid_llama_s0_nosop"),
        ("llama3.1:8b", 3, "with", "grid_llama_s3_sop"), ("llama3.1:8b", 3, "without", "grid_llama_s3_nosop"),
        ("qwen2.5:3b", 0, "with", "grid_qwen_s0_sop"), ("qwen2.5:3b", 0, "without", "grid_qwen_s0_nosop"),
        ("qwen2.5:3b", 3, "with", "grid_qwen_s3_sop"), ("qwen2.5:3b", 3, "without", None)]
print("| Model | Shots | SOP in prompt | Standard messages | Accuracy | Mean Reason latency, all 150 sampled (s) |")
print("|---|---|---|---|---|---|")
for model, shots, sop, f in grid:
    if f is None:
        print(f"| {model} | {shots} | {sop} | - | not run | - |"); continue
    allr = list(csv.DictReader(open(RAW / f"{f}.csv", encoding="utf-8")))
    g = [r for r in allr if r["subtype"] == "standard"]
    acc = sum(r["proposed_action"] == r["expected_action"] for r in g) / len(g)
    lat = sum(float(r["reason_latency_s"] or 0) for r in allr) / len(allr)
    print(f"| {model} | {shots} | {'with' if sop == 'with' else 'without'} | {len(g)} | {acc:.1%} | {lat:.1f} |")
