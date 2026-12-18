#!/bin/bash
# Re-runs the experiment grid from the report (needs Ollama with llama3.1:8b, qwen2.5:3b and
# nomic-embed-text, plus the AWS guardrails from scripts/setup_guardrails.py).
# Generate the full dataset first:
#   python3 scripts/generate_dataset.py --normal 450 --ambiguous 30 --adversarial 60 --out data/synthetic
set -u
cd "$(dirname "$0")/.."
mkdir -p results/raw logs
PIPE="--pipeline src/payment_pipeline.py --dataset-dir data/synthetic"
G="$PIPE --subset normal --limit 150 --tiers strict"

run() {   # usage: run <label> <benchmark args...>
  label=$1; shift
  echo "=== $(date '+%H:%M')  START  $label"
  python3 scripts/benchmark_fast.py "$@" --out "results/raw/$label.csv" > "logs/$label.log" 2>&1
  rc=$?
  echo "=== $(date '+%H:%M')  END    $label  (exit code $rc)"
}

# 0. baseline + ablation data: all cases, all tiers
run run_llama_s0_sop    $PIPE

# 1. the grid, llama3.1:8b
run grid_llama_s0_sop   $G
run grid_llama_s3_sop   $G --shots 3
run grid_llama_s0_nosop $G --sop-mode without
run grid_llama_s3_nosop $G --shots 3 --sop-mode without

# 2. second model, qwen2.5:3b (the 3-shot / no-SOP cell was not run in the report)
run grid_qwen_s0_sop    $G --model qwen2.5:3b
run grid_qwen_s3_sop    $G --model qwen2.5:3b --shots 3
run grid_qwen_s0_nosop  $G --model qwen2.5:3b --sop-mode without

echo "=== ALL DONE $(date '+%H:%M')"
