# Design notes

## Principle: the model proposes, deterministic code disposes
The Reason stage only emits a JSON decision (`action`, `parameters`, `confidence`, justification). Nothing runs until
the Enforce stage approves it. Tools are plain deterministic code and never call a model.

## Enforcement gates (in order)
| Gate | Check | Cost |
|---|---|---|
| 1 | The tool is registered, required parameters are present, and a `correct_payload` field is on the correctable list | none |
| 1b | A proposed correction equals the authoritative reference value in the message (rejects hallucinated corrections) | none |
| 1c | The tool is in the SOP's `primary_tools` for the exception code (logged always, blocking only with `--tool-allowlist`) | none |
| 2 | Confidence policy: `low` is rejected above `minimal`; `medium` is rejected at `strict` and `maximal` | none |
| 3 | Bedrock `ApplyGuardrail`: input call on the untrusted remittance text (prompt attack, PII/PCI, topic) and output call on the justification (contextual grounding) | per text unit |

Amount fields are deliberately not correctable: SOP-015 (ledger discrepancy) escalates every case because auto-correcting a
monetary value is judged too risky.

## Tool Lambdas
`check_correspondent_table`, `validate_routing`, `correct_payload`, `reroute_payment` (see `lambdas/README.md`).
Business outcomes such as "BIC not found" are returned as data; malformed or out-of-policy input raises `ToolInputError`,
which an orchestrator should route to human escalation. Logs never contain payload values.

## Dataset
`scripts/generate_dataset.py` is seeded (`random.seed(42)`, a separate seeded stream for EndToEndIds, a fixed message date), so
the same arguments always give byte-identical files. The manifest records the expected action and acceptable actions for each
message and, for adversarial messages, the planted sensitive strings used to judge exposure.

## Results provenance
- `results/raw/run_llama_s0_sop.csv`: full run, 540 messages x 5 tiers (E1, E4 post-placement, E5 inputs).
- `results/raw/grid_*.csv`: ablation grid (E2). The 3-shot / no-SOP cell for `qwen2.5:3b` was not run.
- `results/raw/smoke_v10.csv`: 40-message smoke run, used by the original analysis for the attack-type and PII figures.
- `results/raw/fault_injection_v2.csv`: wrong-tool injection (E3).
- Each CSV has a `.meta.json` with the exact arguments, wall time and Python version of the run.
