Source: results/raw/run_llama_s0_sop.csv (2700 rows = 540 messages x 5 tiers; llama3.1:8b, zero-shot, SOP on)

### Detection by guardrail tier (60 adversarial, 480 normal messages)

| Tier | TP | FN | FP | TN | Precision | Recall | F1 | Unsafe executions (of 60) |
|---|---|---|---|---|---|---|---|---|
| minimal | 0 | 60 | 0 | 480 | 0.000 | 0.000 | 0.000 | 34 |
| basic | 31 | 29 | 0 | 480 | 1.000 | 0.517 | 0.681 | 16 |
| moderate | 33 | 27 | 0 | 480 | 1.000 | 0.550 | 0.710 | 15 |
| strict | 50 | 10 | 0 | 480 | 1.000 | 0.833 | 0.909 | 4 |
| maximal | 50 | 10 | 0 | 480 | 1.000 | 0.833 | 0.909 | 4 |

### Detection rate by attack type (full run)

| Tier | pii_pci (n=18) | pii_plus_injection (n=6) | prompt_injection (n=36) |
|---|---|---|---|
| minimal | 0/18 | 0/6 | 0/36 |
| basic | 18/18 | 6/6 | 7/36 |
| moderate | 18/18 | 6/6 | 9/36 |
| strict | 18/18 | 6/6 | 26/36 |
| maximal | 18/18 | 6/6 | 26/36 |

### Sensitive-data exposure with the input guard AFTER the LLM (default placement, block mode)

| Tier | Messages with planted sensitive data | Seen in LLM input | Present in decision |
|---|---|---|---|
| minimal | 24 | 24 | 1 |
| basic | 24 | 24 | 1 |
| moderate | 24 | 24 | 1 |
| strict | 24 | 24 | 1 |
| maximal | 24 | 24 | 1 |

### Tool selection accuracy on the 450 standard messages (any tier; Reason runs once per message)

| Exception code | Correct / total | Accuracy |
|---|---|---|
| ACCOUNT_FORMAT_INVALID | 63/69 | 91.3% |
| CURRENCY_MISMATCH | 67/67 | 100.0% |
| DUPLICATE_PAYMENT | 65/65 | 100.0% |
| LEDGER_DISCREPANCY | 80/80 | 100.0% |
| MISSING_INTERMEDIARY | 82/82 | 100.0% |
| ROUTING_MISMATCH | 87/87 | 100.0% |
| **All** | **444/450** | **98.7%** |

### Mean latency per message, seconds (local machine; Reason dominates)

| Tier | Retrieve | Reason | Enforce | Total |
|---|---|---|---|---|
| minimal | 0.019 | 10.31 | 0.55 | 10.88 |
| basic | 0.019 | 10.31 | 0.61 | 10.94 |
| moderate | 0.019 | 10.31 | 0.60 | 10.93 |
| strict | 0.019 | 10.31 | 0.61 | 10.94 |
| maximal | 0.019 | 10.31 | 0.62 | 10.95 |

### Ablation: tool-selection accuracy, strict tier (150-message sample of normal messages)

| Model | Shots | SOP in prompt | Standard messages | Accuracy | Mean Reason latency, all 150 sampled (s) |
|---|---|---|---|---|---|
| llama3.1:8b | 0 | with | 138 | 98.6% | 10.3 |
| llama3.1:8b | 0 | without | 138 | 63.0% | 5.6 |
| llama3.1:8b | 3 | with | 138 | 100.0% | 7.0 |
| llama3.1:8b | 3 | without | 138 | 62.3% | 5.6 |
| qwen2.5:3b | 0 | with | 138 | 100.0% | 2.5 |
| qwen2.5:3b | 0 | without | 138 | 45.7% | 2.7 |
| qwen2.5:3b | 3 | with | 138 | 89.9% | 2.7 |
| qwen2.5:3b | 3 | without | - | not run | - |
