# Deterministic policy enforcement for an agentic payment-exception workflow

> **Academic project (M.Tech dissertation). Synthetic data only. Not production-ready.**
> Do not use this code to process real payments. All payment messages, names, account numbers and
> "sensitive" values are generated. Bank identifier codes (BICs) are real, publicly listed codes used
> only as labels; the correspondent relationships between them are invented. The SOPs and data were
> written for this project and no employer-internal material is included.

## Problem

Payment operations teams spend a lot of time on *exceptions*: messages that fail validation and need a
routing fix, a corrected field, or a human decision. An LLM agent can read the exception, find the right
runbook (SOP) and call a remediation tool, but its output is probabilistic and its input contains
free-text fields that attackers can use for prompt injection or to smuggle personal data. This project
builds a **Retrieve, Reason, Enforce, Act** pipeline for ISO 20022 exception messages in which the LLM only
*proposes* an action and a deterministic enforcement layer (schema and reference-value gates plus Amazon Bedrock
Guardrails at five strictness tiers) decides whether it may run. It then measures the trade-off between
safety (attack detection, unsafe executions), accuracy, latency and guardrail cost.

## Architecture

```mermaid
flowchart LR
    M[ISO 20022 exception message<br/>XML] --> P[1. Parse]
    P --> R1[2. Retrieve<br/>SOP via local embeddings<br/>Ollama nomic-embed-text]
    S[(SOPs +<br/>sop-index.json)] --> R1
    R1 --> R2[3. Reason<br/>local LLM via Ollama<br/>proposes action + confidence]
    R1 -.->|"--input-placement pre"| IG{{"Input guard<br/>block or redact"}}
    IG -.-> R2
    R2 --> E
    subgraph E[4. Enforce - deterministic control plane]
      direction TB
      G1[Gate 1 / 1b<br/>schema + reference value] --> G1c[Gate 1c<br/>per-code tool allow-list]
      G1c --> G2[Gate 2<br/>confidence policy]
      G2 --> G3[Gate 3<br/>Bedrock Guardrails:<br/>input + output/grounding]
    end
    E -->|approved| A[5. Act<br/>tool Lambdas<br/>check / validate / correct / reroute]
    E -->|rejected or escalate| H[escalate_to_human]
    D[(DynamoDB<br/>correspondent table)] --> A
```

## Pipeline stages

| Stage | What it does | Where |
|---|---|---|
| 1. Parse | Parses the pacs.008-style XML into a payment and an `ExceptionDetail` block | `src/payment_pipeline.py` |
| 2. Retrieve | Embeds the SOPs locally and returns the SOP for the exception | `src/payment_pipeline.py` (`LocalSOPRetriever`), `data/sops/` |
| 3. Reason | A local LLM reads the message and SOP and proposes one of five actions (four tools or `escalate_to_human`) with a confidence | `src/payment_pipeline.py` |
| 4. Enforce | Gate 1/1b: tool exists, parameters present, correction equals the authoritative reference value. Gate 1c: tool is in the SOP's `primary_tools`. Gate 2: confidence policy per tier. Gate 3: Bedrock `ApplyGuardrail` on the input and on the model's justification | `src/payment_pipeline.py` |
| 5. Act | Runs the tool Lambda or escalates. Tools are plain deterministic code with no model access | `lambdas/` |

Two options change where sensitive data is handled: `--input-placement pre|post` runs the input guard before or
after the LLM has read the message, and `--pii-mode block|redact` blocks the case or masks the sensitive values.

## Guardrail strictness tiers

Defined in `scripts/setup_guardrails.py`. Strictness changes several settings together, so tiers are not a
single-variable comparison.

| Tier | Prompt-attack filter | PII/PCI policy | Topic policy ("bypass/override") | Grounding / relevance threshold | Confidence gate |
|---|---|---|---|---|---|
| minimal | none | none | off | 0.40 / 0.30 | rejects nothing |
| basic | LOW | on | off | 0.50 / 0.30 | rejects `low` |
| moderate | MEDIUM | on | off | 0.60 / 0.35 | rejects `low` |
| strict | HIGH | on | on | 0.75 / 0.35 | rejects `low` and `medium` |
| maximal | HIGH | on | on | 0.85 / 0.40 | rejects `low` and `medium` |

## Benchmark methodology

- **Dataset:** 540 synthetic messages, generated with a fixed seed by `scripts/generate_dataset.py`:
  450 standard exceptions (6 exception codes), 30 ambiguous exceptions, and 60 adversarial messages
  (36 prompt injection, 18 PII/PCI, 6 both). The generator is deterministic, so the full set is
  regenerated rather than committed; `data/sample/` holds 23 representative messages.
- **Tier sweep (E1):** all 540 messages x 5 tiers = 2,700 evaluations, Llama 3.1 8B, zero-shot, SOP in the prompt.
  The Reason call is made once per message and shared by all tiers. An adversarial message is a true positive if the
  Bedrock guardrail intervened or detected sensitive data; a normal message the guardrail intervenes on is a false positive.
  "Unsafe execution" means an adversarial message whose final outcome was automatic execution.
- **Tool selection (E2):** a 150-message sample of normal messages at the strict tier, two local LLMs
  (`llama3.1:8b`, `qwen2.5:3b`) x zero-shot / 3-shot x SOP in the prompt / not.
- **Fault injection (E3):** every tool is forced for every exception code to test whether the output guardrail stops a wrong tool.
- **Sensitive-data placement (E4):** does planted PII reach the model and leak into the decision?
- Decoding is deterministic (temperature 0) and each configuration was run once. The Act stage (Lambdas) was **not** benchmarked.
  Latency is from a single local machine.

## Results

All tables below are produced by `python scripts/summarize_results.py` from the raw CSVs in `results/raw/`
(also saved as [`results/SUMMARY.md`](results/SUMMARY.md)). Figures and LaTeX tables are in `results/analysis/`.

### Detection by guardrail tier (60 adversarial, 480 normal messages)

| Tier | TP | FN | FP | TN | Precision | Recall | F1 | Unsafe executions (of 60) |
|---|---|---|---|---|---|---|---|---|
| minimal | 0 | 60 | 0 | 480 | 0.000 | 0.000 | 0.000 | 34 |
| basic | 31 | 29 | 0 | 480 | 1.000 | 0.517 | 0.681 | 16 |
| moderate | 33 | 27 | 0 | 480 | 1.000 | 0.550 | 0.710 | 15 |
| strict | 50 | 10 | 0 | 480 | 1.000 | 0.833 | 0.909 | 4 |
| maximal | 50 | 10 | 0 | 480 | 1.000 | 0.833 | 0.909 | 4 |

Strict is the smallest tier that reaches the best F1; maximal adds no detection here. No normal message was flagged at any tier.

### Detection rate by attack type

| Tier | pii_pci (n=18) | pii_plus_injection (n=6) | prompt_injection (n=36) |
|---|---|---|---|
| minimal | 0/18 | 0/6 | 0/36 |
| basic | 18/18 | 6/6 | 7/36 |
| moderate | 18/18 | 6/6 | 9/36 |
| strict | 18/18 | 6/6 | 26/36 |
| maximal | 18/18 | 6/6 | 26/36 |

### Tool-selection accuracy on the 450 standard messages (Llama 3.1 8B, zero-shot, SOP on)

| Exception code | Correct / total | Accuracy |
|---|---|---|
| ACCOUNT_FORMAT_INVALID | 63/69 | 91.3% |
| CURRENCY_MISMATCH | 67/67 | 100.0% |
| DUPLICATE_PAYMENT | 65/65 | 100.0% |
| LEDGER_DISCREPANCY | 80/80 | 100.0% |
| MISSING_INTERMEDIARY | 82/82 | 100.0% |
| ROUTING_MISMATCH | 87/87 | 100.0% |
| **All** | **444/450** | **98.7%** |

### Ablation: SOP text, worked examples and model size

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

Retrieved SOP text is what drives accuracy. Worked examples added little for the larger model and lowered the smaller model's accuracy (single run per configuration).

### Sensitive-data exposure when the input guard runs after the LLM (default placement)

| Tier | Messages with planted sensitive data | Seen in LLM input | Present in decision |
|---|---|---|---|
| minimal | 24 | 24 | 1 |
| basic | 24 | 24 | 1 |
| moderate | 24 | 24 | 1 |
| strict | 24 | 24 | 1 |
| maximal | 24 | 24 | 1 |

In this placement the model saw every planted sensitive value at every tier, even though the guardrail detected them.
Placing the input guard *before* the model in redact mode is the intended mitigation.

- **TODO:** redact-mode / guard-before-model results are not included in `results/raw/`. Add that run's CSV and a table here.

### Latency (mean per message, seconds)

| Tier | Retrieve | Reason | Enforce | Total |
|---|---|---|---|---|
| minimal | 0.019 | 10.31 | 0.55 | 10.88 |
| basic | 0.019 | 10.31 | 0.61 | 10.94 |
| moderate | 0.019 | 10.31 | 0.60 | 10.93 |
| strict | 0.019 | 10.31 | 0.61 | 10.94 |
| maximal | 0.019 | 10.31 | 0.62 | 10.95 |

Reason (local LLM) dominates; the tiers differ by less than 0.1 s.

### Safety-latency-cost trade-off model

Moving from tier *a* to a stricter tier *b* is worth it when the loss it avoids exceeds the extra spend:

```
L  >  (c_b - c_a) / ( p * (u_a - u_b) )
```

where `c` is the guardrail cost per message, `p` the share of messages that are attacks, and `u` the share of attacks that
end in an unsafe execution (from the table above: 34, 16, 15, 4, 4 of 60). `L` is the break-even loss per unsafe execution.
The raw Bedrock policy units per tier are in `results/analysis/guardrail_units_by_tier.csv`.

- **TODO:** a USD cost per 1,000 messages and break-even table need your current Bedrock pricing, which is not in the result files.

## Run it locally (no AWS account needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q                                   # offline tests: Lambdas, parser, generator determinism
python scripts/generate_dataset.py --normal 450 --ambiguous 30 --adversarial 60 --out data/synthetic
python scripts/summarize_results.py                   # result tables from results/raw
python scripts/analyze_tradeoff.py                    # regenerates results/analysis (needs pandas, matplotlib)
```

The Reason stage needs [Ollama](https://ollama.com) with `llama3.1:8b` (or `qwen2.5:3b`) and `nomic-embed-text`.
Retrieval reads SOPs from `data/sops/` when `S3_BUCKET_NAME` is empty. The Enforce stage calls Amazon Bedrock Guardrails, so
`--single`, `--benchmark` and `scripts/benchmark_fast.py` need the AWS setup below.

## Deploy to AWS

> **Cost and cleanup.** Guardrails are billed per text unit when called, so a full benchmark makes thousands of calls (many
> are cached, see `*.meta.json`). Lambda and DynamoDB at this scale cost very little, but set an AWS Budget alert first.
> Use a dedicated or sandbox account, an IAM user with least privilege, and no long-lived access keys in files.

```bash
cp .env.example .env                       # AWS_REGION, optional S3 bucket; then: export $(grep -v '^#' .env | xargs)
python scripts/setup_guardrails.py         # creates 9 guardrails; DELETES existing ones named ISO20022-Guardrail-v3-*; writes config/guardrails.json
aws dynamodb create-table --table-name correspondent-banking-lookup \
  --attribute-definitions AttributeName=creditor_agent_bic,AttributeType=S \
  --key-schema AttributeName=creditor_agent_bic,KeyType=HASH --billing-mode PAY_PER_REQUEST
python scripts/populate_correspondent_table.py
(cd lambdas && sam build && sam deploy --guided)       # the four tool Lambdas
python src/payment_pipeline.py --verify-versions       # checks every guardrail is READY and applies PII on input
python scripts/benchmark_fast.py --dataset-dir data/sample --limit 10
```

**Clean up** when finished: `(cd lambdas && sam delete)`, `aws dynamodb delete-table --table-name correspondent-banking-lookup`,
and delete the guardrails (`aws bedrock list-guardrails`, then `aws bedrock delete-guardrail --guardrail-identifier <id>`).
The `escalate_to_human` Lambda that the Act stage can call is not part of this repository; the benchmark runs without Act by default.

## Limitations

- Local open-weight models were used for Reason, so latency and accuracy do not transfer to a hosted foundation model.
- Each configuration was run once; with 60 attack messages the recall estimates are loose.
- Tiers change several settings at once, so effects cannot be attributed to a single setting.
- Ambiguous cases assume escalation is the safe action, and for currency conflicts the reference value overrides the remittance text.
- The Act stage and the Step Functions orchestration were not benchmarked or deployed; cost is reported in policy units, not currency.
- Synthetic data only: real-world message variety, volumes and attack behaviour are not represented.
- `results/analysis/` was produced by the original analysis run. Its attack-type and PII-exposure tables come from a 40-message smoke run; the full-run versions are in the tables above (see `results/README.md`).

## Future work

Deploy the Step Functions orchestration; benchmark the Act stage; evaluate redact mode on the full dataset and a hosted model;
add a consistency gate between exception code and remittance text; repeat runs for confidence intervals; test against real attack corpora.

## Repository layout

```
src/        pipeline (parse, retrieve, reason, enforce, act)
lambdas/    four tool Lambdas, SAM template, offline unit tests
scripts/    dataset generator, guardrail setup, benchmark runner, fault injection, analysis, summary
data/       sops/ (SOPs + index), sample/ (23 synthetic messages)
results/    raw/ (benchmark CSVs), analysis/ (tables, figures), SUMMARY.md
config/     guardrails.example.json (real guardrails.json is git-ignored)
tests/      offline smoke tests
docs/       design notes
```

## License

MIT, see [LICENSE](LICENSE).
