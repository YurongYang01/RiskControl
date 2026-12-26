# RiskControl

**Research tooling for financial-risk model data preparation, reasoning-trace inspection, and supervised fine-tuning dataset curation.**

This repository brings together several experimental workflows developed around training-data quality and risk modelling. It is a collection of research tools, not a deployed credit-decision or fraud-detection system.

## Architecture

| Stage | Module | Purpose |
|---|---|---|
| Baseline data preparation | [01-data_tool](01-data_tool) | Data generation, splitting, positive-unlabeled bagging, and ensemble feature selection |
| Reasoning-data generation | [02-risk_cot_generate](02-risk_cot_generate) | Mock risk data, prompt assembly, model inference |
| Trace inspection | [03-cot_inspection](03-cot_inspection) | Rule-based and model-based checks of JSONL samples |
| Integrated workbench | [04-risk_cot_tool](04-risk_cot_tool) | Flask workflow for generation, inference, and inspection |
| Dataset curation | [05-advanced_data_mixing_web](05-advanced_data_mixing_web) | Configurable positive/negative mixing, heuristic scoring, and curriculum ordering |

The inspection and curation stages consume instruction/input/output records. A model-generated quality score is a heuristic signal, not ground-truth correctness or a measure of creditworthiness. The curation module's length and lexical-diversity measures are proxies; its learnability score is simulated, not a measured training loss.

## Local setup

Use a Python virtual environment for the module you intend to study. The Flask modules have separate requirements files and different pinned versions. They are legacy research dependencies and need dependency/security review before deployment.

```bash
git clone https://github.com/YurongYang01/RiskControl.git
cd RiskControl
python -m venv .venv
source .venv/bin/activate
python -m pip install -r 03-cot_inspection/requirements.txt
```

For model-based inspection, provide the provider credential through the environment variable `DEEPSEEK_API_KEY`, using a local secret manager or shell environment. Never enter a real token into a source file, example dataset, or Git commit. No key is needed to study the rule-based inspection and data-mixing logic.

The two Flask entry points are development servers. Use an isolated local environment; do not expose them to a network as production services. See each module's documentation for individual commands and input formats.

## Evaluation and reproducibility

The repository includes code for data preparation and quality heuristics. It does not currently include an independently verified end-to-end model benchmark, production deployment evidence, or a validated business decision policy. A future evaluation should separately measure label correctness, sample duplication, leakage across splits, rule/model agreement, and downstream held-out performance. Compare mixing strategies with fixed sample budgets and seeds.

Use only synthetic or properly authorized, appropriately de-identified data. Review datasets, logs and configuration before sharing them.

## Maintenance status

Research code. Initial security and documentation cleanup is underway. API-based experiments are intentionally not run by default; external model availability and costs depend on the configured provider.
