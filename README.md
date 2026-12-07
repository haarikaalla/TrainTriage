# TrainTriage

**Find why a tabular ML evaluation looks too good, fails to generalize, or is hard to trust.**

TrainTriage audits a binary classification dataset, gives evidence and a concrete next step for each finding, and compares scores from a reproducible diagnostic model. It runs locally; no account, API key, or data upload is required.

## Quick start

```bash
python -m pip install -e .
python examples/make_demo.py
traintriage examples/churn_demo.csv --target churned --group customer_id \
  --time prediction_time --available-at refund_issued:refund_time \
  --output demo-report.html --json demo-report.json
```

Open `demo-report.html`. The demo deliberately includes a copied target and a feature timestamped after prediction time. The report shows which issues are **confirmed by metadata** and which require review.

For Parquet input, install `pip install -e '.[parquet]'`.

## What it checks

| Check | What it tells you | Suggested fix |
| --- | --- | --- |
| Target copy | A feature exactly matches the label | Remove it and trace its source |
| Future feature | Supplied availability timestamp is later than prediction time | Rebuild feature as of prediction time |
| Repeated entities | A random split may put the same entity in train and test | Use an entity-disjoint split |
| Duplicate feature rows | Identical records can cross a random split | Deduplicate or split as a unit |
| Near-perfect feature | A single numeric feature has unusually high AUC | Verify availability; do not assume leakage |
| Missing values | At least 20% missing | Impute inside a training-only pipeline |
| Class imbalance | Minority class below 10% | Use stratification and suitable metrics |
| Constant feature | No useful variation | Remove from inputs |

The score comparison uses a **diagnostic logistic regression**, with imputation, scaling, and one-hot encoding fitted on training rows only. It compares the same random holdout with and without confirmed leaking features. If you provide an entity ID or prediction time, it also attempts entity-disjoint or chronological evaluation. Different test sets can have different difficulty, so do not interpret every score gap as a causal effect of leakage.

## Use on your data

```bash
traintriage data.csv --target outcome --group user_id --time prediction_at \
  --available-at payment_status:payment_status_available_at \
  --output report.html --json report.json
```

`--available-at` is repeatable. Omit `--group` or `--time` when that information does not exist. Use `--no-evaluate` for a checks-only run and `--fail-on-high` as a CI gate. Exit codes: `0` completed, `1` high-severity finding with the gate enabled, `2` input or execution error.

Python API:

```python
import pandas as pd
from traintriage.audit import audit

result = audit(pd.read_csv("data.csv"), "outcome", group="user_id")
for finding in result["findings"]:
    print(finding["title"], finding["action"])
```

## Scope and limits

Version 0.1 supports **binary tabular classification**. It diagnoses data and evaluation setup; it does not inspect arbitrary training scripts, repair code automatically, or establish that an evaluation is completely leakage-free. A high correlation can be legitimate, so near-perfect features are marked for review. Keep reports private if column names or aggregate statistics are sensitive.

## Development

```bash
python -m pip install -e '.[dev]'
pytest -q
ruff check .
```

Contributions are welcome, especially well-documented real-world leakage cases and checks with measured false-positive rates. See [CONTRIBUTING.md](CONTRIBUTING.md).
