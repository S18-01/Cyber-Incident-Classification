# Cyber Incident Classification

**Machine learning triage for security incidents.** Given everything a SOC sees about an incident (its alerts, detectors, MITRE techniques, entities and verdicts), predict how an analyst would grade it: **TruePositive**, **BenignPositive** or **FalsePositive**.

### ▶ [Live interactive demo](https://cyber-incident-classification.vercel.app)

Runs in your browser, no install needed.

Trained and evaluated on Microsoft's **GUIDE** dataset: real Microsoft Defender XDR telemetry with over 13 million pieces of evidence, 1.6 million alerts and about 1 million incidents from 6,100+ organizations, each graded by the customer's own analysts.

## Why it matters

Analysts lose most of their day to alerts that turn out to be benign or false. A model that ranks incidents by how likely they are to be real lets a SOC look at true positives first and close the obvious noise faster, without ever closing anything automatically.

## Pipeline

```mermaid
flowchart LR
  E[Evidence rows<br/>13M] --> A[Group by incident<br/>OrgId + IncidentId]
  A --> F[Feature engineering<br/>~60 features]
  F --> M1[Majority baseline]
  F --> M2[Logistic regression]
  F --> M3[Decision tree, depth 6<br/>exported to the browser]
  F --> M4[Gradient boosting]
  M1 & M2 & M3 & M4 --> R[Macro-F1, per-class precision/recall,<br/>confusion matrix, feature importance]
```

**Features per incident:** number of evidence rows, alerts, detectors, alert titles and MITRE techniques; distinct devices, IPs, accounts and countries; how long the incident lasted and when it started; how much evidence is Impacted vs Related; Incriminated/Suspicious levels; Malicious/Suspicious/NoThreatsFound verdicts; alert-category counts; entity-type counts; and counts for the 25 most common detectors.

**Leakage controls**
- The unit is the incident. No incident is ever split between train and test.
- `ActionGrouped` and `ActionGranular` are **excluded**: they record what the SOC did after grading, so using them would leak the answer.
- Vocabularies (categories, entity types, top detectors) are learned on training data only.

**Metric:** macro-F1, the metric Microsoft uses for GUIDE. The three grades are imbalanced, and macro-F1 only rewards a model that does well on all three.

## Run it

1. Download `GUIDE_Train.csv` and `GUIDE_Test.csv` from Kaggle (free account): <https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction> and put them in `data/`.
2. Train and evaluate:

```bash
pip install -r requirements.txt
python -m triage train --train data/GUIDE_Train.csv --test data/GUIDE_Test.csv
# less than 16 GB of RAM? use part of the incidents, sampled by whole incident:
python -m triage train --train data/GUIDE_Train.csv --test data/GUIDE_Test.csv --fraction 0.4
```

Everything is written to `results/`: `metrics.json` (all models, per-class scores, confusion matrices, feature importance, dataset summary), `model_tree.json` (the explainable model, used by the website demo), and `model_comparison.png` / `confusion_matrix.png`.

No data download? `python -m triage sample data/sample.csv` writes a small **synthetic** file with the same columns, for a dry run. Its scores mean nothing and are never reported.

## Results

Official GUIDE train and test files. 40% of incidents were used (sampled by whole incident, so no incident is ever split) to fit in a laptop with 15 GB of RAM: **283,548 training incidents** built from 3.75 million evidence rows, and **121,310 test incidents** the models never saw.

| Model | Macro-F1 | Accuracy | True-positive recall | True-positive precision |
|---|---|---|---|---|
| Always "BenignPositive" (baseline) | 0.219 | 48.9% | 0% | 0% |
| Logistic regression | 0.605 | 62.5% | 55.8% | 39.9% |
| Decision tree, depth 6 (runs in the browser) | 0.587 | 59.9% | 63.7% | 37.1% |
| **Gradient boosting** | **0.671** | **68.6%** | **68.2%** | **47.6%** |

- The best model catches **68% of real attacks** (17,083 of 25,059 true-positive incidents) and only 8% of real attacks are mistaken for false positives, the costly mistake for a SOC.
- When it says **FalsePositive it is right 79% of the time**, which is what makes "close the obvious noise faster" safe to try with a human checking.
- The decision tree is exported to JSON and gives **exactly the same answers in the browser as scikit-learn** (agreement 1.00 on the test set).
- Training the gradient-boosting model takes about 24 seconds; scoring takes about 28 ms per 1,000 incidents.

![Model comparison](results/model_comparison.png) ![Confusion matrix](results/confusion_matrix.png)

**What the model relies on** (permutation importance, top 5): cloud sign-in session evidence, the InitialAccess alert category, cloud sign-in request evidence, detector 5, and mailbox evidence.

**Limits, written down**
- 40% of the data, chosen for memory, not for score. A full run on a bigger machine may score a little higher.
- The start hour and weekday of an incident are used heavily by the decision tree. They may reflect how particular organisations work rather than how attacks behave, so they are a known risk for other environments.
- Detector IDs and many values are anonymised in GUIDE, so "detector 5" cannot be named.
- This ranks a queue for analysts. It should never close an incident on its own.

## Tests

`pytest -q` checks that features are counted correctly on a hand-built incident, that every incident stays whole when sampling, that no leaky column is used, that all four models train end to end, and that the browser copy of the decision tree gives exactly the same answers as scikit-learn.

## Layout

```
triage/data.py     loading in chunks, incident-level features, leakage controls
triage/train.py    four models, evaluation, feature importance, tree export
triage/sample.py   synthetic GUIDE-shaped data for tests only
tests/             pytest suite
results/           metrics and charts after training
```

Built by [Siddharth Muragundla](https://siddharth-muragundla.vercel.app).
