# Customer Churn Prediction – Data Engineering Team Project

University of Hertfordshire · Data Engineering module · Team project

## Summary

- **Business problem:** PerfectPetClub, a pet-supplies subscription company, loses revenue when customers switch off auto-renew (churn).
- **ETL pipeline:** extracts a SQLite database and three CSV files, cleans and joins them, runs data quality checks, and writes one Parquet dataset with **one row per customer** (221 customers, 27 columns).
- **Machine learning:** three PySpark models (Logistic Regression, Random Forest, Gradient-Boosted Trees) predict each customer's churn probability, so the business can target retention offers.

## Team

| Member | Student ID | Skills |
| --- | --- | --- |
| Fenil Patel | 25116591 | Computer vision, machine learning, deep learning, cloud computing, model training and deployment, Git, leadership, data structures and algorithms |
| Kavindu Pabasara Panditharatne | 25114221 | Programming, generative AI, MLOps, databases |
| Vyshnavi Sangepu | 25056160 | Presentation skills, mathematics, analytical skills, BDA, microcontrollers and embedded systems |
| Mohammad Sauran Mansuri | 26002222 | Software development, problem-solving, robotics fundamentals, computer vision, analytics |
| Athulya Raveendran | 25053806 | Mathematics, research, SQL |
| Pravijal Reddy | 25090200 | Machine learning, SQL, databases |

## Pipeline overview

```text
data/raw/  ──►  ETL notebook  ──►  output/cleaned/churn_dataset.parquet  ──►  ML notebook  ──►  model + predictions
(DB + CSVs)     extract → transform → validate → load                         PySpark: LR, RF, GBT
```

| Step | Code | What it does |
| --- | --- | --- |
| Extract | `src/etl/extract.py` | Reads 9 database tables and 3 CSV files into pandas |
| Transform | `src/etl/transform.py` | Fixes typos and types, converts pence to pounds, removes personal data, builds features, joins everything per customer |
| Validate | `src/etl/validate.py` | 9 quality checks; the pipeline stops if any fails |
| Load | `src/etl/load.py` | Writes and reads back the Parquet file |
| ML features | `src/ml/features.py` | Leakage-free features for the models (active days, per-month rates, income midpoint) |

## Data sources

All raw files are in `data/raw/` and are never edited by hand.

| File | Contents | Joined on |
| --- | --- | --- |
| `PerfectPetClub.db` | SQLite database: customer, subscription, subscription_type, sale, sale_product, payment, product, product_category, product_review | `customer_id` |
| `PerfectPetClub_CRM_report.csv` | 7,585 customer-service contacts (e-mail, live chat, telephone) | `customer_id` |
| `PerfectPetClub_server_log.csv` | 67,249 website log-in events | customer email → `customer_id` |
| `PerfectPetClub_survey.csv` | 221 survey answers: income band, NPS, satisfaction, online price comparison | customer email → `customer_id` |
| `PerfectPetClub_survey_questions.txt` | The survey questions behind each column | – |

**Churn label:** `churn_label = 1` when the customer switched off auto-renew (`auto_renew = 0`), otherwise 0. 86 of 221 customers (38.9%) churned.

## Results (ML notebook)

| Model | CV AUC | Test AUC-ROC | Recall (churn) | Precision (churn) | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.750 | 0.799 | 0.706 | 0.571 | 0.632 |
| Random Forest | 0.755 | 0.785 | 0.529 | 0.900 | 0.667 |
| **Gradient-Boosted Trees (final)** | **0.781** | **0.824** | **0.824** | 0.737 | **0.778** |

- **Final model:** Gradient-Boosted Trees. It caught 14 of 17 churners in the test set.
- **Strongest signal:** how long a customer has been active (`active_days`).
- **Caution:** the test set has only 34 customers, so the scores are noisy. See section 13 of the ML notebook for the limitations.

## Folder structure

```text
Data-Engineering-Team-Project/
├── data/
│   └── raw/                     # supplied database and CSV files – never edited
├── notebooks/
│   ├── ETL_pipeline.ipynb       # Task 2: extract → transform → validate → load
│   └── ML_churn_model.ipynb     # PySpark models, tuning and evaluation
├── src/
│   ├── config.py                # every file path, in one place
│   ├── etl/                     # extract.py, transform.py, validate.py, load.py
│   ├── ml/                      # features.py – ML feature engineering
│   └── utils/                   # logger.py – shared logging
├── tests/                       # pytest tests for the ETL and ML code
├── docs/
│   └── diagrams/                # project diagrams (draw.io)
├── output/
│   ├── cleaned/                 # churn_dataset.parquet – the ETL result
│   ├── html/                    # notebooks exported to HTML for submission
│   ├── plots/                   # charts saved by the notebooks
│   ├── models/                  # saved PySpark model (churn_best_model/)
│   └── ml_test_predictions.csv  # test-set churn probability and risk band
├── logs/                        # pipeline.log (not saved to Git)
├── requirements.txt             # Python packages with exact versions
└── pytest.ini                   # pytest settings
```

## Getting started

**You need:** Git, Python 3.11 or newer, and **Java 17 or newer** (for PySpark). Check Java with `java -version`.

**1. Clone the repo**

```bash
git clone https://github.com/kavinduUHgit/Data-Engineering-Team-Project.git
cd Data-Engineering-Team-Project
```

**2. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\activate
```

Mac / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install the packages**

```bash
pip install -r requirements.txt
```

**4. Check everything works**

```bash
python -m pytest -q
```

All tests should pass.

## How to run

Run the notebooks **in this order**, using the `venv` kernel. In VS Code, click the kernel name in the top right and pick `venv`.

| Order | Notebook | Produces |
| --- | --- | --- |
| 1 | `notebooks/ETL_pipeline.ipynb` | `output/cleaned/churn_dataset.parquet` |
| 2 | `notebooks/ML_churn_model.ipynb` | Plots, saved model and predictions in `output/` (about 5–6 minutes) |

In each notebook, use **Kernel → Restart & Run All**.

**Export a notebook to HTML** (for submission):

```bash
jupyter nbconvert --to html notebooks/ETL_pipeline.ipynb --output-dir output/html
jupyter nbconvert --to html notebooks/ML_churn_model.ipynb --output-dir output/html
```

## Troubleshooting

| Problem | Fix |
| --- | --- |
| "Running cells requires the ipykernel package" | VS Code picked the wrong Python. Select the `venv` kernel (see How to run). |
| `ModuleNotFoundError: No module named 'src'` | Start Jupyter from the repo root, or use the notebooks as they are; they add the repo root themselves. |
| PySpark: "Java not found" | Install Java 17 or newer, then restart the notebook kernel. |
| Saving the Spark model fails on Windows | Spark may need `winutils.exe`; the notebook logs the error and carries on. |

## Team workflow

- Pull before you start: `git pull`.
- One small, finished change per commit, with a message that starts with a verb.
- Never force-push or rewrite history; our Git history is assessed.

## AI use

We use an AI coding assistant to help write code and documentation; all team members review and understand the code.
