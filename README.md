# Customer Churn Prediction – Data Engineering Team Project

University of Hertfordshire · Data Engineering module · Team project

## Summary

- **Business problem:** PerfectPetClub, a pet-supplies subscription company, loses revenue when customers switch off auto-renew (churn).
- **ETL pipeline:** extracts a SQLite database and three CSV files, cleans and joins them, runs data quality checks, and writes one Parquet dataset with **one row per customer** (221 customers, 41 columns).
- **Machine learning:** four PySpark models (Naive Bayes, Random Forest, Logistic Regression, Linear SVM) predict churn **3 days before the outcome**, so the business can target retention offers in time.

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
(DB + CSVs)     extract → transform → validate → load                         PySpark: NB, RF, LR, SVM
```

| Step | Code | What it does |
| --- | --- | --- |
| Extract | `src/etl/extract.py` | Reads 9 database tables and 3 CSV files into pandas |
| Transform | `src/etl/transform.py` | Fixes typos and types, converts pence to pounds, removes personal data, builds features, joins everything per customer. Also builds prediction-point features that only use events from before each customer's prediction date |
| Validate | `src/etl/validate.py` | 10 quality checks; the pipeline stops if any fails |
| Load | `src/etl/load.py` | Writes and reads back the Parquet file |
| ML features | `src/ml/features.py` | Leakage-free features for the models (billing cycles completed, per-month rates, days since last activity, income midpoint) |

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

Each prediction uses a customer's activity up to **3 days before the outcome**. Models are listed from the lowest to the highest cross-validated accuracy.

| Model | CV accuracy | CV AUC | Test accuracy | Recall (churn) | Precision (churn) | Test AUC-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| Naive Bayes | 0.881 | 0.924 | 0.818 | 0.765 | 0.765 | 0.867 |
| Random Forest | 0.898 | 0.949 | 0.886 | 0.706 | 1.000 | 0.869 |
| **Logistic Regression (final)** | 0.905 | **0.957** | **0.886** | **0.824** | 0.875 | 0.948 |
| Linear SVM | **0.921** | **0.957** | **0.886** | **0.824** | 0.875 | **0.950** |

- **Final model:** Logistic Regression. It got 39 of 44 test customers right and caught 14 of 17 churners. It matches the Linear SVM on the test set and also gives a churn probability, which the risk bands need.
- **Strongest signal:** customers going quiet (days since their last login, order and contact).
- **Leakage control:** `auto_renew` (a copy of the label) and raw day counts (a 95.5% giveaway caused by 30-day billing cycles) are excluded. See section 4 of the ML notebook.
- **Lead time:** with 7 days' notice, accuracy falls to about 83%; with no notice it rises to about 92% (section 11).
- **Model choice:** the four models were picked by cross-validation from Spark's classifiers. See [docs/ml_model_screening.md](docs/ml_model_screening.md).
- **Caution:** the test set has only 44 customers, so each one is worth about 2.3 points of accuracy. See section 13 for the limitations.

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
├── app/                         # Streamlit demo app: streamlit run app/streamlit_app.py
├── tests/                       # pytest tests for the ETL and ML code
├── docs/
│   ├── diagrams/                # project diagrams (draw.io)
│   └── ml_model_screening.md    # how the four ML models were chosen
├── output/
│   ├── app/                     # predictions exported for the demo app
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
| 2 | `notebooks/ML_churn_model.ipynb` | Plots, saved model and predictions in `output/` (about 8–9 minutes) |

In each notebook, use **Kernel → Restart & Run All**.

**Export a notebook to HTML** (for submission):

```bash
jupyter nbconvert --to html notebooks/ETL_pipeline.ipynb --output-dir output/html
jupyter nbconvert --to html notebooks/ML_churn_model.ipynb --output-dir output/html
```

## Demo app

A small Streamlit front end for the final model. It reads the predictions exported by the ML notebook, so it needs no Spark.

```bash
streamlit run app/streamlit_app.py
```

- **Check a customer:** pick a customer ID to see their churn probability, risk band, suggested action and actual outcome.
- **Customers at risk:** a list sorted by risk, filterable by risk band, with a CSV download.
- **About the model:** the sidebar shows the model, lead time and accuracy from the latest notebook run.

See [app/README.md](app/README.md) for details and limitations.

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



- Vyshnavi Sangepu
