# PerfectPetClub Churn Predictor (demo app)

A small Streamlit front end for the churn model.

- **Check a customer:** pick a customer ID and see their churn probability, risk band, suggested action and actual outcome.
- **Customers at risk:** a list of customers sorted by risk, filterable by risk band, with a CSV download.

## How to run

From the repo root, with the `venv` activated:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app opens in your browser at http://localhost:8501.

## Where the data comes from

- `output/app/predictions.csv`, written by **section 15** of `notebooks/ML_churn_model.ipynb`.
- Scores come from the final model (Gradient-Boosted Trees), applied to all 221 customers.
- If the file is missing, run the ML notebook first.

| Risk band | Churn probability | Suggested action |
| --- | --- | --- |
| High | ≥ 0.70 | Offer a retention discount and call within 7 days |
| Medium | 0.40 – 0.69 | Send a personalised check-in email |
| Low | < 0.40 | No action – keep monitoring |

## Limitations

- **Pre-computed scores:** the app does not run the model; re-run the notebook to refresh them.
- **Optimistic scores for training customers:** only the 34 test-set customers were unseen by the model. The app warns when a customer was in the training set.
- **No retraining:** new customers cannot be scored from the app.
- **Synthetic data:** the dataset was generated for the module.
