# ML model screening

How the four models in `notebooks/ML_churn_model.ipynb` were chosen.

## Method

- **Candidates:** the classifiers in Spark's classification guide (<https://spark.apache.org/docs/latest/ml-classification-regression.html>).
- **Same conditions for every model:** the same features, the same preparation pipeline, the same training set (176 customers) and the same 5-fold cross-validation (seed 42) as the notebook.
- **Tuning:** each model's grid was tuned on cross-validated AUC-ROC; the winning setting was then cross-validated for accuracy on the same folds.
- **The test set was not used** for this choice.

## Results

Ordered from the lowest to the highest cross-validated accuracy.

| Model | Spark class | CV accuracy | CV AUC-ROC | Kept? |
| --- | --- | --- | --- | --- |
| Factorisation Machine | `FMClassifier` | 0.771 | 0.882 | No |
| Decision Tree | `DecisionTreeClassifier` | 0.823 | 0.899 | No |
| Gradient-Boosted Trees | `GBTClassifier` | 0.879 | 0.944 | No |
| Naive Bayes (Gaussian) | `NaiveBayes` | 0.881 | 0.924 | **Yes** |
| Random Forest | `RandomForestClassifier` | 0.898 | 0.949 | **Yes** |
| Logistic Regression | `LogisticRegression` | 0.905 | 0.957 | **Yes** |
| Linear SVM | `LinearSVC` | 0.921 | 0.957 | **Yes** |

## Decision

- **Kept:** the four models with the highest cross-validated accuracy.
- **Close call:** Gradient-Boosted Trees missed fourth place by 0.002 (well within the noise of 176 customers). It was also by far the slowest model to tune.
- **Not screened:**
  - `MultilayerPerceptronClassifier` (neural network): the team decided not to use neural network methods.
  - `OneVsRest`: only applies to problems with more than two classes.

## Notes

- The four kept models show exactly these numbers in section 10 of the notebook.
- The three models that were not kept were measured once during development (16 November 2026) and are not re-run by the notebook.
