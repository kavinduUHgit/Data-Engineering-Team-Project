# Machine Learning (ML) Defense & Viva Guide
**Project:** PerfectPetClub — Customer Churn Prediction  
**Author / Team Leader:** Fenil Patel (`fenilpatel5211@gmail.com`)  
**Notebook:** `notebooks/ML_churn_model.ipynb`  
**Winning Model:** Logistic Regression (Regularized Ridge, `regParam=0.01`)  
**Validation Strategy:** 5-Fold Stratified Cross-Validation + 20% Held-Out Test Set (44 customers)

---

## 1. Quick Summary of Results

| Evaluation Metric | 5-Fold Cross-Validation (Training) | Unseen Test Set | Interpretation |
|---|---|---|---|
| **Accuracy** | **90.5%** | **88.6%** (39 / 44) | Only -1.9% drop (no overfitting; healthy variance). |
| **AUC-ROC** | **0.957 ± 0.015** | **0.948** | Exceptional ranking power across both sets. |
| **Recall (Churners Caught)** | — | **82.4%** (14 / 17) | Catches over 8 out of 10 canceling customers. |
| **Precision** | — | **87.5%** (14 / 16) | Only 2 false alarms sent out. |
| **Baseline Accuracy** | 61.1% | 61.1% | Model provides **+27.5% real uplift** over majority class guessing. |

---

## 2. Top Viva Questions & Bulletproof Answers

### Q1: *"Is your model overfitting or underfitting?"*
**Answer:**
> *"Neither. It is in the optimal sweet spot between variance and bias.*
> - *We know it does **not underfit** because it beats the majority baseline (61.1%) by over 27 percentage points, reaching 88.6% test accuracy and 0.948 AUC.*
> - *We know it does **not overfit** because the gap between cross-validation accuracy (90.5%) and unseen test accuracy (88.6%) is only 1.9%. On a small test set of 44 records, a single customer accounts for 2.3% of accuracy, meaning the 1.9% gap is completely within expected sampling variance.*
> - *Additionally, L2 regularization (`regParam=0.01`) was applied to constrain feature weights and prevent memorizing noise."*

---

### Q2: *"Why didn't you achieve 95%–100% accuracy?"*
**Answer:**
> *"Because we eliminated **data leakage**. In initial exploration, we discovered two major leaks:*
> 1. *`auto_renew` is an exact duplicate of the label (`churn_label = 1 - auto_renew`). Keeping it would yield 100% accuracy but be useless in deployment.*
> 2. *Raw subscription day counts (`tenure_days`) gave an artificial **95.5% accuracy** simply because churners are recorded at the end of their 30-day billing cycle, while stayers are recorded mid-cycle at the snapshot date.*
> *We replaced raw days with `cycles_completed` and enforced a strict 3-day pre-renewal prediction cutoff. Our 88.6% accuracy reflects true, honest behavioural signal—not synthetic artifacts."*

---

### Q3: *"Why did you select Logistic Regression over Random Forest or Gradient Boosted Trees?"*
**Answer:**
> *"For three sound engineering reasons:*
> 1. *`LinearSVM` had identical test accuracy (88.6%) but cannot output calibrated probabilities. Logistic Regression outputs a continuous probability (0% to 100%), which is necessary for business risk stratification (`High`, `Medium`, `Low`).*
> 2. *Random Forest achieved 100% precision but had poor recall (missed 5 churners out of 17). Logistic Regression caught 14 out of 17 churners.*
> 3. *Explainability: Logistic Regression coefficients provide clear business interpretability, showing stakeholders exactly which behaviors (such as days of web portal inactivity) drive churn."*

---

## 3. How Can Accuracy & the ML System Be Improved? (Section 13 Deep-Dive)

When asked *"What would you do next to improve this model?"*, cite these **4 advanced data engineering and machine learning improvements**:

### 1. Behavioral Velocity & Trend Features (Feature Engineering)
- Currently, features capture static monthly rates (e.g. `orders_per_month`, `sessions_per_month`) and recency (`log_days_since_last_login`).
- **Improvement:** Implement **velocity ratios**:
  $$\text{Activity Velocity} = \frac{\text{Sessions in Last 14 Days}}{\text{Average 14-Day Sessions Over Customer Lifetime}}$$
  A sudden decay in velocity is the strongest real-world indicator of customer disengagement.
- **Support Intensity:**
  $$\text{Complaint Ratio} = \frac{\text{Complaints}}{\text{Total Orders Completed}}$$
  Distinguishes active buyers who occasionally complain from dissatisfied buyers who complain on every order.

### 2. Business Cost-Utility Threshold Optimization
- The current decision threshold defaults to `0.5` (if probability $\ge 0.5 \rightarrow$ Churn).
- In reality, false alarms and missed churners do not cost the same:
  - **Cost of a False Alarm:** A small discount voucher sent to a customer who would have stayed anyway (~£2 to £5).
  - **Cost of a Missed Churner:** The total Lost Customer Lifetime Value ($\approx £11.99 \times 12 = £143.88$).
- **Improvement:** Use expected-value optimization on the training folds to pick a threshold that minimizes monetary loss rather than raw classification error:
  $$\text{Threshold}^* = \arg\min_T \left( C_{\text{FN}} \cdot \text{FN}(T) + C_{\text{FP}} \cdot \text{FP}(T) \right)$$
  In our threshold sensitivity analysis, lowering or raising the threshold based on campaign cost allows PerfectPetClub to capture churners with maximum financial return.

### 3. Soft-Voting Ensemble (Combining Tree Precision with Linear Recall)
- Random Forest had **100% precision** (0 false alarms).
- Logistic Regression had **82.4% recall** (caught the most churners).
- **Improvement:** Build a blended ensemble:
  $$P(\text{Churn}) = 0.6 \cdot P_{\text{Logistic}} + 0.4 \cdot P_{\text{RandomForest}}$$
  This smooths out individual model variance and reduces edge-case misclassifications.

### 4. Continuous Scoring at Fixed Billing Milestones
- Currently, customers are evaluated at a static snapshot date.
- **Improvement:** In production, run an automated cron pipeline that evaluates every active subscriber exactly **7 days and 3 days before their specific renewal date**, avoiding cross-customer temporal distortion.
