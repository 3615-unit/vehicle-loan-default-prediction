# Vehicle Loan Default Prediction

A data science project to predict whether an indirect vehicle loan (dealer-originated financing) will default on its next payment.

## 1.0 Business Problem

Financial institutions that lend through a dealer network (indirect lending) take on risk they can't fully see at the point of sale — the dealer, not the lender, is the one talking to the customer. Once a loan is on the books, the lender needs a way to identify which accounts are likely to default so collections and credit teams can act early, rather than discovering trouble only once payments actually stop.

This project builds and compares several models to predict loan default using origination data (loan amount, asset value, credit bureau history, demographics) from a real portfolio of ~233,000 dealer-originated vehicle loans.

## 2.0 Business Assumptions

- The dataset (L&T Vehicle Loan Default Prediction, via Kaggle/UCI-style public release) is Indian two-wheeler dealer financing — technically motorcycles/scooters, not cars, but structurally identical to indirect auto lending: dealer-originated, asset-backed, LTV-driven risk.
- Base default rate in this portfolio is 21.7% — imbalanced enough that plain accuracy is a misleading metric, addressed throughout via balanced accuracy and Cohen's kappa.
- Age is a restricted variable for credit decisions under the Equal Credit Opportunity Act (US) — tested for its relationship to default as an analytical exercise, but excluded from consideration as a usable feature in any real deployment.

## 3.0 Solution Strategy

**Step 01. Data Description:** Loaded and profiled 233,154 loan records across 41 raw columns; checked missing values, data types, and target balance.

**Step 02. Feature Engineering:** Parsed text-formatted duration fields into numeric months, derived borrower age from date-of-birth/disbursal-date (correcting a 2-digit-year parsing bug along the way), cleaned the credit bureau score field (which used placeholder codes for ~56% of borrowers with no real score), and one-hot encoded categorical fields.

**Step 03. Data Filtering:** Dropped pure identifier columns (UniqueID, pincode, employee code) with no standalone predictive meaning.

**Step 04. Exploratory Data Analysis:** Tested hypotheses against the default target — bureau score availability, employment type, age, loan-to-value — confirming real, business-sensible relationships in the data.

**Step 05. Data Preparation:** Stratified 75/25 train/test split; standardized numeric features for scale-sensitive models.

**Step 06. Machine Learning Modeling:** Trained and cross-validated six models — a dummy baseline, logistic regression, KNN, SVM, random forest, and XGBoost — each evaluated on balanced accuracy, precision, recall, F1, and kappa.

**Step 07. Hyperparameter Fine-Tuning:** Tuned the best-performing model (XGBoost) via randomized search over 20 candidate configurations.

**Step 08. Conclusions:** Validated the tuned model against a held-out test set never touched during training or tuning, and translated its performance into an estimated business dollar impact.

## 4.0 Top Insights

- #### More than half the portfolio has no usable credit bureau score.
    **TRUE:** ~56% of borrowers fall into "No Bureau History Available" or various "Not Scored" categories. These aren't real risk scores — checking the data confirmed they're placeholder codes (0, 11-18) completely disconnected from the real bureau score scale (roughly 300-890 for borrowers who do have a score). This is the central fact of the portfolio, not a data quality footnote: the primary credit signal is missing for the majority of borrowers.

- #### Borrowers with no bureau history default at a meaningfully higher rate.
    **TRUE:** 22.97% default rate for borrowers with no usable score vs. 20.12% for those with one — consistent with thin-file borrowers being inherently harder to assess.

- #### Younger borrowers are meaningfully riskier, in a clean, monotonic pattern.
    **TRUE:** Default rate slides from 24.1% (ages 18-25) down to 18.4% (ages 55-70) — the strongest single relationship found in EDA. Age is restricted from use under ECOA, but this pattern is exactly why that restriction exists.

## 5.0 Machine Learning Applied

Cross-validated results (5-fold), default hyperparameters, class imbalance addressed via `class_weight="balanced"` (or XGBoost's `scale_pos_weight`) where supported:

| Model | Balanced Accuracy | Precision | Recall | F1 | Kappa |
|---|---|---|---|---|---|
| Dummy | 0.501 | 0.218 | 0.216 | 0.217 | 0.001 |
| Logistic Regression | 0.597 | 0.285 | 0.639 | 0.394 | 0.135 |
| KNN | 0.524 | 0.302 | 0.132 | 0.184 | 0.059 |
| SVM | 0.594 | 0.285 | 0.612 | 0.389 | 0.134 |
| Random Forest | 0.547 | 0.347 | 0.198 | 0.252 | 0.112 |
| XGBoost | 0.610 | 0.302 | 0.610 | 0.404 | 0.160 |

(SVM evaluated on a 20,000-row subsample due to poor scaling of `SVC` on the full training set; all other models used the full ~175,000-row training set.)

XGBoost was the clear winner on kappa and balanced accuracy, consistent with it generally being a strong performer on structured/tabular data once class imbalance is properly handled.

## 6.0 Machine Learning Performance

XGBoost was tuned via `RandomizedSearchCV` (20 candidates, 5-fold CV, optimized for kappa):

**Best parameters:** `subsample=0.6, n_estimators=300, min_child_weight=1, max_depth=8, learning_rate=0.05, colsample_bytree=0.6`

**Cross-validated kappa:** 0.169 (up modestly from 0.160 at default settings)

Performance on the held-out test set (never used in training or tuning):

| Balanced Accuracy | Precision | Recall | F1 | Kappa |
|---|---|---|---|---|
| 0.613 | 0.308 | 0.600 | 0.407 | 0.169 |

Test-set performance closely matches cross-validated performance, indicating the model generalizes rather than having overfit to training data.

**What drives the prediction:** `ltv` (loan-to-value) and `PERFORM_CNS.SCORE` (bureau score) were the two strongest predictors across three independently-built models (logistic regression, random forest, XGBoost) — a strong convergence signal. Secondary drivers appearing across multiple models: `asset_cost`, `CREDIT.HISTORY.LENGTH`, `NO.OF_INQUIRIES`, `DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS`, self-employment status, and age.

## 7.0 Business Results

On the test set (58,289 loans): the tuned model correctly caught 7,597 true defaults, missed 5,056, and raised 17,063 false alarms.

Using illustrative cost assumptions (not researched figures — see Next Steps): catching a default early is assumed to improve recovery from 30% to 60% of the loan's disbursed amount (avg. 56,270 for defaulted loans in this portfolio); a false alarm is assumed to cost a flat 500 in wasted collections/review effort.

- Savings per correctly caught default: 16,881
- Total savings from 7,597 caught defaults: 128,246,037
- Total cost from 17,063 false alarms: 8,531,500
- **Net estimated value of using the model (on this test set): 119,714,537**

## 8.0 Conclusions

Class imbalance was the central technical challenge throughout — several models (logistic regression, SVM) initially collapsed to predicting the majority class entirely until properly weighted, and random forest's weight-based rebalancing proved less effective than the same approach applied to linear/margin-based models, a real and useful finding in its own right. Once addressed, XGBoost delivered the strongest, most generalizable performance, with real business value under the stated assumptions.

## 9.0 Lessons Learned

- Class-weight rebalancing works differently across model types — strong and direct for logistic regression and SVM, weaker for tree ensembles like random forest, since it only reweights the split criterion rather than the data each tree actually sees.
- Data quality issues (placeholder bureau scores, a 2-digit-year date parsing bug, text-formatted duration fields) needed to be caught and fixed before they silently corrupted the model — not assumed away.
- Dropping a feature (`ltv`) early without revisiting that decision hid real signal, which then partially resurfaced as apparent (but spurious) importance on arbitrary ID columns (`branch_id`, `supplier_id`, `manufacturer_id`, `State_ID`) — an issue that resolved once `ltv` was properly reincluded, a useful reminder to question a model's odd-looking feature importance rather than accept it at face value.
- A dollar-value business translation is only as trustworthy as its input assumptions — a single confident-looking number can be more misleading than a range.

## 10.0 Next Steps

- Run a sensitivity analysis on the business-results assumptions (recovery-rate gap, false-positive cost) across a range of plausible values, rather than presenting a single point estimate as if it were precise.
- Audit permitted features for proxy effects on restricted variables (age) before any production use, given ECOA constraints.
- Properly encode dealer/branch/state/manufacturer identifiers as meaningful features (e.g., historical default rate by dealer) rather than leaving them as raw, arbitrarily-numbered IDs.
- Explore direct threshold tuning (rather than relying on `class_weight` alone) to improve random forest's comparatively weak recall.

## License

MIT