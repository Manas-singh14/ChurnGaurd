# Business Impact Summary

## Problem
Predict customer churn to enable proactive retention offers, minimizing 
revenue loss from customers who leave.

## Model Performance
- XGBoost (tuned via RandomizedSearchCV): ROC-AUC 0.844
- Logistic Regression baseline: ROC-AUC 0.841

## Business-Optimized Decision Threshold
Rather than using the default 0.5 classification threshold, the optimal 
threshold was derived by maximizing expected net business value, based on:
- Average customer LTV: $1,200
- Cost of a retention offer: $100
- Cost of a missed churner (false negative): $1,200 (lost LTV)
- Cost of a false positive: $100 (wasted offer)

**Optimal threshold: 0.17** (vs. default 0.50)

| Metric | Default (0.50) | Optimal (0.17) |
|---|---|---|
| Recall (churners caught) | 82% | 97.6% |
| Precision | 52% | 37% |
| Net value (test set) | $307,200 | $340,400 |

**Result: $33,200 improvement in net retention value (+10.8%) on the 
test set, achieved by tuning the decision threshold alone — no change 
to the underlying model.**

## Why this threshold, not a "better" one
Since a missed churner costs 12x more than a wasted retention offer, 
the model is deliberately tuned to prioritize recall over precision. 
This is a business policy decision, not a fixed model property — 
different cost assumptions would produce a different optimal threshold.

## Key Churn Drivers (SHAP Analysis)
The top drivers of churn risk, ranked by average impact on model output:
1. Contract type (month-to-month contracts carry the highest risk)
2. Tenure (newer customers are significantly more likely to churn)
3. Internet service type (fiber optic customers show elevated risk, 
   likely tied to higher cost)
4. Payment method (electronic check users churn more than automatic 
   payment methods)

These findings align with the exploratory analysis and suggest retention 
efforts should prioritize: (a) incentivizing longer contract commitments, 
(b) targeted outreach in customers' first 6 months, and (c) reviewing 
fiber optic pricing/value perception.