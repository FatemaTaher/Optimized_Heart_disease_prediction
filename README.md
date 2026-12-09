# Optimized Heart Disease Prediction

A screening model that flags people at higher risk of heart disease from a handful of health-survey answers. It stacks an Isolation Forest and an XGBoost classifier under a logistic-regression meta-learner, and it is tuned for **recall**: catching as many at-risk people as possible, at the cost of many false alarms.

## Results

Held-out test set: 59,751 rows (20% stratified split, `random_state=42`). Heart disease is the positive class (9.1% of the data).

| Model | ROC-AUC | Recall (positive) | Precision (positive) |
|---|---|---|---|
| Isolation Forest (trained on negatives only) | 0.713 | 0.35 | 0.29 |
| XGBoost (SMOTE + threshold 0.69) | 0.829 | 0.70 | 0.25 |
| OR-ensemble of the two | 0.779 | 0.72 | 0.24 |
| **Stacking (final model)** | **0.829** | **0.81** | **0.21** |

Stacking confusion matrix: 37,979 true negatives, 16,339 false positives, 1,038 false negatives, 4,395 true positives. It finds 4,395 of 5,433 positive cases (81%) but only about 1 in 5 flagged people actually has the condition (precision 0.21, overall accuracy 0.71).

**How to read this:** the model is a first-pass screen, not a diagnosis. With a 9% base rate, pushing recall to 0.81 costs precision. The ROC-AUC (0.83) is the same as plain XGBoost, so the stacking gain is in recall at the chosen operating point, not in ranking quality.

## Approach

1. **Cleaning:** drop duplicate rows, map the target to 0/1.
2. **Features (8 columns):** `BMI`, a hand-built `Risk_Score` (weighted age category, general health, stroke, difficulty walking, sex and diabetes), ordinal `AgeCategory` and `GenHealth`, and binary `Sex`, `Stroke`, `DiffWalking`, `Diabetic_Simple`.
3. **Preprocessing:** median imputation + `RobustScaler` for numeric features, ordinal and binary encoders for the rest, in one `ColumnTransformer`.
4. **Imbalance:** SMOTE (`sampling_strategy=0.3`, `k_neighbors=3`) for XGBoost; Isolation Forest is trained on the negative class only.
5. **Stacking:** a `LogisticRegression(class_weight="balanced")` meta-learner on the Isolation Forest anomaly score and the XGBoost probability.

## Repository contents

| File | What it is |
|---|---|
| `Optimized Heart Disease Prediction.ipynb` | Full pipeline: data, features, four models, comparison, saved ensemble |
| `heart_disease_dir.csv` | The dataset used by the notebook |
| `By Fatema Taher Okasha.pdf` | PDF comparing an earlier pipeline (Random Forest + Logistic Regression) with this one |

## Run it

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost joblib
jupyter notebook "Optimized Heart Disease Prediction.ipynb"
```

The notebook reads the CSV straight from this repository. XGBoost is configured with `device="cuda"`; change it to `"cpu"` if you have no GPU.

## Limitations

- Survey answers only, no clinical measurements. Not for medical use.
- The `Risk_Score` weights are hand-chosen, not learned.
- One train/test split, no cross-validation or external validation.
