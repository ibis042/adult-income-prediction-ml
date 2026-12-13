# adult-income-prediction-ml
Income classification (>50K vs &lt;=50K) on the Adult Census dataset using Scikit-learn Pipeline, Random Forest, GridSearchCV, and Joblib.
# Adult Income Prediction (ML)

A machine learning project that predicts whether an individual's annual income exceeds **$50K** based on demographic and employment data from the Adult Census dataset.

## Workflow
1. **Data Cleaning & Preprocessing:** Handled missing values (`?` and leading whitespace), dropped null rows, and applied one-hot encoding (`pd.get_dummies`).
2. **Pipeline (Logistic Regression):** Combined `StandardScaler` and `LogisticRegression` into a single `Pipeline` to prevent data leakage.
3. **Random Forest & Cross-Validation:** Evaluated a baseline `RandomForestClassifier` on both the test split and 5-Fold Cross-Validation.
4. **Hyperparameter Tuning:** Used `GridSearchCV` (3-Fold CV) to optimize `n_estimators` and `max_depth`.
5. **Model Persistence:** Saved the best estimator (`grid.best_estimator_`) to disk using `joblib`.

## Results

| Model / Method | Accuracy |
| :--- | :---: |
| Logistic Regression (`Pipeline` + `StandardScaler`) | 84.20% |
| Random Forest (Test Split) | 85.03% |
| Random Forest (5-Fold CV Baseline) | 81.21% |
| **Random Forest (`GridSearchCV` Best CV)** | **82.58%** |

**Best Hyperparameters:** `max_depth=15`, `n_estimators=100`

### Top 3 Most Important Features
1. `capital.gain` — 18.31%
2. `marital.status_Married-civ-spouse` — 17.16%
3. `education.num` — 9.38%

## Tech Stack
* Python
* Pandas
* Scikit-learn (`Pipeline`, `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, `GridSearchCV`)
* Joblib

## How to Run
```bash
pip install pandas scikit-learn joblib
python AdultIncome_ML.py
