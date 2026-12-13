# Adult Income Prediction (ML)

A machine learning project that predicts whether an individual's annual income exceeds **$50K** based on demographic and employment data from the Adult Census dataset.

## Workflow
1. **Data Cleaning & Preprocessing:** Handled missing values (`?` and leading whitespace), dropped null rows, and applied one-hot encoding (`pd.get_dummies`).
2. **Pipeline (Logistic Regression):** Combined `StandardScaler` and `LogisticRegression` into a single `Pipeline` to prevent data leakage.
3. **Random Forest & Cross-Validation:** Evaluated a baseline `RandomForestClassifier` on both the test split and 5-Fold Cross-Validation.
4. **Hyperparameter Tuning:** Used `GridSearchCV` (3-Fold CV) to optimize `n_estimators` and `max_depth`.
5. **Model Persistence:** Saved the best Random Forest estimator (`grid.best_estimator_`) to disk using `joblib`.
6. **Gradient Boosting (XGBoost):** Trained an `XGBClassifier` and evaluated it with both standard 5-Fold CV and shuffled `StratifiedKFold` CV to account for row ordering in the dataset.

## Results

| Model / Method | Accuracy |
| :--- | :---: |
| Logistic Regression (`Pipeline` + `StandardScaler`) | 84.20% |
| Random Forest (Test Split) | 85.03% |
| Random Forest (5-Fold CV Baseline) | 81.21% |
| Random Forest (`GridSearchCV` Best CV) | 82.58% |
| XGBoost (5-Fold CV Unshuffled) | 81.49% |
| XGBoost (Test Split) | 86.62% |
| **XGBoost (`StratifiedKFold` Shuffled 5-Fold CV)** | **86.88%** |

**Random Forest Best Hyperparameters:** `max_depth=15`, `n_estimators=100`

### Key Finding
Standard unshuffled 5-Fold CV produced lower scores (81.21%–81.49%) due to row ordering in `adult.csv`. Applying `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` revealed XGBoost's true generalization performance at **86.88%**.

### Top 3 Most Important Features (Random Forest)
1. `capital.gain` — 18.31%
2. `marital.status_Married-civ-
