import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold

df = pd.read_csv(r"Data analys/Machine learning/adult.csv", na_values="?", skipinitialspace=True)
df = df.dropna()

X = pd.get_dummies(df.drop("income", axis=1), drop_first=True)
y = (df["income"] == ">50K").astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1)
xgb.fit(X_train, y_train)

texmin = xgb.predict(X_test)
cv = cross_val_score(xgb, X, y, cv=5, n_jobs=-1)

print(f"XGBoost Test: {accuracy_score(y_test, texmin)*100:.2f}%")
print(f"XGBoost 5-Fold CV: {cv.mean()*100:.2f}%")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv = cross_val_score(xgb, X, y, cv=skf, n_jobs=-1)
print(f"Shuffled 5-Fold CV: {cv.mean()*100:.2f}%")