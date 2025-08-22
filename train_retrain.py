# train_retrain.py
# Run from project root: python train_retrain.py
import os, json, shutil
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

BASE = os.path.abspath(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE, "data", "churn_data.csv")
ART_DIR = os.path.join(BASE, "artifacts")
os.makedirs(ART_DIR, exist_ok=True)

print("Loading data from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

# quick sanity checks
if "customerID" not in df.columns:
    raise SystemExit("dataset missing 'customerID' column - check data/churn_data.csv")

target = "Churn"
X = df.drop(columns=[target, "customerID"])
y = (df[target] == "Yes").astype(int)

# identify categorical and numeric
cat_features = X.select_dtypes(include=["object"]).columns.tolist()
num_features = X.select_dtypes(exclude=["object"]).columns.tolist()

print("Categorical features:", cat_features)
print("Numeric features:", num_features)

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# OneHotEncoder compatibility: try both param names
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

preprocess = ColumnTransformer([
    ("cat", ohe, cat_features),
    ("num", StandardScaler(), num_features),
])

clf = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=1000, solver="saga", n_jobs=-1))
])

print("Training model ...")
clf.fit(X_train, y_train)

print("Evaluating ...")
y_proba = clf.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)
auc = roc_auc_score(y_test, y_proba)
report = classification_report(y_test, y_pred, digits=4)
print("ROC AUC:", auc)
print(report)

# backup old artifact if exists
model_path = os.path.join(ART_DIR, "model.joblib")
meta_path = os.path.join(ART_DIR, "metadata.json")
if os.path.exists(model_path):
    shutil.copy2(model_path, model_path + ".bak")
    print("Backed up existing model to", model_path + ".bak")

# save new artifacts
joblib.dump(clf, model_path, compress=3)
meta = {
    "features_order": X.columns.tolist(),
    "categorical_features": cat_features,
    "numeric_features": num_features,
    "target": target,
    "metrics": {"roc_auc": float(auc)}
}
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("Saved model to:", model_path)
print("Saved metadata to:", meta_path)
print("Retraining finished — now restart Streamlit and test the app.")
