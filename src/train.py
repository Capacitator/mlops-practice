"""Train a classifier, track the run with MLflow, save the model and an error analysis."""
import argparse, json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

ARTIFACTS = Path("artifacts")


def load_data(seed=42):
    X, y = load_wine(return_X_y=True, as_frame=True)
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)


def train(n_estimators=100, max_depth=None, seed=42):
    X_tr, X_te, y_tr, y_te = load_data(seed)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=seed)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {"accuracy": accuracy_score(y_te, pred), "f1_macro": f1_score(y_te, pred, average="macro")}
    errors = X_te[pred != y_te].assign(true=y_te[pred != y_te], predicted=pred[pred != y_te])
    return model, metrics, errors, classification_report(y_te, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-estimators", type=int, default=100)
    ap.add_argument("--max-depth", type=int, default=None)
    a = ap.parse_args()
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("wine-classifier")
    with mlflow.start_run():
        mlflow.log_params({"n_estimators": a.n_estimators, "max_depth": a.max_depth})
        model, metrics, errors, report = train(a.n_estimators, a.max_depth)
        mlflow.log_metrics(metrics)
        ARTIFACTS.mkdir(exist_ok=True)
        joblib.dump(model, ARTIFACTS / "model.joblib")
        errors.to_csv(ARTIFACTS / "misclassified.csv", index=False)
        (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
        mlflow.log_artifacts(str(ARTIFACTS))
        print(report, metrics)


if __name__ == "__main__":
    main()
