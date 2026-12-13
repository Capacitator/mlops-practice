# MLOps practice (Week 2-4)
Train a RandomForest on the scikit-learn wine dataset with experiment tracking (MLflow), a model-quality gate in tests, saved artifacts and an error analysis (misclassified.csv), all run in CI.

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q
    python src/train.py --n-estimators 200
    mlflow ui   # compare runs at http://localhost:5000 (use --port 5002 if busy)
