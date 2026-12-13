import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import train, load_data


def test_data_split_is_stratified_and_complete():
    X_tr, X_te, y_tr, y_te = load_data()
    assert len(X_tr) + len(X_te) == 178
    assert set(y_tr) == set(y_te) == {0, 1, 2}


def test_model_quality_gate():
    """Fail CI if the model gets worse than a minimum bar."""
    _, metrics, _, _ = train()
    assert metrics["accuracy"] >= 0.90


def test_training_is_reproducible():
    assert train(seed=1)[1] == train(seed=1)[1]
