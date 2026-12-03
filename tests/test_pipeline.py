from mllab.pipeline import synthetic_spectroscopy_data, evaluate_models

def test_synthetic_data_is_reproducible():
    x1, y1 = synthetic_spectroscopy_data(seed=5)
    x2, y2 = synthetic_spectroscopy_data(seed=5)
    assert (x1 == x2).all()
    assert (y1 == y2).all()

def test_metrics_are_bounded_and_complete():
    x, y = synthetic_spectroscopy_data(samples=240)
    results = evaluate_models(x, y)
    assert set(results) == {"logistic_regression", "random_forest"}
    for metrics in results.values():
        assert set(metrics) == {"accuracy", "f1", "roc_auc", "brier"}
        assert all(0 <= value <= 1 for value in metrics.values())
