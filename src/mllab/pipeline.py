from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def synthetic_spectroscopy_data(seed=17, samples=600, features=24):
    return make_classification(n_samples=samples, n_features=features, n_informative=12,
        n_redundant=4, weights=[.58,.42], class_sep=1.0, random_state=seed)

def evaluate_models(x, y, seed=17):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=seed, class_weight="balanced")
    }
    results = {}
    for name, model in models.items():
        probabilities = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
        predictions = probabilities >= .5
        results[name] = {
            "accuracy": float(accuracy_score(y, predictions)),
            "f1": float(f1_score(y, predictions)),
            "roc_auc": float(roc_auc_score(y, probabilities)),
            "brier": float(brier_score_loss(y, probabilities))
        }
    return results
