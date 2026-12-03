import json
from .pipeline import synthetic_spectroscopy_data, evaluate_models

if __name__ == "__main__":
    x, y = synthetic_spectroscopy_data()
    print(json.dumps(evaluate_models(x, y), indent=2, sort_keys=True))
