"""Step 3: the two baselines.

(a) original intake routing accuracy on the test set
(b) a scikit-learn logistic-regression model trained on history intake features,
    scored on the test set.
Saves the sklearn predictions so the evaluation can reuse them.
"""

import json

import _bootstrap  # noqa: F401
import pandas as pd
from joblib import dump

from incident_routing import baselines, config


def main():
    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet")

    # (a) original intake routing
    intake_acc, intake_n = baselines.intake_routing_accuracy(test)

    # (b) scikit-learn baseline
    model = baselines.train_sklearn(history)
    skl_acc, preds = baselines.sklearn_accuracy(model, test)

    dump(model, config.DATA_PROCESSED / "sklearn_model.joblib")
    pd.DataFrame({"number": test["number"], "pred": preds}).to_parquet(
        config.DATA_PROCESSED / "sklearn_preds.parquet")

    results = {
        "intake_routing_accuracy": round(float(intake_acc), 4),
        "intake_scored_incidents": int(intake_n),
        "sklearn_accuracy": round(float(skl_acc), 4),
        "test_incidents": int(len(test)),
    }
    with open(config.TABLES / "baselines.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Baselines (test set):")
    print(f"  (a) intake routing accuracy : {intake_acc:.3f} "
          f"(on {intake_n:,} incidents with a known intake group)")
    print(f"  (b) sklearn (logreg) accuracy: {skl_acc:.3f} "
          f"(on {len(test):,} test incidents)")
    print(f"saved -> {config.TABLES / 'baselines.json'}")


if __name__ == "__main__":
    main()
