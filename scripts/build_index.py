"""Step 4: embed the history intake strings and build the FAISS index.

Also prints a quick sanity check: how often the majority group among the top-10
retrieved history neighbors matches the true group on the test set.
"""

import _bootstrap  # noqa: F401
import pandas as pd

from incident_routing import config, retrieval


def main():
    history = pd.read_parquet(config.DATA_PROCESSED / "history.parquet")
    test = pd.read_parquet(config.DATA_PROCESSED / "test.parquet")

    retrieval.build_index(history)

    # sanity check on a sample of the test set
    r = retrieval.Retriever()
    sample = test.sample(min(500, len(test)), random_state=config.SEED)
    correct = 0
    for _, row in sample.iterrows():
        neighbors = r.query(row)
        group, _ = retrieval.majority_group(neighbors)
        if group == row[config.TARGET]:
            correct += 1
    acc = correct / len(sample)
    print(f"retrieval sanity: neighbor-majority accuracy = {acc:.3f} "
          f"on {len(sample)} sampled test incidents")


if __name__ == "__main__":
    main()
