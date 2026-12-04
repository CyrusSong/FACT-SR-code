"""Recompute the classification rows backed by archived confusion counts."""
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def key(row):
    return row["dataset"], row["backbone"], row["scale"], row["method"]


def main():
    with (RESULTS / "classification.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    published = {key(row): row for row in rows if row["evidence"] == "prediction_counts"}
    archive = json.loads((RESULTS / "confusion_matrices.json").read_text(encoding="utf-8"))
    verified = set()
    for run in archive["runs"]:
        identity = key(run)
        table = run["counts"]
        support = sum(map(sum, table))
        if support != run["n_instances"] or identity in verified:
            raise ValueError(f"Invalid or duplicate matrix for {identity}")
        recalls = [sum(row) for row in table]
        predictions = [sum(column) for column in zip(*table)]
        f1 = [2 * row[i] / (recalls[i] + predictions[i]) if recalls[i] + predictions[i] else 0
              for i, row in enumerate(table)]
        acc_pct = 100 * sum(row[i] for i, row in enumerate(table)) / support
        macro_pct = 100 * sum(f1) / len(f1)
        expected = published[identity]
        if (f"{acc_pct:.2f}", f"{macro_pct:.2f}") != (expected["accuracy_pct"], expected["macro_f1_pct"]):
            raise ValueError(f"Metric mismatch for {identity}")
        verified.add(identity)
    if verified != set(published):
        raise ValueError("Missing archived confusion matrices")
    print(f"Verified {len(verified)} prediction-backed rows. {len(rows) - len(verified)} manuscript-only rows.")


if __name__ == "__main__":
    main()
