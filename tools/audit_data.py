"""Summarize local FACT-SR JSONL splits and compare them with the archived data manifest."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sample_key(row):
    return (row["text"], row["aspect_term"], row["aspect_from"], row["aspect_to"], row["gold_polarity"])


def summarize(directory):
    result = {}
    for domain in ("restaurant", "laptop"):
        splits = {}
        for split in ("train", "test"):
            path = directory / f"{domain}_{split}_ground_truth_final.jsonl"
            with path.open(encoding="utf-8-sig") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            digest = hashlib.sha256()
            for row in rows:
                canonical = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                digest.update((canonical + "\n").encode("utf-8"))
            result[f"{domain}_{split}"] = {
                "records": len(rows),
                "polarity_counts": dict(sorted(Counter(row["gold_polarity"] for row in rows).items())),
                "canonical_jsonl_sha256": digest.hexdigest(),
            }
            splits[split] = [sample_key(row) for row in rows]
        train_keys = set(splits["train"])
        result[f"{domain}_test"]["test_rows_also_in_train"] = sum(key in train_keys for key in splits["test"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the four local gold JSONL files")
    parser.add_argument("--check", action="store_true", help="Require an exact match to the archived manifest")
    args = parser.parse_args()
    actual = summarize(args.directory)
    print(json.dumps(actual, indent=2))
    if args.check:
        archived = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
        if archived != actual:
            raise SystemExit("The supplied files differ from the archived splits.")
        print("Local splits match the archived manifest.")


if __name__ == "__main__":
    main()
