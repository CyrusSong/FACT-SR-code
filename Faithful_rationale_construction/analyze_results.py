"""
Result analysis tool.
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import List


def load_jsonl(path: str) -> List[dict]:
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def print_analysis(results: List[dict], title: str = ""):
    total = len(results)
    if total == 0:
        print("No data")
        return

    correct   = sum(1 for r in results if r.get("is_correct") is True)
    wrong     = sum(1 for r in results if r.get("is_correct") is False)
    ambiguous = sum(1 for r in results if r.get("is_ambiguous") is True)
    no_parse  = sum(1 for r in results if r.get("pred_polarity") is None)

    if title:
        print(f"  {title}")
    print(f"  Total samples:       {total}")
    print(f"  Label correct:       {correct}  ({correct/total:.1%})")
    print(f"  Label wrong:         {wrong}   ({wrong/total:.1%})")
    print(f"  Ambiguous predict:   {ambiguous} ({ambiguous/total:.1%})")
    print(f"  Unparseable:         {no_parse}  ({no_parse/total:.1%})")

    # Per-polarity accuracy
    pol_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        pol = r.get("gold_polarity", "unknown")
        pol_stats[pol]["total"] += 1
        if r.get("is_correct") is True:
            pol_stats[pol]["correct"] += 1

    print(f"\n  Per-polarity accuracy:")
    for pol, stat in sorted(pol_stats.items()):
        t, c = stat["total"], stat["correct"]
        print(f"    {pol:10s}: {c}/{t} = {c/t:.1%}")


def show_samples(results: List[dict], n: int = 5, filter_type: str = "wrong"):
    if filter_type == "correct":
        filtered = [r for r in results if r.get("is_correct") is True]
    elif filter_type == "wrong":
        filtered = [r for r in results if r.get("is_correct") is False]
    elif filter_type == "ambiguous":
        filtered = [r for r in results if r.get("is_ambiguous") is True]
    else:
        filtered = results

    print(f"  [{filter_type.upper()}] sample examples (first {min(n, len(filtered))})")

    for i, r in enumerate(filtered[:n]):
        print(f"\n[{i+1}] Text:    {r['text']}")
        print(f"    Aspect:  {r['aspect_term']}")
        print(f"    Gold:    {r['gold_polarity']}  |  Pred: {r.get('pred_polarity', '?')}")
        print(f"    Rationale:\n      {r.get('rationale', '')[:300]}...")


def main():
    parser = argparse.ArgumentParser(description="Analyze generation result quality")
    parser.add_argument("--file", type=str, required=True, help="Path to the JSONL result file")
    parser.add_argument("--show_wrong", type=int, default=3, help="Number of wrong samples to display")
    parser.add_argument("--show_correct", type=int, default=2, help="Number of correct samples to display")
    args = parser.parse_args()

    results = load_jsonl(args.file)
    fname = Path(args.file).name
    print_analysis(results, title=fname)

    if args.show_wrong > 0:
        show_samples(results, n=args.show_wrong, filter_type="wrong")
    if args.show_correct > 0:
        show_samples(results, n=args.show_correct, filter_type="correct")


if __name__ == "__main__":
    main()
