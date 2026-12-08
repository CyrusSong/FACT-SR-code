"""Prepare anonymous first-pass comparisons and score a completed review locally."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import secrets
import tempfile

from .data import LABELS, digest, normalized, parse_output, read_fold, read_jsonl, write_jsonl


VERDICTS = ("supported", "wrong_aspect", "unsupported", "uninformative", "uninterpretable")


def _index(rows):
    by_id = {}
    for row in rows:
        if row["id"] in by_id:
            raise ValueError(f"Duplicate target or review ID: {row['id']}")
        by_id[row["id"]] = row
    if not by_id:
        raise ValueError("Empty review input")
    return by_id


def _classification(rows, outputs):
    counts = Counter()
    for r in rows:
        label, _ = parse_output(outputs[r["id"]]["rationale"])
        counts[r["gold_polarity"], label] += 1
    f1 = []
    for label in LABELS:
        support = sum(n for (g, _), n in counts.items() if g == label)
        predicted = sum(n for (_, p), n in counts.items() if p == label)
        f1.append(2 * counts[label, label] / (support + predicted) if support + predicted else 0.0)
    correct = sum(counts[label, label] for label in LABELS)
    return dict(n=len(rows), correct=correct, accuracy=correct/len(rows), macro_f1=sum(f1)/len(f1),
                class_f1=dict(zip(LABELS, f1)), unparsed=sum(counts[label, None] for label in LABELS))


def export(test_files, control_files, dpo_files, out, per_domain, seed, manifest):
    if out.exists():
        raise FileExistsError(f"Choose a new review directory: {out}")
    if per_domain < 1:
        raise ValueError("per-domain must be positive")
    test = _index(r for path in test_files for r in read_fold(path, "test"))
    arms = {name: _index(r for p in paths for r in read_jsonl(p))
            for name, paths in (("control", control_files), ("dpo", dpo_files))}
    if any(records.keys() != test.keys() for records in arms.values()):
        raise ValueError("Both generation sets must cover exactly the supplied test IDs")
    domains = sorted({r["domain"] for r in test.values()})
    if manifest:
        chosen = _index(read_jsonl(manifest))
        selected = []
        for ident, entry in chosen.items():
            row = test[ident]
            fields = [row[k] for k in ("text", "aspect_term", "aspect_from", "aspect_to")]
            fingerprint = digest(json.dumps(fields, ensure_ascii=False, separators=(",", ":")))
            if entry.get("fingerprint", fingerprint) != fingerprint or entry.get("domain", row["domain"]) != row["domain"]:
                raise ValueError(f"Frozen target no longer matches the source: {ident}")
            selected.append(row)
    else:
        selected = []
        for domain in domains:
            rows = [r for r in test.values() if r["domain"] == domain]
            seen = set()
            for row in sorted(rows, key=lambda r: digest(f"{seed}:{r['id']}")):
                sentence = normalized(row["text"])
                if sentence not in seen:
                    selected.append(row)
                    seen.add(sentence)
                    if len(seen) == per_domain:
                        break
    review, key = [], []
    for row in selected:
        answers = defaultdict(list)
        for method, outputs in arms.items():
            answers[outputs[row["id"]]["rationale"]].append(method)
        for answer, methods in answers.items():
            entry = {k: row[k] for k in ("text", "aspect_term", "aspect_from", "aspect_to")}
            entry.update(id=secrets.token_hex(16), answer=answer)
            review.append(dict(entry, verdict="", reason=""))
            label, _ = parse_output(answer)
            key.append(dict(entry, target_id=row["id"], domain=row["domain"], methods=methods,
                            correct=label == row["gold_polarity"]))
    random.SystemRandom().shuffle(review)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "packet"
        write_jsonl(folder / "review.jsonl", review)
        write_jsonl(folder / "private/key.jsonl", key)
        metrics = {d: {m: _classification([r for r in test.values() if r["domain"] == d], outputs)
                       for m, outputs in arms.items()} for d in domains}
        (folder / "private/classification.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        folder.rename(out)


def score(key_path, decisions):
    import numpy as np
    key, reviews = _index(read_jsonl(key_path)), _index(read_jsonl(decisions))
    if key.keys() != reviews.keys():
        raise ValueError("Each anonymous answer needs exactly one verdict")
    targets, totals = defaultdict(dict), defaultdict(Counter)
    for ident, record in key.items():
        judgment = reviews[ident]
        if (judgment["verdict"] not in VERDICTS or not str(judgment["reason"]).strip() or
                any(record[k] != judgment[k] for k in ("text", "aspect_term", "aspect_from", "aspect_to", "answer"))):
            raise ValueError(f"Invalid or mismatched judgment: {ident}")
        supported = judgment["verdict"] == "supported"
        passed = int(supported and record["correct"])
        target = targets[record["domain"], record["text"], record["target_id"]]
        for method in record["methods"]:
            if method in target:
                raise ValueError("A target has multiple judgments for the same method")
            target[method] = passed
            totals[record["domain"], method].update(n=1, label_correct=int(record["correct"]),
                                                    supported=int(supported), joint_pass=passed)
    by_domain = defaultdict(lambda: defaultdict(list))
    for (domain, sentence, _), methods in targets.items():
        by_domain[domain][sentence].append(methods["dpo"] - methods["control"])
    rng = np.random.default_rng(42)
    means, draws = [], []
    for domain in sorted(by_domain):
        groups = list(by_domain[domain].values())
        sums = np.array([sum(g) for g in groups])
        sizes = np.array([len(g) for g in groups])
        means.append(sums.sum()/sizes.sum())
        indices = rng.integers(len(groups), size=(10000, len(groups)))
        draws.append(sums[indices].sum(1)/sizes[indices].sum(1))
    return dict(arms={f"{d}/{m}": dict(c, joint_rate=c["joint_pass"]/c["n"]) for (d, m), c in totals.items()},
                domain_equal_dpo_minus_control=float(np.mean(means)),
                sentence_paired_95ci=np.quantile(np.mean(draws, axis=0), [0.025, 0.975]).tolist())
