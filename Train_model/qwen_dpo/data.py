"""Read local FACT-SR records and make sentence-disjoint train/dev/test folds."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

from Train_model.sft_utils import build_explain_input, build_predict_input

DOMAINS = ("restaurant", "laptop")
LABELS = ("positive", "negative", "neutral")
RESPONSE = "\n### Response:\n"
CONNECTOR = re.compile(r"\b(?:therefore|thus|hence|in conclusion)\b", re.I)
DECLARATION = re.compile(
    r"""\b(?:sentiment(?:\s+polarity)?|polarity)\b[^\n]{0,200}?\b(?:is|was|as)\s*["']?(positive|negative|neutral)\b""",
    re.I,
)
HOPS = re.compile(r"\bmentioned\s+aspect\b.+?\bunderlying\s+opinion\b.+?\b(?:therefore|thus|hence|in conclusion)\b", re.I | re.S)


def final_label_match(answer):
    connectors = list(CONNECTOR.finditer(answer))
    if not connectors:
        return None
    matches = list(DECLARATION.finditer(answer, connectors[-1].end()))
    if len(matches) != 1 or re.search(r"\b(?:positive|negative|neutral)\s+or\s+(?:positive|negative|neutral)\b",
                                       answer[connectors[-1].end():], re.I):
        return None
    return matches[0]


def parse_output(answer):
    clean = answer.strip().replace("**", "")
    segments = CONNECTOR.split(clean)
    if len(segments) < 2:
        return None, False
    conclusion = segments[-1]
    labels = {m.group(1).lower() for m in DECLARATION.finditer(conclusion)}
    if len(labels) != 1 or re.search(r"(?:positive|negative|neutral)\s+or\s+(?:positive|negative|neutral)\b",
                                     conclusion, re.I):
        return None, False
    return labels.pop(), bool(HOPS.search(clean))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf8", newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def span(row):
    text, aspect = row["text"], row["aspect_term"]
    start = row.get("aspect_from", row.get("aspect_form"))
    if not aspect or not isinstance(text, str):
        raise ValueError("Expected a review and a nonempty aspect term")
    if start is None:
        start = text.find(aspect)
        if start < 0 or text.find(aspect, start + 1) != -1:
            raise ValueError("Supply aspect_from for a missing or ambiguous target")
    end = row.get("aspect_to")
    end = start + len(aspect) if end is None else end
    if not (type(start) is int and type(end) is int and 0 <= start < end <= len(text)
            and text[start:end] == aspect):
        raise ValueError(f"Aspect span does not identify the target: {row.get('id', row.get('sentence_id'))}")
    return start, end


def prompt(row, task="explain"):
    builder = {"explain": build_explain_input, "predict": build_predict_input}[task]
    return builder(row["text"], row["aspect_term"], *span(row)) + RESPONSE


def prepare(source, output, seed, dev_fraction):
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be strictly between zero and one")
    if output.exists():
        raise FileExistsError(f"Choose a new split directory: {output}")
    records, groups, test_sentences = {}, defaultdict(list), set()
    for domain in DOMAINS:
        for fold in ("train", "test"):
            path = source / f"{domain}_{fold}_ground_truth_final.jsonl"
            values = []
            for line, raw in enumerate(read_jsonl(path), 1):
                if raw.get("domain", domain) != domain or raw.get("split", fold) != fold or raw["gold_polarity"] not in LABELS:
                    raise ValueError(f"Unexpected domain, split or polarity at {path}:{line}")
                start, end = span(raw)
                row = dict(id=f"{domain}:{fold}:{line}", sentence_id=raw["sentence_id"], domain=domain,
                           text=raw["text"], aspect_term=raw["aspect_term"], aspect_from=start, aspect_to=end,
                           gold_polarity=raw["gold_polarity"])
                key = normalized(row["text"])
                row.update(prompt=prompt(row), sentence_group=digest(key))
                if fold == "train":
                    row["completion"] = raw["rationale"].strip()
                    if not row["completion"]:
                        raise ValueError(f"Empty checked rationale: {row['id']}")
                    groups[key].append((domain, row["gold_polarity"]))
                else:
                    test_sentences.add(key)
                values.append(row)
            records[domain, fold] = values
    strata = defaultdict(list)
    for sentence, instances in groups.items():
        if sentence in test_sentences:
            continue
        domains, labels = zip(*instances)
        strata[tuple(sorted(set(domains))), tuple(sorted(set(labels))), len(instances) > 1].append(sentence)
    development = set()
    for sentences in strata.values():
        ordered = sorted(sentences, key=lambda s: digest(f"{seed}\0{s}"))
        development.update(ordered[:round(len(ordered) * dev_fraction)])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        prepared = Path(tmp) / "splits"
        for domain in DOMAINS:
            partitions = {"train": [], "dev": [], "test": records[domain, "test"]}
            for row in records[domain, "train"]:
                key = normalized(row["text"])
                if key not in test_sentences:
                    partitions["dev" if key in development else "train"].append(row)
            for fold, rows in partitions.items():
                if not rows:
                    raise ValueError(f"Empty {domain}/{fold} fold; check data and dev_fraction")
                write_jsonl(prepared / domain / f"{fold}.jsonl", (dict(row, split=fold) for row in rows))
        prepared.rename(output)


def read_fold(path, fold):
    rows = read_jsonl(path)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Expected a nonempty fold with unique target IDs: {path}")
    for row in rows:
        if (row["split"] != fold or row["domain"] not in DOMAINS or row["gold_polarity"] not in LABELS
                or row["prompt"] != prompt(row) or row["sentence_group"] != digest(normalized(row["text"]))):
            raise ValueError(f"Unexpected prompt, sentence identity or split: {row['id']}")
    if len({r["domain"] for r in rows}) != 1:
        raise ValueError(f"Expected one domain per training run: {path}")
    return rows
