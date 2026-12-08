"""Build same-label evidence preferences and teacher polarity corrections on the training fold."""
from collections import defaultdict
import csv
import random

from .data import LABELS, digest, final_label_match, normalized, parse_output, prompt, span

EVIDENCE = "same_label_evidence"
POLARITY = "archived_polarity_only"


def _span_key(text, aspect, start):
    return normalized(text), normalized(aspect), len(normalized(text[:start]))


def _indices(tagged, tokens):
    annotation = [item.rsplit("\\", 1) for item in tagged.split()]
    if len(annotation) != len(tokens) or any(len(entry) != 2 or entry[1] not in {"B", "I", "O"}
                                             for entry in annotation):
        raise ValueError("TOWE tokens and BIO annotations differ")
    indices = [i for i, (_, tag) in enumerate(annotation) if tag in ("B", "I")]
    # The released TSV contains spelling differences on some unmarked context words.
    if any(annotation[i][0] != tokens[i] for i in indices):
        raise ValueError("TOWE marked span differs from the source tokens")
    return indices


def evidence_candidates(train, tsv, seed):
    index = {}
    for row in train:
        key = _span_key(row["text"], row["aspect_term"], row["aspect_from"])
        index.setdefault(key, row)
    sentences = defaultdict(dict)
    with tsv.open(encoding="utf-8-sig", newline="") as f:
        for annotation in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            words = annotation["sentence"].split()
            target = _indices(annotation["target_tags"], words)
            opinion = _indices(annotation["opinion_words_tags"], words)
            if (not target or not opinion or len(opinion) > 6 or opinion != list(range(opinion[0], opinion[-1]+1))
                    or (opinion[0] and words[opinion[0]-1].casefold() in {"not", "no", "never", "n't"})):
                continue
            key = (normalized(annotation["sentence"]), normalized("".join(words[i] for i in target)),
                   len(normalized("".join(words[:target[0]]))))
            if key in index:
                row = index[key]
                phrase = " ".join(words[i] for i in opinion)
                sentences[key[0]][row["id"]] = row, phrase, set(opinion), words
    rng = random.Random(seed)
    records = []
    for group in sentences.values():
        for row, good, positions, words in group.values():
            alternatives = [(peer, bad) for peer, bad, other_positions, other_words in group.values()
                            if row["gold_polarity"] == peer["gold_polarity"] and words == other_words
                            and normalized(row["aspect_term"]) != normalized(peer["aspect_term"])
                            and positions.isdisjoint(other_positions) and normalized(good) != normalized(bad)]
            if not alternatives:
                continue
            peer, bad = rng.choice(alternatives)
            target, label = row["aspect_term"], row["gold_polarity"]
            answers = [f'The mentioned aspect in this review is "{target}".\n'
                       f'The underlying opinion towards "{target}" is expressed by the words "{quote}".\n'
                       f'Therefore, the sentiment polarity towards "{target}" is {label}.'
                       for quote in (good, bad)]
            records.append(dict(id=row["id"], text=row["text"], aspect_term=target, aspect_from=row["aspect_from"],
                                aspect_to=row["aspect_to"], gold_polarity=label, other_id=peer["id"],
                                target_words=good, alternative_words=bad, prompt=row["prompt"], source="towe_swap",
                                chosen=answers[0], rejected=answers[1], approved=False))
    rng.shuffle(records)
    return records


def validate_pair(row, target):
    label, kind = target["gold_polarity"], row["source"]
    if row["gold_polarity"] != label or kind not in (EVIDENCE, POLARITY):
        raise ValueError(f"Unknown preference kind or mismatched polarity: {target['id']}")
    if row["prompt"] != prompt(target, "explain" if kind == EVIDENCE else "predict"):
        raise ValueError(f"Prompt does not match the training target: {target['id']}")
    chosen, rejected = row["chosen"], row["rejected"]
    if kind == EVIDENCE:
        if (normalized(chosen) == normalized(rejected) or
                any(parse_output(answer) != (label, True) for answer in (chosen, rejected))):
            raise ValueError(f"Expected different three-hop answers with the same gold polarity: {target['id']}")
    elif chosen != label or rejected not in LABELS or rejected == label:
        raise ValueError(f"Expected a gold label and a different teacher label: {target['id']}")


def _teacher_errors(train, archive):
    index = {r["id"]: r for r in train}
    keys = defaultdict(list)
    for row in train:
        keys[(str(row["sentence_id"]), row["text"], row["aspect_term"], *span(row), row["gold_polarity"])].append(row)
    errors = {}
    for row in archive:
        if "rationale" in row:
            if row.get("domain", train[0]["domain"]) != train[0]["domain"] or row.get("split", "train") != "train":
                raise ValueError("Supply initial teacher outputs from the requested domain's train split")
            key = (str(row["sentence_id"]), row["text"], row["aspect_term"], *span(row), row["gold_polarity"])
            matches = keys.get(key, [])
            if len(matches) != 1:
                continue
            target, answer = matches[0], row["rationale"]
        else:
            target, answer = index.get(row["id"]), row["rejected"]
            if target is None or str(target["sentence_id"]) != str(row["source_sentence_id"]):
                raise ValueError(f"Unknown archived training target: {row['id']}")
        gold = target["gold_polarity"]
        wrong, complete = parse_output(answer)
        if not complete or wrong == gold or parse_output(target["completion"]) != (gold, True):
            continue
        if "wrong_polarity" in row and row["wrong_polarity"] != wrong:
            raise ValueError(f"Stored teacher label disagrees with its original answer: {target['id']}")
        ident = target["id"]
        if ident in errors and errors[ident]["rejected"] != wrong:
            raise ValueError(f"Conflicting initial teacher labels: {ident}")
        errors[ident] = dict(id=ident, prompt=prompt(target, "predict"), chosen=gold, rejected=wrong,
                             gold_polarity=gold, source=POLARITY, origin=row.get("rationale_source", row.get("source_type")))
    return errors


def build_pairs(train, reviewed, archive, balanced=True):
    index = {r["id"]: r for r in train}
    candidates = {}
    for r in reviewed:
        if "approved" in r and type(r["approved"]) is not bool:
            raise ValueError(f"Use a JSON boolean for approved: {r['id']}")
        if not r.get("approved", True):
            continue
        ident = r["id"]
        if ident not in index or ident in candidates:
            raise ValueError(f"Unknown or duplicate reviewed training target: {ident}")
        target = index[ident]
        if any(k in r and r[k] != target[k] for k in ("text", "aspect_term", "aspect_from", "aspect_to", "gold_polarity", "prompt")):
            raise ValueError(f"Reviewed row disagrees with source target: {ident}")
        pair = dict(id=ident, prompt=target["prompt"], chosen=r["chosen"], rejected=r["rejected"],
                    gold_polarity=target["gold_polarity"], source=EVIDENCE, origin=r.get("source"))
        validate_pair(pair, target)
        candidates[ident] = pair
    for ident, pair in _teacher_errors(train, archive).items():
        candidates.setdefault(ident, pair)
    groups = {label: [] for label in LABELS}
    for pair in candidates.values():
        groups[pair["gold_polarity"]].append(pair)
    limit = min(map(len, groups.values())) if balanced else None
    if not candidates or limit == 0:
        raise ValueError("No eligible preferences for this sampling scheme; use --unbalanced for a partial label set")
    selected = []
    for rows in groups.values():
        rows.sort(key=lambda p: (p["source"] != EVIDENCE, digest("balance:" + p["id"])))
        selected.extend(rows[:limit])
    return sorted(selected, key=lambda p: digest("pair_order:" + p["id"]))


def training_pairs(train, pairs, evidence_only, easy):
    index = {r["id"]: r for r in train}
    seen, selected = set(), []
    for pair in pairs:
        ident = pair["id"]
        if ident not in index or ident in seen:
            raise ValueError(f"Unknown or duplicate training target: {ident}")
        seen.add(ident)
        validate_pair(pair, index[ident])
        if evidence_only and pair["source"] != EVIDENCE:
            continue
        if easy:
            alternative = pair["rejected"]
            if pair["source"] == EVIDENCE:
                answer = pair["chosen"]
                match = final_label_match(answer)
                if match is None:
                    raise ValueError(f"Cannot replace the final label in {ident}")
                labels = [label for label in LABELS if label != pair["gold_polarity"]]
                alternate_label = labels[int(digest(ident), 16) % len(labels)]
                alternative = answer[:match.start(1)] + alternate_label + answer[match.end(1):]
            pair = dict(pair, easy_rejected=alternative)
        selected.append(pair)
    if not selected:
        raise ValueError("No training pairs matched the requested source")
    return selected
