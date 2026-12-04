"""
dataset module 
"""

import json
import random
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from sft_utils import (
    build_predict_input,
    build_explain_input,
    build_entail_input,
    extract_hop12,
    mask_sentiment_words,
    LABEL_TO_ID,
)

logger = logging.getLogger(__name__)


def _repair_inner_quotes(s: str) -> str:
    out = []
    i, n = 0, len(s)
    in_string = False
    escape_next = False
    while i < n:
        c = s[i]
        if escape_next:
            out.append(c)
            escape_next = False
            i += 1
            continue
        if c == "\\":
            out.append(c)
            escape_next = True
            i += 1
            continue
        if c == '"':
            if not in_string:
                in_string = True
                out.append(c)
                i += 1
                continue
            j = i + 1
            while j < n and s[j] in " \t":
                j += 1
            if j < n and s[j] in ",:}]\n\r":
                in_string = False
                out.append(c)
                i += 1
                continue
            out.append('\\"')
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def load_gt_jsonl(path: str) -> List[dict]:
    """Load Ground Truth"""
    records = []
    empty_cnt = repaired_cnt = dropped_cnt = 0
    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                empty_cnt += 1
                continue
            try:
                records.append(json.loads(line))
                continue
            except json.JSONDecodeError:
                pass
            try:
                records.append(json.loads(_repair_inner_quotes(line)))
                repaired_cnt += 1
                logger.warning(
                    f"[Data load] Auto-repaired un-escaped inner quotes "
                    f"on line {lineno}"
                )
            except json.JSONDecodeError as e:
                dropped_cnt += 1
                logger.error(
                    f"[Data load] Failed to parse line {lineno}, skipped: "
                    f"{e.msg} at col {e.colno}. Preview: {line[:120]!r}"
                )
    logger.info(
        f" Datasets {path}: read {len(records)} records "
        f"(empty {empty_cnt}, repaired {repaired_cnt}, dropped {dropped_cnt})"
    )
    return records


def _group_sentences(dataset: "SFTDataset") -> list:
    from collections import Counter
    sentence_groups: Dict[str, List[int]] = {}
    for idx, sample in enumerate(dataset.samples):
        key = sample["text"].strip()
        if key not in sentence_groups:
            sentence_groups[key] = []
        sentence_groups[key].append(idx)

    group_items = []
    for key, indices in sentence_groups.items():
        polarities = [dataset.samples[i]["gold_polarity"] for i in indices]
        majority = Counter(polarities).most_common(1)[0][0]
        group_items.append((key, indices, majority))
    return group_items


def _make_subset(parent: "SFTDataset", indices: List[int]) -> "SFTDataset":
    subset = SFTDataset.__new__(SFTDataset)
    subset.tokenizer = parent.tokenizer
    subset.max_input_length = parent.max_input_length
    subset.max_target_length = parent.max_target_length
    subset.samples = [dict(parent.samples[i]) for i in indices]

    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(indices)}
    for new_idx, sample in enumerate(subset.samples):
        old_peers = sample.get("same_sentence_indices", [])
        sample["same_sentence_indices"] = [
            old_to_new[j] for j in old_peers if j in old_to_new
        ]

    new_sentence_groups: Dict[str, List[int]] = {}
    for new_idx, sample in enumerate(subset.samples):
        key = sample["text"].strip()
        if key not in new_sentence_groups:
            new_sentence_groups[key] = []
        new_sentence_groups[key].append(new_idx)
    subset.sentence_groups = new_sentence_groups

    return subset


def stratified_split(dataset: "SFTDataset", val_ratio: float = 0.10,
                     seed: int = 42):
    import random as _random
    rng = _random.Random(seed)

    group_items = _group_sentences(dataset)

    polarity_buckets: Dict[str, list] = {}
    for item in group_items:
        pol = item[2]
        if pol not in polarity_buckets:
            polarity_buckets[pol] = []
        polarity_buckets[pol].append(item)

    val_indices = []
    train_indices = []

    for pol, items in polarity_buckets.items():
        rng.shuffle(items)
        n_val = max(1, int(len(items) * val_ratio))
        for item in items[:n_val]:
            val_indices.extend(item[1])
        for item in items[n_val:]:
            train_indices.extend(item[1])

    train_ds = _make_subset(dataset, train_indices)
    val_ds = _make_subset(dataset, val_indices)

    train_pol = {}
    for s in train_ds.samples:
        p = s["gold_polarity"]
        train_pol[p] = train_pol.get(p, 0) + 1
    val_pol = {}
    for s in val_ds.samples:
        p = s["gold_polarity"]
        val_pol[p] = val_pol.get(p, 0) + 1

    logger.info(
        f"[Split] total={len(dataset)} -> "
        f"train={len(train_ds)} {train_pol} | "
        f"val={len(val_ds)} {val_pol}"
    )

    return train_ds, val_ds


def stratified_kfold(dataset: "SFTDataset", n_folds: int = 5,
                     seed: int = 42) -> List:
    import random as _random
    rng = _random.Random(seed)

    group_items = _group_sentences(dataset)

    polarity_buckets: Dict[str, list] = {}
    for item in group_items:
        pol = item[2]
        if pol not in polarity_buckets:
            polarity_buckets[pol] = []
        polarity_buckets[pol].append(item)

    group_fold_assignment = {}
    for pol, items in polarity_buckets.items():
        rng.shuffle(items)
        for i, item in enumerate(items):
            group_fold_assignment[item[0]] = i % n_folds

    folds = []
    for fold_id in range(n_folds):
        val_indices = []
        train_indices = []
        for item in group_items:
            if group_fold_assignment[item[0]] == fold_id:
                val_indices.extend(item[1])
            else:
                train_indices.extend(item[1])

        train_ds = _make_subset(dataset, train_indices)
        val_ds = _make_subset(dataset, val_indices)

        train_pol = {}
        for s in train_ds.samples:
            p = s["gold_polarity"]
            train_pol[p] = train_pol.get(p, 0) + 1
        val_pol = {}
        for s in val_ds.samples:
            p = s["gold_polarity"]
            val_pol[p] = val_pol.get(p, 0) + 1

        logger.info(
            f"[Fold {fold_id+1}/{n_folds}] "
            f"train={len(train_ds)} {train_pol} | "
            f"val={len(val_ds)} {val_pol}"
        )
        folds.append((train_ds, val_ds))

    return folds


stratified_kfold_split = stratified_kfold


class SFTDataset(Dataset):
    """dataset"""

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_input_length: int = 256,
        max_target_length: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

        raw_records = load_gt_jsonl(data_path)

        self.samples = []
        skipped = 0
        sentence_aspects: Dict[str, List[int]] = {}

        for idx, rec in enumerate(raw_records):
            text = rec.get("text", "")
            aspect = rec.get("aspect_term", "")
            aspect_from = rec.get("aspect_from", rec.get("aspect_form"))
            aspect_to = rec.get("aspect_to")
            polarity = rec.get("gold_polarity", "")
            rationale = rec.get("rationale", "")
            hops = rec.get("hops", {})

            if not all([text, aspect, polarity, rationale]):
                skipped += 1
                continue
            if polarity not in LABEL_TO_ID:
                skipped += 1
                continue

            exp_input_text = build_explain_input(text, aspect, aspect_from, aspect_to)
            exp_target_text = rationale.strip()

            pred_input_text = build_predict_input(text, aspect, aspect_from, aspect_to)
            pred_target_text = polarity

            hop1 = hops.get("hop1", "")
            hop2 = hops.get("hop2", "")
            if not (hop1 and hop2):
                hop12 = extract_hop12(rationale)
            else:
                hop12 = f"{hop1} {hop2}"

            masked_hop12 = mask_sentiment_words(hop12)
            entail_input_text = build_entail_input(aspect, masked_hop12)
            entail_target_text = polarity

            sample = {
                "exp_input_text": exp_input_text,
                "exp_target_text": exp_target_text,
                "pred_input_text": pred_input_text,
                "pred_target_text": pred_target_text,
                "entail_input_text": entail_input_text,
                "entail_target_text": entail_target_text,
                "gold_polarity": polarity,
                "polarity_id": LABEL_TO_ID[polarity],
                "aspect_term": aspect,
                "aspect_from": aspect_from,
                "aspect_to": aspect_to,
                "text": text,
                "input_text": exp_input_text,
                "target_text": exp_target_text,
            }
            self.samples.append(sample)

            sent_key = text.strip()
            if sent_key not in sentence_aspects:
                sentence_aspects[sent_key] = []
            sentence_aspects[sent_key].append(len(self.samples) - 1)

        self.sentence_groups = sentence_aspects

        for sent_key, indices in sentence_aspects.items():
            if len(indices) > 1:
                for i in indices:
                    self.samples[i]["same_sentence_indices"] = [
                        j for j in indices if j != i
                    ]
            else:
                for i in indices:
                    self.samples[i]["same_sentence_indices"] = []

        if skipped > 0:
            logger.warning(f" Skipped {skipped} incomplete samples")
        logger.info(f" Valid samples: {len(self.samples)}")

        multi_count = sum(1 for s in self.samples if s["same_sentence_indices"])
        logger.info(
            f" Samples with same-sentence multi-aspect peers: {multi_count}"
        )

        pol_dist = {}
        for s in self.samples:
            pol = s["gold_polarity"]
            pol_dist[pol] = pol_dist.get(pol, 0) + 1
        logger.info(f" Polarity distribution: {pol_dist}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        exp_enc = self.tokenizer(
            sample["exp_input_text"],
            max_length=self.max_input_length,
            padding=False, truncation=True, return_tensors=None,
        )
        exp_labels = self.tokenizer(
            sample["exp_target_text"],
            max_length=self.max_target_length,
            padding=False, truncation=True, return_tensors=None,
        )

        pred_enc = self.tokenizer(
            sample["pred_input_text"],
            max_length=self.max_input_length,
            padding=False, truncation=True, return_tensors=None,
        )
        pred_labels = self.tokenizer(
            sample["pred_target_text"],
            max_length=16,
            padding=False, truncation=True, return_tensors=None,
        )

        entail_enc = self.tokenizer(
            sample["entail_input_text"],
            max_length=self.max_input_length,
            padding=False, truncation=True, return_tensors=None,
        )
        entail_labels = self.tokenizer(
            sample["entail_target_text"],
            max_length=16,
            padding=False, truncation=True, return_tensors=None,
        )

        aspect_token_ids = self.tokenizer(
            sample["aspect_term"],
            add_special_tokens=False, return_tensors=None,
        )["input_ids"]

        return {
            "exp_input_ids": exp_enc["input_ids"],
            "exp_attention_mask": exp_enc["attention_mask"],
            "exp_labels": exp_labels["input_ids"],
            "pred_input_ids": pred_enc["input_ids"],
            "pred_attention_mask": pred_enc["attention_mask"],
            "pred_labels": pred_labels["input_ids"],
            "entail_input_ids": entail_enc["input_ids"],
            "entail_attention_mask": entail_enc["attention_mask"],
            "entail_labels": entail_labels["input_ids"],
            "polarity_id": sample["polarity_id"],
            "aspect_token_ids": aspect_token_ids,
            "same_sentence_indices": sample.get("same_sentence_indices", []),
            "sample_idx": idx,
        }


@dataclass
class SFTDataCollator:
    tokenizer: PreTrainedTokenizerBase
    label_pad_token_id: int = -100

    def __call__(self, features: List[dict]) -> Dict[str, torch.Tensor]:
        batch = {}

        batch["exp_input_ids"] = self._pad(
            [f["exp_input_ids"] for f in features], self.tokenizer.pad_token_id)
        batch["exp_attention_mask"] = self._pad(
            [f["exp_attention_mask"] for f in features], 0)
        batch["exp_labels"] = self._pad(
            [f["exp_labels"] for f in features], self.label_pad_token_id)

        batch["pred_input_ids"] = self._pad(
            [f["pred_input_ids"] for f in features], self.tokenizer.pad_token_id)
        batch["pred_attention_mask"] = self._pad(
            [f["pred_attention_mask"] for f in features], 0)
        batch["pred_labels"] = self._pad(
            [f["pred_labels"] for f in features], self.label_pad_token_id)

        batch["entail_input_ids"] = self._pad(
            [f["entail_input_ids"] for f in features], self.tokenizer.pad_token_id)
        batch["entail_attention_mask"] = self._pad(
            [f["entail_attention_mask"] for f in features], 0)
        batch["entail_labels"] = self._pad(
            [f["entail_labels"] for f in features], self.label_pad_token_id)

        batch["polarity_ids"] = torch.tensor(
            [f["polarity_id"] for f in features], dtype=torch.long)
        batch["aspect_token_ids_list"] = [f["aspect_token_ids"] for f in features]
        batch["same_sentence_indices_list"] = [
            f["same_sentence_indices"] for f in features]
        batch["sample_indices"] = torch.tensor(
            [f["sample_idx"] for f in features], dtype=torch.long)

        return batch

    @staticmethod
    def _pad(id_lists: List[List[int]], pad_value: int) -> torch.Tensor:
        max_len = max(len(ids) for ids in id_lists)
        padded = [ids + [pad_value] * (max_len - len(ids)) for ids in id_lists]
        return torch.tensor(padded, dtype=torch.long)
