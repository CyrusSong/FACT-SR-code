"""Build the Explain, Predict and Entail features for a causal student."""
from collections import defaultdict

import torch
from Train_model.sft_utils import build_entail_input, extract_hop12, mark_aspect_position, mask_sentiment_words

from .data import LABELS, RESPONSE, prompt


class CausalDataset:
    def __init__(self, rows, tokenizer, budget):
        self.sentence_groups = defaultdict(list)
        self.samples = []
        if not tokenizer.is_fast:
            raise ValueError("A fast tokenizer is required for character-aligned supervision")
        for index, row in enumerate(rows):
            aspect, label = row["aspect_term"], row["gold_polarity"]
            source = mark_aspect_position(row["text"], row["aspect_from"], row["aspect_to"])
            rationale = row["completion"]
            masked = mask_sentiment_words(extract_hop12(rationale))
            streams = (("exp", row["prompt"], rationale, source),
                       ("pred", prompt(row, "predict"), label, source),
                       ("entail", build_entail_input(aspect, masked) + RESPONSE, label, masked))
            sample = dict(polarity_id=LABELS.index(label), sample_idx=index,
                          aspect_token_ids=tokenizer.encode(aspect, add_special_tokens=False))
            for task, question, answer, evidence in streams:
                encoded = tokenizer(question, add_special_tokens=False, return_offsets_mapping=True)
                left = encoded.input_ids
                right = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
                if len(left) + len(right) > budget:
                    raise ValueError(f"{row['id']}/{task} exceeds the {budget}-token context")
                begin = question.index(evidence)
                end = begin + len(evidence)
                source_tokens = [int(a < end and b > begin) for a, b in encoded.offset_mapping]
                sample.update({
                    f"{task}_input_ids": left + right,
                    f"{task}_attention_mask": [1] * (len(left) + len(right)),
                    f"{task}_labels": [-100] * len(left) + right,
                    f"{task}_source_mask": [1] * len(left) + [0] * len(right),
                    f"{task}_grounding_mask": source_tokens + [0] * len(right),
                    f"{task}_response_mask": [0] * len(left) + [1] * len(right),
                })
            self.samples.append(sample)
            self.sentence_groups[row["text"].strip()].append(index)
        for group in self.sentence_groups.values():
            for i in group:
                self.samples[i]["same_sentence_indices"] = [j for j in group if i != j]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_features(features, pad_id):
    batch = {
        "polarity_ids": torch.tensor([f["polarity_id"] for f in features]),
        "sample_indices": torch.tensor([f["sample_idx"] for f in features]),
        "aspect_token_ids_list": [f["aspect_token_ids"] for f in features],
        "same_sentence_indices_list": [f["same_sentence_indices"] for f in features],
    }
    for task in ("exp", "pred", "entail"):
        width = max(len(f[f"{task}_input_ids"]) for f in features)
        for field, pad in (("input_ids", pad_id), ("labels", -100), ("attention_mask", 0),
                           ("source_mask", 0), ("grounding_mask", 0), ("response_mask", 0)):
            key = f"{task}_{field}"
            batch[key] = torch.tensor([f[key] + [pad] * (width - len(f[key])) for f in features])
    return batch
