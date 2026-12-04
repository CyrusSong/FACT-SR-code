"""
evaluation module
"""

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from sft_utils import build_explain_input, build_predict_input, extract_polarity_from_hop3, split_rationale_hops

logger = logging.getLogger(__name__)
POLARITY_LABELS = ("positive", "negative", "neutral")


def parse_polarity_from_generation(text: str) -> Optional[str]:
    text_lower = text.lower()
    pattern = r"sentiment polarity towards .+? is (positive|negative|neutral)"
    matches = re.findall(pattern, text_lower)
    if matches:
        return matches[-1]

    _, _, hop3 = split_rationale_hops(text)
    if hop3:
        pol = extract_polarity_from_hop3(hop3)
        if pol:
            return pol

    for sent in reversed(text.split(".")):
        for pol in ["positive", "negative", "neutral"]:
            if pol in sent.lower():
                return pol
    return None


def is_polarity_only_generation(text: str) -> bool:
    """True when Explain answered with only a sentiment label."""
    normalized = text.strip().lower()
    normalized = re.sub(r"^[\s\"'`]+|[\s\"'`.,;:!?]+$", "", normalized)
    return normalized in POLARITY_LABELS


def build_retry_explain_input(input_text: str) -> str:
    """Add a stricter instruction only when Explain collapses to a label."""
    return (
        f"{input_text} Answer with a complete explanation, not only the label. "
        "Mention the target aspect, cite the opinion evidence, and end with "
        "the final sentiment polarity."
    )


def build_template_rationale(
    text: str,
    aspect: str,
    predicted_polarity: Optional[str],
    raw_output: str,
) -> str:
    """Last-resort saved rationale when retry still emits only a label."""
    if predicted_polarity in POLARITY_LABELS:
        final_sentence = (
            f'Therefore, the sentiment polarity towards "{aspect}" is '
            f"{predicted_polarity}."
        )
    else:
        final_sentence = (
            f'Therefore, the sentiment polarity towards "{aspect}" could not '
            "be parsed reliably."
        )

    return (
        f'The mentioned aspect towards "{aspect}" is the target being evaluated '
        f'in the sentence "{text}". The model did not generate a full rationale '
        f'and its raw output was "{raw_output}". {final_sentence}'
    )


def safe_generate(model: PreTrainedModel, **kwargs):
    """Call generate, falling back if the installed transformers lacks a kwarg."""
    try:
        return model.generate(**kwargs)
    except (TypeError, ValueError) as exc:
        if "min_new_tokens" not in kwargs:
            raise
        logger.warning(
            "Eval: generate rejected min_new_tokens; retrying without it: %s",
            exc,
        )
        kwargs.pop("min_new_tokens", None)
        return model.generate(**kwargs)


def explain_generate_kwargs(
    max_new_tokens: int,
    num_beams: int,
    retry: bool = False,
) -> Dict:
    """Generation settings for Explain; retry discourages one-token labels."""
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "num_beams": num_beams,
        "early_stopping": True,
        "no_repeat_ngram_size": 3,
    }
    if retry:
        kwargs["length_penalty"] = 1.4
        min_new_tokens = min(48, max(max_new_tokens - 1, 0))
        if min_new_tokens > 0:
            kwargs["min_new_tokens"] = min_new_tokens
    return kwargs


def repair_polarity_only_rationales(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    input_texts: List[str],
    raw_generated_texts: List[str],
    final_preds: List[Optional[str]],
    texts: List[str],
    aspects: List[str],
    max_input_length: int,
    max_new_tokens: int,
    num_beams: int,
    device,
):
    """Repair only saved rationale text after final predictions are fixed."""
    repaired_texts = list(raw_generated_texts)
    rationale_sources = ["model"] * len(raw_generated_texts)
    retry_indices = [
        idx for idx, text in enumerate(raw_generated_texts)
        if is_polarity_only_generation(text)
    ]
    template_fallbacks = 0

    if retry_indices:
        retry_inputs = tokenizer(
            [build_retry_explain_input(input_texts[idx]) for idx in retry_indices],
            max_length=max_input_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        retry_generated_ids = safe_generate(
            model,
            input_ids=retry_inputs["input_ids"],
            attention_mask=retry_inputs["attention_mask"],
            **explain_generate_kwargs(max_new_tokens, num_beams, retry=True),
        )
        retry_texts = tokenizer.batch_decode(
            retry_generated_ids, skip_special_tokens=True
        )
        for local_idx, retry_text in zip(retry_indices, retry_texts):
            retry_pred = parse_polarity_from_generation(retry_text)
            if (
                not is_polarity_only_generation(retry_text)
                and retry_pred == final_preds[local_idx]
            ):
                repaired_texts[local_idx] = retry_text
                rationale_sources[local_idx] = "retry"

    for idx in retry_indices:
        if is_polarity_only_generation(repaired_texts[idx]):
            repaired_texts[idx] = build_template_rationale(
                text=texts[idx],
                aspect=aspects[idx],
                predicted_polarity=final_preds[idx],
                raw_output=raw_generated_texts[idx],
            )
            rationale_sources[idx] = "template_fallback"
            template_fallbacks += 1

    return repaired_texts, rationale_sources, retry_indices, template_fallbacks


def parse_polarity_from_predict_generation(text: str) -> Optional[str]:
    text_lower = text.lower().strip()

    for pol in ["positive", "negative", "neutral"]:
        if text_lower == pol:
            return pol

    for pol in ["positive", "negative", "neutral"]:
        if re.search(rf"\b{pol}\b", text_lower):
            return pol

    return None


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _round_or_none(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def compute_classification_metrics(preds, golds):
    """Compute classification metrics"""
    total = len(golds)
    if total == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "parse_rate": 0.0, "per_class": {}}

    correct = sum(1 for p, g in zip(preds, golds) if p == g)
    accuracy = correct / total
    unparseable = sum(1 for p in preds if p is None)
    parse_rate = 1 - unparseable / total

    classes = ["positive", "negative", "neutral"]
    per_class = {}
    f1_scores = []

    for cls in classes:
        tp = sum(1 for p, g in zip(preds, golds) if p == cls and g == cls)
        fp = sum(1 for p, g in zip(preds, golds) if p == cls and g != cls)
        fn = sum(1 for p, g in zip(preds, golds) if p != cls and g == cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores)
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "parse_rate": round(parse_rate, 4),
        "per_class": per_class,
    }


def compute_hallucination_metrics(results: List[Dict]) -> Dict:
    """
    metrics
    """
    # SHR
    neutral = [r for r in results if r["gold_polarity"] == "neutral"]
    shr_count = sum(
        1 for r in neutral
        if r["pred_polarity"] in ("positive", "negative")
    )

    # MAPA
    groups = defaultdict(list)
    for r in results:
        groups[r["text"]].append(r)
    mapa_total = 0
    mapa_correct = 0
    mapa_sentence_n = 0
    for items in groups.values():
        if len(items) < 2:
            continue
        if len({it["gold_polarity"] for it in items}) < 2:
            continue
        mapa_sentence_n += 1
        for item in items:
            mapa_total += 1
            if item["pred_polarity"] == item["gold_polarity"]:
                mapa_correct += 1

    return {
        "shr": _round_or_none(_safe_div(shr_count, len(neutral))),
        "shr_n": len(neutral),
        "shr_count": shr_count,
        "mapa": _round_or_none(_safe_div(mapa_correct, mapa_total)),
        "mapa_n": mapa_total,
        "mapa_correct": mapa_correct,
        "mapa_sentence_n": mapa_sentence_n,
    }


@torch.no_grad()
def generate_aspect_batch(model, tokenizer, texts, aspects, froms, tos,
                          max_input_length=256, max_new_tokens=256, num_beams=4):
    """Decode Explain and Predict, then repair only label-only rationale text."""
    device = next(model.parameters()).device
    rows = list(zip(texts, aspects, froms, tos, strict=True))
    explain = [build_explain_input(*row) for row in rows]
    predict = [build_predict_input(*row) for row in rows]
    def decode(prompts, options):
        inputs = tokenizer(prompts, max_length=max_input_length, padding=True,
                           truncation=True, return_tensors="pt").to(device)
        ids = safe_generate(model, input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, **options)
        return tokenizer.batch_decode(ids, skip_special_tokens=True)

    raw = decode(explain, explain_generate_kwargs(max_new_tokens, num_beams))
    predicted = decode(predict, {"max_new_tokens": 8, "num_beams": num_beams,
                                 "early_stopping": True, "no_repeat_ngram_size": 3})
    explain_labels = [parse_polarity_from_generation(text) for text in raw]
    predict_labels = [parse_polarity_from_predict_generation(text) for text in predicted]
    labels = [e or p for e, p in zip(explain_labels, predict_labels)]
    rationales, sources, _, _ = repair_polarity_only_rationales(
        model, tokenizer, explain, raw, labels, texts, aspects, max_input_length,
        max_new_tokens, num_beams, device,
    )
    return [
        {"input": text, "aspect": aspect, "aspect_from": start, "aspect_to": end,
         "rationale": rationale, "raw_rationale": raw_text, "rationale_source": source,
         "predicted_polarity": label, "raw_predict": predict_text}
        for (text, aspect, start, end), rationale, raw_text, source, label, predict_text
        in zip(rows, rationales, raw, sources, labels, predicted)
    ]


@torch.no_grad()
def evaluate_generation(model, tokenizer, eval_dataset, max_new_tokens=256,
                        num_beams=4, batch_size=16, save_path=None):
    model.eval()
    all_results = []
    total_samples = len(eval_dataset)
    polarity_only_raw_outputs = rationale_retries = rationale_template_fallbacks = 0
    for start in tqdm(range(0, total_samples, batch_size), desc="Evaluating", leave=False):
        rows = eval_dataset.samples[start:start + batch_size]
        decoded = generate_aspect_batch(
            model, tokenizer, [r["text"] for r in rows], [r["aspect_term"] for r in rows],
            [r.get("aspect_from") for r in rows], [r.get("aspect_to") for r in rows],
            eval_dataset.max_input_length, max_new_tokens, num_beams,
        )
        for row, item in zip(rows, decoded):
            label = item["predicted_polarity"]
            retried = is_polarity_only_generation(item["raw_rationale"])
            polarity_only_raw_outputs += retried
            rationale_retries += retried
            rationale_template_fallbacks += item["rationale_source"] == "template_fallback"
            all_results.append({
                "text": row["text"], "aspect_term": row["aspect_term"],
                "aspect_from": row.get("aspect_from"), "aspect_to": row.get("aspect_to"),
                "gold_polarity": row["gold_polarity"], "pred_polarity": label,
                "is_correct": label == row["gold_polarity"],
                "generated_rationale": item["rationale"], "gt_rationale": row["target_text"],
                "raw_rationale": item["raw_rationale"], "raw_predict": item["raw_predict"],
                "rationale_source": item["rationale_source"],
            })

    cls_metrics = compute_classification_metrics(
        [r["pred_polarity"] for r in all_results],
        [r["gold_polarity"] for r in all_results],
    )

    rationale_metrics = {
        "polarity_only_raw_outputs": polarity_only_raw_outputs,
        "retries": rationale_retries,
        "template_fallbacks": rationale_template_fallbacks,
        "template_fallback_rate": round(
            _safe_div(rationale_template_fallbacks, total_samples), 4
        ),
        "model_or_retry_complete": total_samples - rationale_template_fallbacks,
        "model_or_retry_complete_rate": round(
            _safe_div(total_samples - rationale_template_fallbacks, total_samples),
            4,
        ),
    }

    hallucination_metrics = compute_hallucination_metrics(all_results)

    metrics = {
        "accuracy": cls_metrics["accuracy"],
        "macro_f1": cls_metrics["macro_f1"],
        "parse_rate": cls_metrics["parse_rate"],
        "per_class": cls_metrics["per_class"],
        "rationale_generation": rationale_metrics,
        "hallucination": hallucination_metrics,
    }

    logger.info(
        f" Eval: Acc={cls_metrics['accuracy']:.4f} | "
        f" F1={cls_metrics['macro_f1']:.4f} | "
    )

    logger.info(
        "Hallucination: "
        f"SHR={hallucination_metrics['shr']} | "
        f"MAPA={hallucination_metrics['mapa']}"
    )

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            for r in all_results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info(
            f"  Saved detailed results to {save_path} "
            f"({len(all_results)} samples)"
        )

    return metrics
