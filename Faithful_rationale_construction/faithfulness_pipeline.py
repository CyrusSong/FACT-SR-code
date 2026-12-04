"""
Stage 1: faithful Ground Truth data construction.
workflow:
1. Load the initial data produced by TH-RE; split it by label consistency into two groups.
2. Aspect-conditioned rationale sufficiency check : Mask the sentiment polarity in Hop-3 and feed Hop-1+Hop-2 to the LLM to infer the polarity.
3. Four-way classification based on the check result:
   label correct + sufficient   -> high-quality sample (Type A)
   label correct + insufficient -> hallucinated rationale (Type B)
   label wrong   + sufficient   -> label wrong but rationale correct (Type C)
   label wrong   + insufficient -> both wrong (Type D)
4. rewrite the rationale and then re-verify.
"""

import os
import re
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict, field
from enum import Enum

from teacher_client import make_teacher_client
from openai import RateLimitError, APIError, APITimeoutError
from prompt_builder import (
    build_prompt, parse_polarity_from_rationale,
    PromptMode, SYSTEM_PROMPT, TH_RA_TEMPLATE, TH_RE_FEW_SHOT_EXAMPLES,
    build_few_shot_block,
    mark_aspect_position,
)

# Log
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def _item_unique_key(item: dict) -> str:
    sid = item.get("sentence_id", "")
    asp = item.get("aspect_term", "")
    afrom = item.get("aspect_from", None)
    ato = item.get("aspect_to", None)
    if afrom is not None and ato is not None:
        return f"{sid}_{asp}_{afrom}_{ato}"
    return f"{sid}_{asp}"


class SampleType(Enum):
    """Four-way classification."""
    TYPE_A = "type_a"  # label correct + rationale faithful
    TYPE_B = "type_b"  # label correct + rationale hallucinated
    TYPE_C = "type_c"  # label wrong   + rationale correct
    TYPE_D = "type_d"  # label wrong   + rationale hallucinated


#  three-hop parsing
def parse_three_hops(rationale: str) -> Dict[str, str]:
    """
    Parse the three hops from a TH-RE-style rationale.
    Returns:
        {
            "hop1": "The mentioned aspect ...",
            "hop2": "The underlying opinion ...",
            "hop3": "Therefore, the sentiment polarity ...",
            "full_rationale": original full text
        }
    """
    result = {"hop1": "", "hop2": "", "hop3": "", "full_rationale": rationale}

    text = rationale.replace("\r\n", "\n").replace("\r", "\n")

    # Hop-1: "The mentioned aspect towards ..."
    hop1_pattern = r'(?i)(The mentioned aspect towards .+?)(?=The underlying opinion towards)'
    # Hop-2: "The underlying opinion towards ..."
    hop2_pattern = r'(?i)(The underlying opinion towards .+?)(?=Therefore,?\s*the sentiment polarity towards)'
    # Hop-3: "Therefore, the sentiment polarity towards ..."
    hop3_pattern = r'(?i)(Therefore,?\s*the sentiment polarity towards .+)'

    m1 = re.search(hop1_pattern, text, re.DOTALL)
    m2 = re.search(hop2_pattern, text, re.DOTALL)
    m3 = re.search(hop3_pattern, text, re.DOTALL)

    if m1:
        result["hop1"] = m1.group(1).strip()
    if m2:
        result["hop2"] = m2.group(1).strip()
    if m3:
        result["hop3"] = m3.group(1).strip()

    return result


def mask_hop3_polarity(hop3: str) -> str:
    """
    Replace the sentiment polarity word in Hop-3 with [MASK].
    """
    # Replace the polarity word inside "is positive/negative/neutral"
    masked = re.sub(
        r'(?i)\b(is\s+)(positive|negative|neutral)\b',
        r'\1[MASK]',
        hop3
    )
    return masked


def build_masked_rationale(hops: Dict[str, str]) -> str:
    masked_hop3 = mask_hop3_polarity(hops["hop3"])
    parts = []
    if hops["hop1"]:
        parts.append(hops["hop1"])
    if hops["hop2"]:
        parts.append(hops["hop2"])
    if masked_hop3:
        parts.append(masked_hop3)
    return "\n".join(parts)


#  Sufficiency-check

SUFFICIENCY_SYSTEM_PROMPT = (
    "You are an expert in aspect-based sentiment analysis. "
    "You will be given a sentence, an aspect term, and a partial reasoning chain "
    "where the final sentiment polarity has been masked as [MASK]. "
    "Based ONLY on the information provided in the reasoning chain "
    "(the mentioned aspect and the underlying opinion), "
    "determine what the masked sentiment polarity should be. "
    "When the sentence contains the marker [TARGET]...[/TARGET], it indicates the "
    "exact occurrence of the aspect term you must reason about (used to disambiguate "
    "the same aspect appearing multiple times in one sentence). "
    "You MUST respond with ONLY one word: positive, negative, or neutral. "
    "Do not provide any explanation."
)

SUFFICIENCY_USER_TEMPLATE = """\
Sentence: "{text}"
Aspect: "{aspect}"

Reasoning chain (with masked polarity):
{masked_rationale}

Based on the reasoning above, the masked sentiment polarity [MASK] should be:"""


def build_sufficiency_prompt(
    text: str,
    aspect: str,
    masked_rationale: str,
    asp_from: Optional[int] = None,
    asp_to: Optional[int] = None,
) -> list:
    marked_text = mark_aspect_position(text, asp_from, asp_to)
    user_content = SUFFICIENCY_USER_TEMPLATE.format(
        text=marked_text,
        aspect=aspect,
        masked_rationale=masked_rationale,
    )
    return [
        {"role": "system", "content": SUFFICIENCY_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]


def parse_sufficiency_response(response: str) -> Optional[str]:
    """Parse the polarity from the LLM's sufficiency-check response."""
    response_lower = response.strip().lower()
    # Direct word match
    for pol in ["positive", "negative", "neutral"]:
        if pol in response_lower:
            return pol
    return None


class FaithfulnessPipeline:
    """
    Faithfulness-aware Ground Truth data construction pipeline.
    Steps:
    1. load_initial_data()         
    2. split_by_label_consistency()
    3. run_sufficiency_detection() 
    4. classify_samples()          
    5. run_correction()            
    6. save_results()             
    """

    def __init__(
        self,
        model_name: str = "deepseek-chat",
        api_key: Optional[str] = None,
        base_url: Optional[str] = "https://api.deepseek.com/v1",
        output_dir: str = "./output/faithfulness",
        max_tokens: int = 64,
        temperature: float = 0.0,
        request_interval: float = 1.0,
        max_retries: int = 5,
        correction_max_tokens: int = 512,
        correction_n_shots: int = None,
        max_repair_attempts: int = 1,
        data_dir="./Raw_data",
    ):
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.request_interval = request_interval
        self.max_retries = max_retries
        self.correction_max_tokens = correction_max_tokens
        self.correction_n_shots = correction_n_shots
        if max_repair_attempts != 1:
            raise ValueError("The implemented protocol makes one repair attempt per sample.")

        self.data_dir = data_dir
        self.client = make_teacher_client(api_key, base_url)

        self.stats = {
            "total": 0,
            "label_correct": 0,
            "label_wrong": 0,
            "type_a": 0,
            "type_b": 0,
            "type_c": 0,
            "type_d": 0,
            "sufficiency_api_calls": 0,
            "correction_api_calls": 0,
        }

    def _is_reasoner_model(self) -> bool:
        return "reasoner" in self.model_name.lower()

    def _call_api(self, messages: list, max_tokens: int = None) -> Tuple[str, int]:
        if self.client is None:
            raise RuntimeError("A live teacher client is required for generation.")

        api_kwargs = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if not self._is_reasoner_model():
            api_kwargs["temperature"] = self.temperature

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(**api_kwargs)
                content = response.choices[0].message.content or ""
                reasoning = getattr(
                    response.choices[0].message, "reasoning_content", None
                )
                if self._is_reasoner_model() and reasoning and len(content.strip()) < 50:
                    logger.info(
                        f"[Reasoner fallback] content={len(content.strip())} chars, "
                        f"using reasoning_content ({len(reasoning)} chars)"
                    )
                    content = reasoning
                tokens = response.usage.total_tokens if response.usage else 0
                return content.strip(), tokens

            except RateLimitError as e:
                wait = (2 ** attempt) * 10
                logger.warning(f"[RateLimit] retry {attempt+1}/{self.max_retries}, waiting {wait}s")
                time.sleep(wait)
            except (APIError, APITimeoutError) as e:
                wait = (2 ** attempt) * 5
                logger.warning(f"[APIError] retry {attempt+1}/{self.max_retries}, waiting {wait}s")
                time.sleep(wait)
            except Exception as e:
                logger.error(f"[Unknown error] {e}")
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(5)

        raise RuntimeError(f"API call failed after {self.max_retries} retries")

    #  load initial data

    def load_initial_data(self, jsonl_path: str) -> List[dict]:
        """Load JSONL data produced by the TH-RE stage."""
        data = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        logger.info(f"[Load] read {len(data)} samples: {jsonl_path}")
        self.stats["total"] = len(data)
        return data

    #  split by label consistency


    def split_by_label_consistency(
        self, data: List[dict]
    ) -> Tuple[List[dict], List[dict]]:

        label_correct = []
        label_wrong = []

        for item in data:
            if item.get("is_correct") is True:
                label_correct.append(item)
            else:
                label_wrong.append(item)

        self.stats["label_correct"] = len(label_correct)
        self.stats["label_wrong"] = len(label_wrong)

        logger.info(
            f"[Split] label correct: {len(label_correct)} | "
            f"label wrong / unparseable: {len(label_wrong)}"
        )
        return label_correct, label_wrong


    def detect_sufficiency_single(self, item: dict) -> dict:
        rationale = item.get("rationale", "")
        text = item["text"]
        aspect = item["aspect_term"]
        gold = item["gold_polarity"]
        asp_from = item.get("aspect_from")
        asp_to = item.get("aspect_to")

        # Parse the three hops
        hops = parse_three_hops(rationale)
        hop_parse_success = bool(hops["hop1"] and hops["hop2"] and hops["hop3"])

        if not hop_parse_success:
            item["hops"] = hops
            item["masked_rationale"] = ""
            item["sufficiency_pred"] = None
            item["sufficiency_match_gold"] = False
            item["hop_parse_success"] = False
            logger.debug(
                f"[Parse failed] id={item.get('sentence_id')}, "
                f"aspect={aspect} (from={asp_from}, to={asp_to}): "
                f"incomplete three-hop structure"
            )
            return item

        # Mask the polarity in Hop-3
        masked_rationale = build_masked_rationale(hops)

        messages = build_sufficiency_prompt(
            text, aspect, masked_rationale,
            asp_from=asp_from, asp_to=asp_to,
        )

        response, tokens = self._call_api(messages, max_tokens=self.max_tokens)
        self.stats["sufficiency_api_calls"] += 1

        sufficiency_pred = parse_sufficiency_response(response)
        sufficiency_match_gold = (sufficiency_pred == gold)

        item["hops"] = hops
        item["masked_rationale"] = masked_rationale
        item["sufficiency_pred"] = sufficiency_pred
        item["sufficiency_match_gold"] = sufficiency_match_gold
        item["hop_parse_success"] = hop_parse_success
        item["sufficiency_raw_response"] = response

        return item

    def run_sufficiency_detection(
        self,
        data: List[dict],
        group_name: str = "",
        checkpoint_path: Optional[str] = None,
    ) -> List[dict]:
        completed = {}
        if checkpoint_path and Path(checkpoint_path).exists():
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        item = json.loads(line)
                        key = _item_unique_key(item)
                        completed[key] = item
            logger.info(f" {group_name}: loaded {len(completed)} samples")

        results = []
        ckpt_file = open(checkpoint_path, "a", encoding="utf-8") if checkpoint_path else None

        try:
            for i, item in enumerate(data):
                key = _item_unique_key(item)

                if key in completed:
                    results.append(completed[key])
                    continue

                item = self.detect_sufficiency_single(item)
                results.append(item)

                if ckpt_file:
                    ckpt_file.write(json.dumps(item, ensure_ascii=False) + "\n")
                    ckpt_file.flush()

                if (i + 1) % 50 == 0 or i == 0:
                    done = i + 1
                    match_count = sum(
                        1 for r in results if r.get("sufficiency_match_gold") is True
                    )
                    logger.info(
                        f"  [{group_name}] progress: {done}/{len(data)} | "
                        f"sufficient: {match_count}/{len(results)}"
                    )

                time.sleep(self.request_interval)

        finally:
            if ckpt_file:
                ckpt_file.close()

        # Summary
        match_count = sum(1 for r in results if r.get("sufficiency_match_gold") is True)
        fail_count = sum(1 for r in results if r.get("sufficiency_match_gold") is False)
        parse_fail = sum(1 for r in results if r.get("hop_parse_success") is False)
        logger.info(
            f"[Sufficiency check done] {group_name}: "
            f"total {len(results)} | passed {match_count} | "
            f"failed {fail_count} | parse failed {parse_fail}"
        )
        return results

    #  four-way classification

    def classify_samples(
        self,
        label_correct_detected: List[dict],
        label_wrong_detected: List[dict],
    ) -> Dict[str, List[dict]]:
        """
        Four-way classification based on label consistency + sufficiency result.
        """
        classified = {
            "type_a": [],
            "type_b": [],
            "type_c": [],
            "type_d": [],
        }

        # Label-correct group
        for item in label_correct_detected:
            if item.get("sufficiency_match_gold") is True:
                item["sample_type"] = SampleType.TYPE_A.value
                classified["type_a"].append(item)
            else:
                item["sample_type"] = SampleType.TYPE_B.value
                classified["type_b"].append(item)

        # Label-wrong group
        for item in label_wrong_detected:
            if item.get("sufficiency_match_gold") is True:
                item["sample_type"] = SampleType.TYPE_C.value
                classified["type_c"].append(item)
            else:
                item["sample_type"] = SampleType.TYPE_D.value
                classified["type_d"].append(item)

        # Update statistics
        for t in ["type_a", "type_b", "type_c", "type_d"]:
            self.stats[t] = len(classified[t])

        logger.info(
            f"  Four-way classification result\n"
            f"  Type A (high quality):                  {self.stats['type_a']}\n"
            f"  Type B (hallucinated rationale):        {self.stats['type_b']}\n"
            f"  Type C (label wrong, rationale correct):{self.stats['type_c']}\n"
            f"  Type D (everything wrong):              {self.stats['type_d']}\n"
        )
        return classified

    #  TH-RA reconstruction + re-check

    def _generate_thra_rationale(self, item: dict) -> Tuple[str, str, int]:
        """
        Generate a new rationale for a sample in TH-RA mode.
        Returns: (new_rationale, new_pred_polarity, tokens_used)
        """
        messages = build_prompt(
            text=item["text"],
            aspect=item["aspect_term"],
            mode=PromptMode.TH_RA,
            polarity=item["gold_polarity"],
            n_shots=self.correction_n_shots,
            data_dir=self.data_dir,
            asp_from=item.get("aspect_from"),
            asp_to=item.get("aspect_to"),
        )

        response, tokens = self._call_api(
            messages, max_tokens=self.correction_max_tokens
        )
        self.stats["correction_api_calls"] += 1

        new_pred = parse_polarity_from_rationale(response)
        return response, new_pred, tokens

    def correct_type_b(
        self,
        type_b_samples: List[dict],
        checkpoint_path: Optional[str] = None,
    ) -> Tuple[List[dict], List[dict]]:
        if not type_b_samples:
            return [], []

        logger.info(f"\n[Type B correction] start processing {len(type_b_samples)} hallucinated-rationale samples")

        # Checkpoint resumption
        completed = {}
        if checkpoint_path and Path(checkpoint_path).exists():
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        key = _item_unique_key(obj)
                        completed[key] = obj
            logger.info(f" loaded {len(completed)} samples")

        corrected = []
        hard_cases = []
        ckpt_file = open(checkpoint_path, "a", encoding="utf-8") if checkpoint_path else None

        try:
            for i, item in enumerate(type_b_samples):
                key = _item_unique_key(item)

                if key in completed:
                    obj = completed[key]
                    if obj.get("correction_status") == "corrected":
                        corrected.append(obj)
                    else:
                        hard_cases.append(obj)
                    continue

                # TH-RA regeneration
                new_rationale, new_pred, tokens = self._generate_thra_rationale(item)

                # re-run sufficiency check on the new rationale
                temp_item = {**item}
                temp_item["rationale"] = new_rationale
                temp_item["pred_polarity"] = new_pred
                temp_item = self.detect_sufficiency_single(temp_item)

                if temp_item.get("sufficiency_match_gold") is True:
                    # Correction succeeded
                    temp_item["correction_status"] = "corrected"
                    temp_item["correction_method"] = "th_ra_rewrite"
                    temp_item["original_rationale"] = item["rationale"]
                    temp_item["sample_type"] = SampleType.TYPE_A.value
                    corrected.append(temp_item)
                else:
                    # Correction failed
                    temp_item["correction_status"] = "hard_case"
                    temp_item["correction_method"] = "th_ra_rewrite_failed"
                    temp_item["original_rationale"] = item["rationale"]
                    hard_cases.append(temp_item)

                # Checkpoint write
                if ckpt_file:
                    target = temp_item
                    ckpt_file.write(json.dumps(target, ensure_ascii=False) + "\n")
                    ckpt_file.flush()

                if (i + 1) % 20 == 0 or i == 0:
                    logger.info(
                        f"  [Type B correction] progress: {i+1}/{len(type_b_samples)} | "
                        f"succeeded: {len(corrected)} | failed: {len(hard_cases)}"
                    )

                time.sleep(self.request_interval)

        finally:
            if ckpt_file:
                ckpt_file.close()

        logger.info(
            f"[Type B correction done] succeeded: {len(corrected)} | "
            f"Hard cases: {len(hard_cases)}"
        )
        return corrected, hard_cases

    def correct_type_d(
        self,
        type_d_samples: List[dict],
        checkpoint_path: Optional[str] = None,
    ) -> Tuple[List[dict], List[dict]]:
        """
        Run TH-RA reconstruction + re-check on Type D samples (label wrong +
        rationale hallucinated).
        Returns: (corrected_samples, hard_cases)
        """
        if not type_d_samples:
            return [], []

        logger.info(f"\n[Type D correction] start processing {len(type_d_samples)} fully-wrong samples")

        # Checkpoint resumption
        completed = {}
        if checkpoint_path and Path(checkpoint_path).exists():
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        key = _item_unique_key(obj)
                        completed[key] = obj
            logger.info(f" loaded {len(completed)} samples")

        corrected = []
        hard_cases = []
        ckpt_file = open(checkpoint_path, "a", encoding="utf-8") if checkpoint_path else None

        try:
            for i, item in enumerate(type_d_samples):
                key = _item_unique_key(item)

                if key in completed:
                    obj = completed[key]
                    if obj.get("correction_status") == "corrected":
                        corrected.append(obj)
                    else:
                        hard_cases.append(obj)
                    continue

                # TH-RA full reconstruction
                new_rationale, new_pred, tokens = self._generate_thra_rationale(item)

                # sufficiency check
                temp_item = {**item}
                temp_item["rationale"] = new_rationale
                temp_item["pred_polarity"] = new_pred
                temp_item["is_correct"] = (new_pred == item["gold_polarity"])
                temp_item = self.detect_sufficiency_single(temp_item)

                if temp_item.get("sufficiency_match_gold") is True:
                    temp_item["correction_status"] = "corrected"
                    temp_item["correction_method"] = "th_ra_reconstruct"
                    temp_item["original_rationale"] = item["rationale"]
                    temp_item["original_pred_polarity"] = item.get("pred_polarity")
                    temp_item["sample_type"] = SampleType.TYPE_A.value
                    corrected.append(temp_item)
                else:
                    temp_item["correction_status"] = "hard_case"
                    temp_item["correction_method"] = "th_ra_reconstruct_failed"
                    temp_item["original_rationale"] = item["rationale"]
                    temp_item["original_pred_polarity"] = item.get("pred_polarity")
                    hard_cases.append(temp_item)

                if ckpt_file:
                    ckpt_file.write(json.dumps(temp_item, ensure_ascii=False) + "\n")
                    ckpt_file.flush()

                if (i + 1) % 20 == 0 or i == 0:
                    logger.info(
                        f"  [Type D correction] progress: {i+1}/{len(type_d_samples)} | "
                        f"succeeded: {len(corrected)} | failed: {len(hard_cases)}"
                    )

                time.sleep(self.request_interval)

        finally:
            if ckpt_file:
                ckpt_file.close()

        logger.info(
            f"[Type D correction done] succeeded: {len(corrected)} | "
            f"Hard cases: {len(hard_cases)}"
        )
        return corrected, hard_cases

    def assemble_ground_truth(
        self,
        type_a: List[dict],
        type_b: List[dict],
        type_c: List[dict],
        type_d: List[dict],
        corrected_b: List[dict],
        corrected_d: List[dict],
        hard_cases_b: List[dict],
        hard_cases_d: List[dict],
    ) -> Dict[str, List[dict]]:
        """
        final Ground Truth dataset.
        """
        for item in type_a:
            item["sample_type"] = SampleType.TYPE_A.value
            item["sample_type_desc"] = "label correct + rationale faithful"
        for item in type_b:
            item["sample_type"] = SampleType.TYPE_B.value
            item["sample_type_desc"] = "label correct + rationale hallucinated"
        for item in type_c:
            item["sample_type"] = SampleType.TYPE_C.value
            item["sample_type_desc"] = "label wrong + rationale correct"
        for item in type_d:
            item["sample_type"] = SampleType.TYPE_D.value
            item["sample_type_desc"] = "label wrong + rationale hallucinated"

        ground_truth = []

        for item in type_a:
            item["final_status"] = "original_high_quality"
            ground_truth.append(item)

        for item in corrected_b:
            item["final_status"] = "rewritten_explanation"
            ground_truth.append(item)

        for item in corrected_d:
            item["final_status"] = "reconstructed"
            ground_truth.append(item)

        # Type C: rationale faithful but wrong jump to the conclusion -> requires manual confirmation
        type_c_for_review = []
        for item in type_c:
            item["final_status"] = "label_corrected_review_needed"
            type_c_for_review.append(item)

        # Hard cases -> manual review
        needs_review = hard_cases_b + hard_cases_d
        for item in needs_review:
            item["final_status"] = "needs_human_review"

        # Per-polarity breakdown for each type
        polarity_breakdown = {}
        for label, items in [("type_a", type_a), ("type_b", type_b),
                              ("type_c", type_c), ("type_d", type_d)]:
            breakdown = {"positive": 0, "negative": 0, "neutral": 0}
            for it in items:
                pol = it.get("gold_polarity", "unknown")
                if pol in breakdown:
                    breakdown[pol] += 1
            polarity_breakdown[label] = breakdown
        self.stats["polarity_breakdown"] = polarity_breakdown

        # Correction success rate
        total_b = len(type_b)
        total_d = len(type_d)
        self.stats["type_b_correction_rate"] = (
            round(len(corrected_b) / total_b, 4) if total_b > 0 else 0
        )
        self.stats["type_d_correction_rate"] = (
            round(len(corrected_d) / total_d, 4) if total_d > 0 else 0
        )

        logger.info(
            f"  Ground Truth summary\n"
            f"  Four-way classification (pre-correction)\n"
            f"  Type A (high quality):                  {len(type_a)}\n"
            f"  Type B (label correct + hallucinated):  {len(type_b)}\n"
            f"  Type C (label wrong + correct):         {len(type_c)}\n"
            f"  Type D (label wrong + hallucinated):    {len(type_d)}\n"
            f"\n After correction\n"
            f"  High-quality data:       {len(ground_truth)}\n"
            f"    original high quality (Type A):     {len(type_a)}\n"
            f"    rationale rewrite succeeded (B->A): {len(corrected_b)}/{total_b}\n"
            f"    full reconstruction (D->A):         {len(corrected_d)}/{total_d}\n"
            f"  Type C (label requires review):         {len(type_c_for_review)}\n"
            f"  Hard cases (needs human review):        {len(needs_review)}\n"
            f"\n Per-type polarity distribution\n"
            f"  {json.dumps(polarity_breakdown, indent=4)}\n"
        )

        return {
            "type_a_samples": type_a,
            "type_b_samples": type_b,
            "type_c_samples": type_c,
            "type_d_samples": type_d,
            # Final data after correction
            "ground_truth": ground_truth,
            "type_c_for_review": type_c_for_review,
            "needs_review": needs_review,
            # Correction-process records
            "corrected_from_b": corrected_b,
            "corrected_from_d": corrected_d,
        }

    def save_all_results(
        self,
        assembled: Dict[str, List[dict]],
        prefix: str = "",
    ):

        def _save_jsonl(items: List[dict], filename: str):
            out_path = self.output_dir / filename
            with open(out_path, "w", encoding="utf-8") as f:
                for item in items:
                    save_item = {k: v for k, v in item.items()
                                 if k != "masked_rationale"}
                    f.write(json.dumps(save_item, ensure_ascii=False) + "\n")
            logger.info(f"[Save] {len(items):>5d} samples -> {out_path}")

        pfx = f"{prefix}_" if prefix else ""

        _save_jsonl(assembled.get("type_a_samples", []),
                    f"{pfx}type_a_label_correct_expl_faithful.jsonl")
        _save_jsonl(assembled.get("type_b_samples", []),
                    f"{pfx}type_b_label_correct_expl_hallucinated.jsonl")
        _save_jsonl(assembled.get("type_c_samples", []),
                    f"{pfx}type_c_label_wrong_expl_faithful.jsonl")
        _save_jsonl(assembled.get("type_d_samples", []),
                    f"{pfx}type_d_label_wrong_expl_hallucinated.jsonl")

        _save_jsonl(assembled.get("ground_truth", []),
                    f"{pfx}ground_truth_final.jsonl")
        _save_jsonl(assembled.get("type_c_for_review", []),
                    f"{pfx}type_c_for_review.jsonl")
        _save_jsonl(assembled.get("needs_review", []),
                    f"{pfx}hard_cases_for_review.jsonl")

        _save_jsonl(assembled.get("corrected_from_b", []),
                    f"{pfx}corrected_from_type_b.jsonl")
        _save_jsonl(assembled.get("corrected_from_d", []),
                    f"{pfx}corrected_from_type_d.jsonl")

        stats_path = self.output_dir / f"{pfx}pipeline_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(self.stats, f, ensure_ascii=False, indent=2)
        logger.info(f"[Save] statistics summary -> {stats_path}")

        self._save_paper_summary_csv(assembled, prefix=prefix)

    def _save_paper_summary_csv(
        self,
        assembled: Dict[str, List[dict]],
        prefix: str = "",
    ):
        pfx = f"{prefix}_" if prefix else ""

        csv1_path = self.output_dir / f"{pfx}paper_table_classification.csv"
        type_labels = [
            ("Type A", "type_a_samples", "Label OK + Expl OK"),
            ("Type B", "type_b_samples", "Label OK + Expl BAD"),
            ("Type C", "type_c_samples", "Label BAD + Expl OK"),
            ("Type D", "type_d_samples", "Label BAD + Expl BAD"),
        ]
        with open(csv1_path, "w", encoding="utf-8") as f:
            f.write("Type,Description,Total,Positive,Negative,Neutral,Ratio(%)\n")
            total_all = sum(len(assembled.get(key, [])) for _, key, _ in type_labels)
            for label, key, desc in type_labels:
                items = assembled.get(key, [])
                total = len(items)
                pos = sum(1 for it in items if it.get("gold_polarity") == "positive")
                neg = sum(1 for it in items if it.get("gold_polarity") == "negative")
                neu = sum(1 for it in items if it.get("gold_polarity") == "neutral")
                ratio = round(total / total_all * 100, 1) if total_all > 0 else 0
                f.write(f"{label},{desc},{total},{pos},{neg},{neu},{ratio}\n")
            f.write(f"Total,-,{total_all},-,-,-,100.0\n")
        logger.info(f" paper stats table (classification) -> {csv1_path}")

        csv2_path = self.output_dir / f"{pfx}paper_table_correction.csv"
        n_a = len(assembled.get("type_a_samples", []))
        n_b = len(assembled.get("type_b_samples", []))
        n_c = len(assembled.get("type_c_samples", []))
        n_d = len(assembled.get("type_d_samples", []))
        n_cb = len(assembled.get("corrected_from_b", []))
        n_cd = len(assembled.get("corrected_from_d", []))
        n_gt = len(assembled.get("ground_truth", []))
        n_review = len(assembled.get("needs_review", []))
        total_all = n_a + n_b + n_c + n_d

        with open(csv2_path, "w", encoding="utf-8") as f:
            f.write("Metric,Count,Ratio(%)\n")
            f.write(f"Total Samples,{total_all},100.0\n")
            f.write(f"Type A (direct use),{n_a},"
                    f"{round(n_a/total_all*100,1) if total_all else 0}\n")
            f.write(f"Type B (before correction),{n_b},"
                    f"{round(n_b/total_all*100,1) if total_all else 0}\n")
            f.write(f"Type B -> corrected,{n_cb},"
                    f"{round(n_cb/n_b*100,1) if n_b else 0}\n")
            f.write(f"Type C (label wrong expl correct),{n_c},"
                    f"{round(n_c/total_all*100,1) if total_all else 0}\n")
            f.write(f"Type D (before correction),{n_d},"
                    f"{round(n_d/total_all*100,1) if total_all else 0}\n")
            f.write(f"Type D -> corrected,{n_cd},"
                    f"{round(n_cd/n_d*100,1) if n_d else 0}\n")
            f.write(f"Final Ground Truth,{n_gt},"
                    f"{round(n_gt/total_all*100,1) if total_all else 0}\n")
            f.write(f"Hard Cases (needs review),{n_review},"
                    f"{round(n_review/total_all*100,1) if total_all else 0}\n")
        logger.info(f"[Save] paper stats table (correction) -> {csv2_path}")

    def run(self, input_jsonl: str, prefix: str = ""):

        logger.info(f"  Faithfulness-aware Ground Truth construction pipeline")
        logger.info(f"  input: {input_jsonl}")
        logger.info(f"  model: {self.model_name}")

        #  load data
        data = self.load_initial_data(input_jsonl)

        #  split by label consistency
        label_correct, label_wrong = self.split_by_label_consistency(data)

        #  sufficiency check
        logger.info("\n[Stage 3a] running sufficiency check on the label-correct group")
        ckpt_correct = str(self.output_dir / f"{prefix}_sufficiency_correct_ckpt.jsonl")
        label_correct_detected = self.run_sufficiency_detection(
            label_correct,
            group_name="label-correct group",
            checkpoint_path=ckpt_correct,
        )

        logger.info("\n[Stage 3b] running sufficiency check on the label-wrong group")
        ckpt_wrong = str(self.output_dir / f"{prefix}_sufficiency_wrong_ckpt.jsonl")
        label_wrong_detected = self.run_sufficiency_detection(
            label_wrong,
            group_name="label-wrong group",
            checkpoint_path=ckpt_wrong,
        )

        #  four-way classification
        classified = self.classify_samples(
            label_correct_detected, label_wrong_detected
        )

        for t, items in classified.items():
            if items:
                mid_path = self.output_dir / f"{prefix}_{t}_classified.jsonl"
                with open(mid_path, "w", encoding="utf-8") as f:
                    for item in items:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")

        #  correction
        logger.info("\n[Stage 5a] running TH-RA rationale rewrite on Type B")
        ckpt_b = str(self.output_dir / f"{prefix}_correction_type_b_ckpt.jsonl")
        corrected_b, hard_b = self.correct_type_b(
            classified["type_b"], checkpoint_path=ckpt_b
        )

        logger.info("\n[Stage 5b] running TH-RA full reconstruction on Type D")
        ckpt_d = str(self.output_dir / f"{prefix}_correction_type_d_ckpt.jsonl")
        corrected_d, hard_d = self.correct_type_d(
            classified["type_d"], checkpoint_path=ckpt_d
        )

        assembled = self.assemble_ground_truth(
            type_a=classified["type_a"],
            type_b=classified["type_b"],
            type_c=classified["type_c"],
            type_d=classified["type_d"],
            corrected_b=corrected_b,
            corrected_d=corrected_d,
            hard_cases_b=hard_b,
            hard_cases_d=hard_d,
        )
        self.save_all_results(assembled, prefix=prefix)

        logger.info("\n[Pipeline done]")
        return assembled
