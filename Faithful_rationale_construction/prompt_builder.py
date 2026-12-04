"""
Prompt template module 
"""

from pathlib import Path
from functools import lru_cache
from xml.etree import ElementTree
from typing import Optional
from enum import Enum


class PromptMode(Enum):
    """Prompt mode enumeration."""
    TH_RE = "th_re"   # Three-hop Reasoning
    TH_RA = "th_ra"   # Three-hop Rationalization
    RE    = "re"       # Plain reasoning
    ZERO_COT = "zero_cot"  # Zero-CoT


ASPECT_OPEN = "[TARGET]"
ASPECT_CLOSE = "[/TARGET]"


def mark_aspect_position(text: str, asp_from: Optional[int], asp_to: Optional[int]) -> str:

    if (asp_from is None or asp_to is None
            or asp_from < 0 or asp_to > len(text) or asp_from >= asp_to):
        return text
    return text[:asp_from] + ASPECT_OPEN + text[asp_from:asp_to] + ASPECT_CLOSE + text[asp_to:]


# Polarity label mapping
POLARITY_LABEL_MAP = {
    "positive": "positive",
    "negative": "negative",
    "neutral":  "neutral",
}

# System prompt
SYSTEM_PROMPT = (
    "You are an expert in aspect-based sentiment analysis. "
    "Your task is to analyze the sentiment polarity (positive, negative, or neutral) "
    "towards a specific aspect term in a given sentence. "
    "When the sentence contains the marker [TARGET]...[/TARGET], it indicates the "
    "exact occurrence of the aspect term you must reason about (used to disambiguate "
    "the same aspect appearing multiple times in one sentence). "
    "Always follow the given output format strictly."
)


#  TH-RE prompt template
TH_RE_TEMPLATE = """\
Given the sentence "{text}", what is the sentiment polarity towards "{aspect}", why? \
Let's think step by step.
The mentioned aspect towards "{aspect}" is about ...
The underlying opinion towards "{aspect}" is about ...
Therefore, the sentiment polarity towards "{aspect}" is ..."""


TH_RE_FEW_SHOT_EXAMPLES = [
    # positive example
    {
        "source": ("Restaurants_Train_v2.xml", "3359"),
        "aspect": "pizza",
        "explanation": (
            'The mentioned aspect towards "pizza" is about the quality and style '
            'of the pizza, specifically thin-crusted pizza. '
            'The underlying opinion towards "pizza" is about the pizza being the '
            'best option for those who prefer thin-crusted varieties, indicating '
            'high satisfaction. '
            'Therefore, the sentiment polarity towards "pizza" is positive.'
        ),
    },
    #  negative example
    {
        "text": "The hard disk is very noisy.",
        "aspect": "hard disk",
        "explanation": (
            'The mentioned aspect towards "hard disk" is about the operational '
            'characteristics of the hard disk, specifically the noise it produces. '
            'The underlying opinion towards "hard disk" is that it is described as '
            '"very noisy," which implies a negative user experience due to '
            'unwanted sound during operation. '
            'Therefore, the sentiment polarity towards "hard disk" is negative.'
        ),
    },
    # neutral example
    {
        "text": "They did not have change for a hundred dollar bill but it did not matter.",
        "aspect": "change",
        "explanation": (
            'The mentioned aspect towards "change" is about the availability of '
            'change for a large bill at the establishment. '
            'The underlying opinion towards "change" is that although they did not '
            'have change available, the speaker explicitly states it did not matter, '
            'showing neither satisfaction nor dissatisfaction with this aspect. '
            'Therefore, the sentiment polarity towards "change" is neutral.'
        ),
    },
    # neutral example 2
    {
        "text": "The restaurant is located on the corner of a busy street.",
        "aspect": "restaurant",
        "explanation": (
            'The mentioned aspect towards "restaurant" is about its physical '
            'location on the corner of a busy street. '
            'The underlying opinion towards "restaurant" is purely factual, '
            'describing where the restaurant is situated without expressing any '
            'positive or negative judgment about this location. '
            'Therefore, the sentiment polarity towards "restaurant" is neutral.'
        ),
    },
    #  positive example
    {
        "source": ("Laptops_Train_v2.xml", "2745"),
        "aspect": "price",
        "explanation": (
            'The mentioned aspect towards "price" is about the relationship between '
            'price and the quality of a product. '
            'The underlying opinion towards "price" is that just because something '
            'is offered at a lower price, it should not automatically be assumed to '
            'be of low quality or "cheap." '
            'Therefore, the sentiment polarity towards "price" is positive. '
        ),
    },
]

# TH-RA prompt template
TH_RA_TEMPLATE = """\
Given the sentence "{text}", the sentiment polarity towards "{aspect}" is {polarity}, why? \
Let's think step by step.
The mentioned aspect towards "{aspect}" is about ...
The underlying opinion towards "{aspect}" is about ...
Therefore, the sentiment polarity towards "{aspect}" is ..."""


# Plain reasoning prompt
RE_TEMPLATE = """\
Given the sentence "{text}", what is the sentiment polarity towards "{aspect}", why?"""


#  Zero-CoT prompt
ZERO_COT_TEMPLATE = """\
Given the sentence "{text}", what is the sentiment polarity towards "{aspect}", why? \
Let's think step by step."""


@lru_cache(maxsize=16)
def _demo_text(xml_path: Path, sentence_id: str) -> str:
    if not xml_path.is_file():
        raise FileNotFoundError(f"Historical few-shot examples need {xml_path}. "
                                "Provide both training XML files or select zero shots.")
    text = ElementTree.parse(xml_path).findtext(f".//sentence[@id='{sentence_id}']/text")
    if text is None:
        raise ValueError(f"Missing demonstration sentence {sentence_id} in {xml_path}")
    return text[:1].lower() + text[1:] if sentence_id == "2745" else text


def build_few_shot_block(examples: list, mode: PromptMode) -> str:
    blocks = []
    for ex in examples:
        if mode == PromptMode.TH_RE:
            q = TH_RE_TEMPLATE.format(text=ex["text"], aspect=ex["aspect"])
        elif mode == PromptMode.TH_RA:
            polarity = "positive" if "positive" in ex["explanation"] else (
                       "negative" if "negative" in ex["explanation"] else "neutral")
            q = TH_RA_TEMPLATE.format(
                text=ex["text"], aspect=ex["aspect"], polarity=polarity)
        else:
            q = TH_RE_TEMPLATE.format(text=ex["text"], aspect=ex["aspect"])

        blocks.append(f"Q: {q}\nA: {ex['explanation']}")
    return "\n\n".join(blocks)


def build_prompt(
    text: str,
    aspect: str,
    mode: PromptMode = PromptMode.TH_RE,
    polarity: Optional[str] = None,
    n_shots: int = None,
    asp_from: Optional[int] = None,
    asp_to: Optional[int] = None,
    data_dir="./Raw_data",
) -> list:
    """
    Build the complete messages list sent to the LLM 
    Returns: messages: [{"role": "system", "content": ...}, {"role": "user", "content": ...}]
    """
    marked_text = mark_aspect_position(text, asp_from, asp_to)

    if mode == PromptMode.TH_RE:
        question = TH_RE_TEMPLATE.format(text=marked_text, aspect=aspect)
    elif mode == PromptMode.TH_RA:
        if polarity is None:
            raise ValueError("TH-RA mode requires polarity (gold label)")
        question = TH_RA_TEMPLATE.format(
            text=marked_text, aspect=aspect, polarity=polarity)
    elif mode == PromptMode.RE:
        question = RE_TEMPLATE.format(text=marked_text, aspect=aspect)
    elif mode == PromptMode.ZERO_COT:
        question = ZERO_COT_TEMPLATE.format(text=marked_text, aspect=aspect)
    else:
        raise ValueError(f"Unknown prompt mode: {mode}")

    if n_shots is None:
        examples = TH_RE_FEW_SHOT_EXAMPLES  # use all examples
    else:
        examples = TH_RE_FEW_SHOT_EXAMPLES[:n_shots]
    examples = [
        {**ex, "text": _demo_text(Path(data_dir) / ex["source"][0], ex["source"][1])}
        if "source" in ex else ex
        for ex in examples
    ]
    few_shot_block = build_few_shot_block(examples, mode)
    user_content = f"{few_shot_block}\n\nQ: {question}\nA:"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
    return messages


def parse_polarity_from_rationale(rationale: str) -> Optional[str]:

    import re
    rationale_lower = rationale.lower()


    pattern = r"sentiment polarity towards .+? is (positive|negative|neutral)"
    matches = re.findall(pattern, rationale_lower)
    if matches:
        return matches[-1]

    sentences = rationale.replace("。", ".").split(".")
    for sent in reversed(sentences):
        sent_lower = sent.lower()
        for pol in ["positive", "negative", "neutral"]:
            if pol in sent_lower:
                return pol

    return None
