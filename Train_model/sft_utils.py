"""
Utility functions 
"""

import re
from typing import Optional, Tuple, List


#  Polarity label mapping
LABEL_TO_ID = {"positive": 0, "negative": 1, "neutral": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
NUM_POLARITIES = len(LABEL_TO_ID)

#  Task prefixes
PREFIX_PREDICT = "Predict: "
PREFIX_EXPLAIN = "Explain: "
PREFIX_ENTAIL  = "Entail: "

#  Aspect position markers
ASPECT_OPEN = " target aspect start "
ASPECT_CLOSE = " target aspect end "


#  Three-hop reasoning chain splitting
HOP2_MARKER = "The underlying opinion towards"
HOP3_MARKER = "Therefore, the sentiment polarity towards"


def split_rationale_hops(rationale: str) -> Tuple[str, str, str]:
    hop1, hop2, hop3 = rationale, "", ""

    hop2_idx = rationale.find(HOP2_MARKER)
    if hop2_idx == -1:
        hop2_idx = rationale.lower().find(HOP2_MARKER.lower())

    hop3_idx = rationale.find(HOP3_MARKER)
    if hop3_idx == -1:
        hop3_idx = rationale.lower().find(HOP3_MARKER.lower())

    if hop2_idx > 0 and hop3_idx > hop2_idx:
        hop1 = rationale[:hop2_idx].strip()
        hop2 = rationale[hop2_idx:hop3_idx].strip()
        hop3 = rationale[hop3_idx:].strip()
    elif hop3_idx > 0:
        hop1 = rationale[:hop3_idx].strip()
        hop3 = rationale[hop3_idx:].strip()

    return hop1, hop2, hop3


def extract_hop12(rationale: str) -> str:
    hop1, hop2, _ = split_rationale_hops(rationale)
    return f"{hop1} {hop2}" if hop2 else hop1


def extract_polarity_from_hop3(hop3: str) -> Optional[str]:
    for pol in ["positive", "negative", "neutral"]:
        if pol in hop3.lower():
            return pol
    return None


# Sentiment word masking
SENTIMENT_WORDS = {"positive", "negative", "neutral"}


def mask_sentiment_words(text: str, mask_token: str = "[MASK]") -> str:
    result = text
    for word in SENTIMENT_WORDS:
        pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
        result = pattern.sub(mask_token, result)
    return result



def mark_aspect_position(text: str, asp_from: int, asp_to: int) -> str:
    if (asp_from is None or asp_to is None
            or asp_from < 0 or asp_to > len(text) or asp_from >= asp_to):
        return text
    return text[:asp_from] + ASPECT_OPEN + text[asp_from:asp_to] + ASPECT_CLOSE + text[asp_to:]


# ══════════════════════════════════════════════════════════════════════════════

def _build_question(
    text: str,
    aspect: str,
    asp_from: Optional[int] = None,
    asp_to: Optional[int] = None,
) -> str:
    if asp_from is not None and asp_to is not None:
        text = mark_aspect_position(text, asp_from, asp_to)
    return (
        f'Given the sentence "{text}", what is the sentiment polarity '
        f'towards "{aspect}", why? Let\'s think step by step.'
    )


def build_predict_input(
    text: str, aspect: str,
    asp_from: Optional[int] = None, asp_to: Optional[int] = None,
) -> str:
    return PREFIX_PREDICT + _build_question(text, aspect, asp_from, asp_to)


def build_explain_input(
    text: str, aspect: str,
    asp_from: Optional[int] = None, asp_to: Optional[int] = None,
) -> str:
    return PREFIX_EXPLAIN + _build_question(text, aspect, asp_from, asp_to)


def build_entail_input(aspect: str, masked_hop12: str) -> str:

    return (
        f'{PREFIX_ENTAIL}Aspect: {aspect} Reasoning: {masked_hop12} '
        f'Based on this reasoning, the sentiment towards {aspect} is:'
    )


def build_sft_input(
    text: str, aspect: str,
    asp_from: Optional[int] = None, asp_to: Optional[int] = None,
) -> str:
    return build_explain_input(text, aspect, asp_from, asp_to)


#  Aspect token locating
def find_aspect_token_positions(
    input_ids: List[int],
    aspect_ids: List[int],
) -> List[int]:
    positions = []
    aspect_len = len(aspect_ids)
    for i in range(len(input_ids) - aspect_len + 1):
        if input_ids[i:i + aspect_len] == aspect_ids:
            positions.extend(range(i, i + aspect_len))
            break
    return positions


def find_marked_aspect_positions(
    input_ids: List[int],
    open_ids: List[int],
    close_ids: List[int],
) -> List[int]:

    n = len(input_ids)
    open_len, close_len = len(open_ids), len(close_ids)
    start = -1
    for i in range(n - open_len + 1):
        if input_ids[i:i + open_len] == open_ids:
            start = i + open_len
            break
    if start == -1:
        return []
    end = -1
    for j in range(start, n - close_len + 1):
        if input_ids[j:j + close_len] == close_ids:
            end = j
            break
    if end == -1:
        return []
    return list(range(start, end))
