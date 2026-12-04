"""
dataset loading module.
Data format: XML -> List[Dict].
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class SentimentSample:
    """
   sentiment-analysis sample
    """
    sentence_id: str          # original sentence id
    text: str                 # input text x
    aspect_term: str          # aspect term t
    polarity: str             # polarity y
    domain: str               # dataset domain
    split: str                # data split

    aspect_from: Optional[int] = None
    aspect_to: Optional[int] = None
    is_implicit: Optional[bool] = None

    def unique_key(self) -> str:
        if self.aspect_from is not None and self.aspect_to is not None:
            return f"{self.sentence_id}_{self.aspect_term}_{self.aspect_from}_{self.aspect_to}"
        return f"{self.sentence_id}_{self.aspect_term}"

    def to_dict(self) -> dict:
        return {
            "sentence_id": self.sentence_id,
            "text": self.text,
            "aspect_term": self.aspect_term,
            "aspect_from": self.aspect_from,
            "aspect_to": self.aspect_to,
            "polarity": self.polarity,
            "domain": self.domain,
            "split": self.split,
            "is_implicit": self.is_implicit,
        }


def load_semeval2014(xml_path: str, domain: str, split: str) -> List[SentimentSample]:
    """
    Parse XML dataset.
    xml_path: path to the XML file
    domain:   dataset domain, "restaurant" or "laptop"
    split:    data split, "train" or "test"
    """
    path = Path(xml_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {xml_path}\n"
        )

    tree = ET.parse(xml_path)
    root = tree.getroot()

    samples: List[SentimentSample] = []
    skipped_conflict = 0
    skipped_no_aspect = 0

    for sentence in root.findall("sentence"):
        sentence_id = sentence.get("id", "")
        text_elem = sentence.find("text")
        if text_elem is None or not text_elem.text:
            continue
        text = text_elem.text.strip()

        aspect_terms_elem = sentence.find("aspectTerms")
        if aspect_terms_elem is None:
            skipped_no_aspect += 1
            continue

        for aspect_elem in aspect_terms_elem.findall("aspectTerm"):
            polarity = aspect_elem.get("polarity", "").lower()
            aspect_term = aspect_elem.get("term", "").strip()
            asp_from_str = aspect_elem.get("from", None)
            asp_to_str = aspect_elem.get("to", None)

            if polarity == "conflict":
                skipped_conflict += 1
                continue

            if not aspect_term or polarity not in {"positive", "negative", "neutral"}:
                continue

            try:
                if asp_from_str is not None:
                    aspect_from = int(asp_from_str)
                else:
                    _idx = text.find(aspect_term)
                    aspect_from = _idx if _idx >= 0 else None
                if asp_to_str is not None:
                    aspect_to = int(asp_to_str)
                elif aspect_from is not None:
                    aspect_to = aspect_from + len(aspect_term)
                else:
                    aspect_to = None
            except ValueError:
                _idx = text.find(aspect_term)
                aspect_from = _idx if _idx >= 0 else None
                aspect_to = (
                    aspect_from + len(aspect_term)
                    if aspect_from is not None else None
                )

            samples.append(SentimentSample(
                sentence_id=sentence_id,
                text=text,
                aspect_term=aspect_term,
                aspect_from=aspect_from,
                aspect_to=aspect_to,
                polarity=polarity,
                domain=domain,
                split=split,
            ))

    print(
        f" {domain}-{split}: {len(samples)} samples "
    )
    return samples


def load_all_datasets(data_dir: str) -> dict:
    """
    load datasets.
    """
    file_map = {
        ("restaurant", "train"): "Restaurants_Train_v2.xml",
        ("restaurant", "test"):  "Restaurants_Test_Gold.xml",
        ("laptop",     "train"): "Laptops_Train_v2.xml",
        ("laptop",     "test"):  "Laptops_Test_Gold.xml",
    }

    datasets = {"restaurant": {}, "laptop": {}}
    for (domain, split), filename in file_map.items():
        xml_path = str(Path(data_dir) / filename)
        samples = load_semeval2014(xml_path, domain=domain, split=split)
        datasets[domain][split] = samples

    return datasets


def get_polarity_distribution(samples: List[SentimentSample]) -> dict:
    dist = {"positive": 0, "negative": 0, "neutral": 0}
    for s in samples:
        dist[s.polarity] = dist.get(s.polarity, 0) + 1
    total = len(samples)
    return {k: {"count": v, "ratio": round(v / total, 3) if total else 0.0} for k, v in dist.items()}


if __name__ == "__main__":
    # Quick test
    import json
    datasets = load_all_datasets("./Raw_data")
    for domain, splits in datasets.items():
        for split, samples in splits.items():
            dist = get_polarity_distribution(samples)
            print(f"\n{domain}-{split} polarity distribution:")
            print(json.dumps(dist, indent=2, ensure_ascii=False))
