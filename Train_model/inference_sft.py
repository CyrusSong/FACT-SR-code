"""
SFT inference
supports both LoRA adapter and full FT modes
"""

import json
import argparse
import logging
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from sft_evaluate import generate_aspect_batch

logger = logging.getLogger(__name__)


def is_lora_adapter_dir(model_dir: str) -> bool:
    return (Path(model_dir) / "adapter_config.json").exists()


def load_model_for_inference(
    model_dir: str,
    base_model: Optional[str] = None,
    bf16: bool = False,
    device: Optional[torch.device] = None,
):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if bf16 else torch.float32

    if is_lora_adapter_dir(model_dir):
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("Loading LoRA requires peft")

        if base_model is None:
            with open(Path(model_dir) / "adapter_config.json") as f:
                adapter_cfg = json.load(f)
            base_model = adapter_cfg.get("base_model_name_or_path")
            if base_model is None:
                raise ValueError(
                    "adapter_config.json does not record base_model"
                )

        base = AutoModelForSeq2SeqLM.from_pretrained(base_model, torch_dtype=dtype)
        logger.info(f" loading adapter: {model_dir}")
        model = PeftModel.from_pretrained(base, model_dir)
        tok_src = model_dir if (Path(model_dir) / "tokenizer_config.json").exists() else base_model
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
    else:
        logger.info(f"loading: {model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, torch_dtype=dtype)

    model.to(device).eval()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        model.base_model.model.config.use_cache = True
    elif hasattr(model, "config"):
        model.config.use_cache = True

    return model, tokenizer, device


class SFTPredictor:
    def __init__(
        self,
        model_dir: str,
        base_model: Optional[str] = None,
        bf16: bool = False,
        device: str = None,
        max_new_tokens: int = 256,
        num_beams: int = 4,
    ):
        _device = torch.device(device) if device else None
        self.model, self.tokenizer, self.device = load_model_for_inference(
            model_dir=model_dir, base_model=base_model, bf16=bf16, device=_device,
        )
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

    def predict(self, text, aspect, asp_from=None, asp_to=None):
        return self.predict_batch([text], [aspect], [asp_from], [asp_to])[0]

    def predict_batch(self, texts, aspects, froms=None, tos=None, batch_size=16):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if froms is None:
            froms = [None] * len(texts)
        if tos is None:
            tos = [None] * len(texts)
        if not len(texts) == len(aspects) == len(froms) == len(tos):
            raise ValueError("Each input must have one aspect and one offset pair.")
        results = []
        for start in range(0, len(texts), batch_size):
            chunk = slice(start, start + batch_size)
            results.extend(generate_aspect_batch(
                self.model, self.tokenizer, texts[chunk], aspects[chunk], froms[chunk], tos[chunk],
                max_new_tokens=self.max_new_tokens, num_beams=self.num_beams,
            ))
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--aspect", type=str, default=None)
    parser.add_argument("--asp_from", type=int, default=None,
                        help="character start offset of the target aspect within text")
    parser.add_argument("--asp_to", type=int, default=None,
                        help="character end offset of the target aspect within text")
    parser.add_argument("--input_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    if args.input_file and (args.text is not None or args.aspect is not None):
        parser.error("Choose --input_file or a --text and --aspect pair.")
    if not args.input_file and not (args.text and args.aspect):
        parser.error("Provide --input_file or both --text and --aspect.")
    if args.batch_size < 1 or args.max_new_tokens < 1 or args.num_beams < 1:
        parser.error("Batch size, generation length and beam count must be positive.")

    pred = SFTPredictor(
        model_dir=args.model_dir, base_model=args.base_model, bf16=args.bf16,
        max_new_tokens=args.max_new_tokens, num_beams=args.num_beams,
    )

    if args.text and args.aspect:
        r = pred.predict(args.text, args.aspect, args.asp_from, args.asp_to)
        print(f"\ninput: {r['input']}\naspect term: {r['aspect']}"
              f" (from={r['aspect_from']}, to={r['aspect_to']})\n"
              f"polarity: {r['predicted_polarity']}\nrationale source: {r['rationale_source']}\n"
              f"rationale:\n{r['rationale']}")
        return

    if args.input_file:
        with open(args.input_file, encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        results = pred.predict_batch(
            texts=[r["text"] for r in recs],
            aspects=[r["aspect_term"] for r in recs],
            froms=[r.get("aspect_from", r.get("aspect_form")) for r in recs],
            tos=[r.get("aspect_to") for r in recs],
            batch_size=args.batch_size,
        )
        for rec, res in zip(recs, results):
            if rec.get("gold_polarity"):
                res["gold_polarity"] = rec["gold_polarity"]
                res["is_correct"] = res["predicted_polarity"] == res["gold_polarity"]
        source = Path(args.input_file)
        out = Path(args.output_file) if args.output_file else source.with_name(source.stem + "_pred.jsonl")
        if out.resolve() == source.resolve():
            parser.error("The input and output files must be different.")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as file:
            for rec in results:
                file.write(json.dumps(rec, ensure_ascii=False) + "\n")
        labelled = [rec for rec in results if "is_correct" in rec]
        print(f"Saved {len(results)} predictions to {out}")
        if labelled:
            correct = sum(rec["is_correct"] for rec in labelled)
            print(f"Accuracy on {len(labelled)} labelled examples: {correct/len(labelled):.4f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    main()
