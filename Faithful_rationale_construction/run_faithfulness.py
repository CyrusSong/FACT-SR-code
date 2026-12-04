"""
Entry point for the faithful Ground Truth 
"""

import argparse
import logging
import sys
from pathlib import Path

from faithfulness_pipeline import FaithfulnessPipeline

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Faithfulness-aware Ground Truth construction pipeline"
    )

    #  Input / output
    parser.add_argument(
        "--input", type=str, nargs="+", required=True,
        help="Path(s) to TH-RE generated JSONL file(s)"
    )
    parser.add_argument(
        "--prefix", type=str, nargs="+", default=None,
        help="Output filename prefix "
    )
    parser.add_argument(
        "--output_dir", type=str, default="./output/faithfulness",
        help="Output directory "
    )

    parser.add_argument("--data_dir", default="./Raw_data", help="Directory of training XML used for historical few-shot prompts")

    #  Model configuration
    parser.add_argument(
        "--model", type=str, default="deepseek-chat",
        help="LLM model name"
    )
    parser.add_argument(
        "--api_key", type=str, default=None,
        help="API key"
    )
    parser.add_argument(
        "--base_url", type=str, default="https://api.deepseek.com/v1",
        help="API base URL "
    )

    #  Generation parameters
    parser.add_argument(
        "--interval", type=float, default=1.0,
        help="Interval between API requests in seconds"
    )
    parser.add_argument(
        "--sufficiency_max_tokens", type=int, default=64,
        help="Max generation tokens for the sufficiency check"
    )
    parser.add_argument(
        "--correction_max_tokens", type=int, default=512,
        help="Max generation tokens for TH-RA reconstruction"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Generation temperature"
    )
    parser.add_argument(
        "--correction_n_shots", type=int, default=None,
        help="Number of few-shot examples used for TH-RA reconstruction "
    )
    parser.add_argument(
        "--max_repair_attempts", type=int, choices=[1], default=1,
        help="Historical protocol performs one rewrite or reconstruction"
    )

    #  Debug
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Debug mode: do not call the API, only show the processing flow "
    )

    return parser.parse_args()


def run_dry_run(input_path: str, prefix: str):
    from faithfulness_pipeline import (
        parse_three_hops, mask_hop3_polarity, build_masked_rationale,
        build_sufficiency_prompt,
    )
    import json

    print(f"   debug mode")
    print(f"  input file: {input_path}")

    samples = []
    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 5:
                break
            samples.append(json.loads(line.strip()))

    # Label-consistency tally
    correct = [s for s in samples if s.get("is_correct") is True]
    wrong = [s for s in samples if s.get("is_correct") is not True]
    print(f"  first {len(samples)} samples: label correct {len(correct)} | label wrong {len(wrong)}\n")

    for i, item in enumerate(samples[:3]):
        print(f"  sample {i+1}: id={item['sentence_id']}")
        print(f"  text:    {item['text']}")
        print(
            f"  aspect:  {item['aspect_term']} "
            f"(from={item.get('aspect_from')}, to={item.get('aspect_to')})"
        )
        print(f"  Gold:    {item['gold_polarity']} | Pred: {item.get('pred_polarity')} | "
              f"correct: {item.get('is_correct')}")

        # Three-hop parsing
        hops = parse_three_hops(item.get("rationale", ""))
        print(f"\n  [Three-hop parse]")
        print(f"    Hop-1: {hops['hop1'][:100]}...")
        print(f"    Hop-2: {hops['hop2'][:100]}...")
        print(f"    Hop-3: {hops['hop3'][:80]}")

        # Rationale after masking
        if hops["hop1"] and hops["hop2"] and hops["hop3"]:
            masked = build_masked_rationale(hops)
            print(f"\n  [Masked Rationale]")
            print(f"    {masked[:200]}...")

            # Sufficiency check prompt
            messages = build_sufficiency_prompt(
                item["text"], item["aspect_term"], masked,
                asp_from=item.get("aspect_from"),
                asp_to=item.get("aspect_to"),
            )
            print(f"\n  Sufficiency check prompt")
            print(f"    System: {messages[0]['content'][:80]}...")
            print(f"    User:   {messages[1]['content'][:150]}...")
        else:
            print(f"\n  incomplete three-hop parse, skipping sufficiency check")

        print()

    print(f"  Debug finished. Remove --dry_run to run the full pipeline.")


def main():
    args = parse_args()

    base_url = args.base_url
    if base_url and base_url.lower() == "none":
        base_url = None

    input_files = args.input
    if args.prefix:
        if len(args.prefix) != len(input_files):
            print(f"[Error] --prefix count ({len(args.prefix)}) "
                  f"does not match --input count ({len(input_files)})")
            sys.exit(1)
        prefixes = args.prefix
    else:
        prefixes = [Path(f).stem.replace("_th_re_final", "")
                    .replace("_checkpoint", "") for f in input_files]

    #  DRY RUN
    if args.dry_run:
        for inp, pfx in zip(input_files, prefixes):
            run_dry_run(inp, pfx)
        return

    #  Real run
    for inp, pfx in zip(input_files, prefixes):
        pipeline = FaithfulnessPipeline(
            model_name=args.model,
            api_key=args.api_key,
            base_url=base_url,
            output_dir=args.output_dir,
            max_tokens=args.sufficiency_max_tokens,
            temperature=args.temperature,
            request_interval=args.interval,
            correction_max_tokens=args.correction_max_tokens,
            correction_n_shots=args.correction_n_shots,
            max_repair_attempts=args.max_repair_attempts,
            data_dir=args.data_dir,
        )
        logger.info(f"  Processing: {inp} -> prefix={pfx}")

        pipeline.run(input_jsonl=inp, prefix=pfx)


if __name__ == "__main__":
    main()
