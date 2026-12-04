import json
import argparse
import logging
from pathlib import Path

from data_loader import load_semeval2014, get_polarity_distribution
from prompt_builder import PromptMode
from llm_generator import LLMGenerator


logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Initial data generation: rationale generation based on TH-RE / TH-RA prompts"
    )

    parser.add_argument(
        "--model", type=str, default="deepseek-chat",
        help="LLM model name (default: deepseek-chat, supports compatible chat-completions endpoints)"
    )
    parser.add_argument(
        "--api_key", type=str, default=None,
        help="API key (can also be set via DEEPSEEK_API_KEY or OPENAI_API_KEY environment variables)"
    )
    parser.add_argument(
        "--base_url", type=str, default="https://api.deepseek.com/v1",
        help="API base URL (DeepSeek: https://api.deepseek.com/v1, OpenAI: leave empty or set to None)"
    )

    parser.add_argument(
        "--mode", type=str, default="th_re",
        choices=["th_re", "th_ra", "re", "zero_cot"],
        help="Prompt mode (default: th_re)"
    )
    parser.add_argument(
        "--n_shots", type=int, default=None,
        help="Number of few-shot examples (default: all examples)"
    )

    parser.add_argument(
        "--data_dir", type=str, default="./Raw_data",
        help="Directory of SemEval-2014 raw XML files (default: ./Raw_data)"
    )
    parser.add_argument(
        "--domain", type=str, default="restaurant",
        choices=["restaurant", "laptop", "all"],
        help="Dataset domain (default: restaurant)"
    )
    parser.add_argument(
        "--split", type=str, default="train",
        choices=["train", "test", "all"],
        help="Data split (default: train)"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Generate all datasets (restaurant + laptop, train + test)"
    )

    # Generation configuration
    parser.add_argument(
        "--output_dir", type=str, default="./output",
        help="Output directory for results (default: ./output)"
    )
    parser.add_argument(
        "--max_tokens", type=int, default=512,
        help="Maximum number of tokens per generation (default: 512)"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Generation temperature"
    )
    parser.add_argument(
        "--interval", type=float, default=1.0,
        help="Interval between API requests in seconds, to avoid rate limits "
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Maximum number of samples to process per split (debug use)"
    )

    #  Debug mode
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Debug mode: only print prompts, do not call the API"
    )

    return parser.parse_args()


def run_generation(
    generator: LLMGenerator,
    data_dir: str,
    domain: str,
    split: str,
    max_samples: int = None,
) -> dict:

    domain_split_map = {
        ("restaurant", "train"): "Restaurants_Train_v2.xml",
        ("restaurant", "test"):  "Restaurants_Test_Gold.xml",
        ("laptop",     "train"): "Laptops_Train_v2.xml",
        ("laptop",     "test"):  "Laptops_Test_Gold.xml",
    }
    xml_file = domain_split_map[(domain, split)]
    xml_path = str(Path(data_dir) / xml_file)

    samples = load_semeval2014(xml_path, domain=domain, split=split)

    # Polarity distribution
    dist = get_polarity_distribution(samples)
    logger.info(f"Data distribution: {domain}-{split}: {json.dumps(dist, ensure_ascii=False)}")

    if max_samples is not None:
        samples = samples[:max_samples]
        logger.info(f"[Debug] only processing the first {max_samples} samples")

    # generation
    results = generator.generate_batch(
        samples=samples,
        domain=domain,
        split=split,
        dry_run=generator.dry_run if hasattr(generator, "dry_run") else False,
    )

    if not results:
        return {}

    # Save results
    generator.save_results(results, domain=domain, split=split)

    # Analyze results
    results_dicts = [r if isinstance(r, dict) else r.to_dict() for r in results]
    analysis = LLMGenerator.analyze_results(results_dicts)
    logger.info(f"[Analysis] {domain}-{split}: {json.dumps(analysis, ensure_ascii=False)}")

    return analysis


def main():
    args = parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prompt_mode = PromptMode(args.mode)
    generator = LLMGenerator(
        model_name=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        output_dir=args.output_dir,
        prompt_mode=prompt_mode,
        n_shots=args.n_shots,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        request_interval=args.interval,
        data_dir=args.data_dir,
        dry_run=args.dry_run,
    )

    if args.all:
        tasks = [
            ("restaurant", "train"),
            ("restaurant", "test"),
            ("laptop",     "train"),
            ("laptop",     "test"),
        ]
    else:
        domains = ["restaurant", "laptop"] if args.domain == "all" else [args.domain]
        splits  = ["train", "test"]       if args.split  == "all" else [args.split]
        tasks   = [(d, s) for d in domains for s in splits]

    n_shots_display = args.n_shots if args.n_shots is not None else "all"
    logger.info(f"model={args.model} | mode={args.mode} | "
                f"few-shot={n_shots_display}-shot")

    generator.dry_run = args.dry_run

    all_analysis = {}
    for domain, split in tasks:
        analysis = run_generation(generator, args.data_dir, domain, split, args.max_samples)
        if not args.dry_run:
            all_analysis[f"{domain}_{split}"] = analysis

    # Save summary statistics
    if all_analysis:
        summary_path = Path(args.output_dir) / "generation_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(all_analysis, f, ensure_ascii=False, indent=2)
        logger.info(f"\n statistics saved to: {summary_path}")
        print("Generation complete. Per-dataset statistics:")
        print(json.dumps(all_analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
