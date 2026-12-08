"""Run Qwen FACT-SR and LoRA-DPO from the repository root."""
import argparse
import json
from pathlib import Path
import random

from .data import parse_output, prepare, prompt, read_fold, read_jsonl, write_jsonl
from .preferences import build_pairs, evidence_candidates, training_pairs


DEFAULT_CONFIG = Path(__file__).with_name("qwen7b.json")
METHODS = {"dpo": "hard", "chosen-sft": "chosen", "label-flip-dpo": "easy", "dpo-nll": "anchored"}


def model_options(parser):
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Model and optimizer JSON")
    parser.add_argument("--model", help="Override the backbone with a compatible model ID or local snapshot")
    parser.add_argument("--seed", type=int, help="Override the training seed")


def settings(args):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.model:
        cfg["model"] = args.model
    if Path(cfg["model"]).is_dir():
        cfg["model"] = str(Path(cfg["model"]).resolve())
    if args.seed is not None:
        cfg["seed"] = args.seed
    return cfg


def available_output(path, inputs):
    if any(p is not None and p.resolve() == path.resolve() for p in inputs):
        raise ValueError("Output would overwrite an input file")
    if path.exists():
        raise FileExistsError(f"Choose a new output path: {path}")


def cold_start(cfg, train, dev, out):
    from .cold_start import fit_factsr
    from .training import train_stage
    if train[0]["domain"] != dev[0]["domain"] or {r["sentence_group"] for r in train}.intersection(
            r["sentence_group"] for r in dev):
        raise ValueError("Supply train and dev from disjoint sentences of the same domain")
    limit = cfg["dev_limit"]
    if limit > 0 and limit < len(dev):
        groups = {}
        for row in dev:
            groups.setdefault(row["sentence_group"], []).append(row)
        groups = list(groups.values())
        random.Random(cfg["data_seed"] + 1).shuffle(groups)
        dev = []
        for group in groups:
            dev.extend(group)
            if len(dev) >= limit:
                break
    multi = fit_factsr(cfg, train, dev, out / "multitask")
    if cfg["calibration_epochs"] == 0:
        return multi
    reference = out / "reference"
    common = dict(cfg, post_lr=cfg["calibration_lr"], post_epochs=cfg["calibration_epochs"],
                  post_grad_accum=cfg["grad_accum"])
    train_stage(common, "chosen", [dict(r, chosen=r["completion"]) for r in train], reference,
                reference=multi, dev_rows=dev)
    return reference


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    split = sub.add_parser("prepare", help="Prepare sentence-disjoint domain folds from checked JSONL files")
    split.add_argument("--source", type=Path, default=Path("Groundtruth_data"))
    split.add_argument("--out", type=Path, required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--dev-fraction", type=float, default=0.15)

    candidates = sub.add_parser("candidates", help="Propose same-polarity, cross-aspect evidence swaps for review")
    candidates.add_argument("--train", type=Path, required=True)
    candidates.add_argument("--towe-train", type=Path, required=True, help="Domain training TSV from TOWE")
    candidates.add_argument("--out", type=Path, required=True)
    candidates.add_argument("--seed", type=int, default=42)

    pairs = sub.add_parser("pairs", help="Combine reviewed explanations and original teacher errors")
    pairs.add_argument("--train", type=Path, required=True)
    pairs.add_argument("--reviewed", type=Path, help="Approved explanation preferences or annotated candidate file")
    pairs.add_argument("--raw-teacher", type=Path, help="Pre-correction teacher outputs from the domain training set")
    pairs.add_argument("--unbalanced", action="store_true", help="Keep all eligible pairs")
    pairs.add_argument("--out", type=Path, required=True)

    cold = sub.add_parser("cold-start", help="Train the FACT-SR multitask adapter and shared Explain reference")
    model_options(cold)
    cold.add_argument("--train", type=Path, required=True)
    cold.add_argument("--dev", type=Path, required=True)
    cold.add_argument("--out", type=Path, required=True)

    train = sub.add_parser("train", help="Train from a common causal SFT LoRA adapter")
    model_options(train)
    train.add_argument("--train", type=Path, required=True, help="Source domain training fold")
    train.add_argument("--pairs", type=Path, required=True)
    train.add_argument("--reference", type=Path, required=True, help="Starting SFT LoRA directory")
    train.add_argument("--method", choices=METHODS, default="dpo")
    train.add_argument("--evidence-only", action="store_true", help="Use only same-label explanation pairs")
    train.add_argument("--out", type=Path, required=True)

    gen = sub.add_parser("generate", help="Generate a three-hop rationale for each target")
    model_options(gen)
    gen.add_argument("--adapter", type=Path, required=True)
    gen.add_argument("--input", type=Path, required=True, help="JSONL with text and exact target aspect")
    gen.add_argument("--out", type=Path, required=True)

    blind = sub.add_parser("blind", help="Export anonymous DPO and control answers for aspect evidence review")
    blind.add_argument("--test", type=Path, nargs="+", required=True)
    blind.add_argument("--control", type=Path, nargs="+", required=True, help="Generation JSONL files")
    blind.add_argument("--dpo", type=Path, nargs="+", required=True, help="Generation JSONL files")
    blind.add_argument("--manifest", type=Path, help="Optional previously frozen target IDs")
    blind.add_argument("--per-domain", type=int, default=40)
    blind.add_argument("--seed", type=int, default=42)
    blind.add_argument("--out", type=Path, required=True)
    score = sub.add_parser("score", help="Score completed anonymous judgments against the matching private key")
    score.add_argument("--key", type=Path, required=True)
    score.add_argument("--decisions", type=Path, required=True)

    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.out, args.seed, args.dev_fraction)
    elif args.action == "candidates":
        available_output(args.out, [args.train, args.towe_train])
        write_jsonl(args.out, evidence_candidates(read_fold(args.train, "train"), args.towe_train, args.seed))
    elif args.action == "pairs":
        if not args.reviewed and not args.raw_teacher:
            cli.error("pairs requires --reviewed or --raw-teacher, or both")
        available_output(args.out, [args.train, args.reviewed, args.raw_teacher])
        data = build_pairs(read_fold(args.train, "train"), read_jsonl(args.reviewed) if args.reviewed else [],
                           read_jsonl(args.raw_teacher) if args.raw_teacher else [], balanced=not args.unbalanced)
        write_jsonl(args.out, data)
        print(f"Wrote {len(data)} training preferences to {args.out}")
    elif args.action == "cold-start":
        adapter = cold_start(settings(args), read_fold(args.train, "train"), read_fold(args.dev, "dev"), args.out)
        print(f"Reference adapter: {adapter}")
    elif args.action == "train":
        from .training import train_stage
        data = training_pairs(read_fold(args.train, "train"), read_jsonl(args.pairs), args.evidence_only,
                              easy=args.method == "label-flip-dpo")
        train_stage(settings(args), METHODS[args.method], data, args.out, reference=args.reference)
    elif args.action == "generate":
        from .training import generate_outputs
        available_output(args.out, [args.input])
        rows = read_jsonl(args.input)
        requests = [dict(id=r.get("id", i), prompt=prompt(r)) for i, r in enumerate(rows)]
        if len({r["id"] for r in requests}) != len(requests):
            cli.error("Input target IDs must be unique")
        answers = generate_outputs(settings(args), args.adapter, requests)
        records = []
        for row in answers:
            answer, = row["generations"]
            label, three_hops = parse_output(answer)
            records.append(dict(id=row["id"], rationale=answer, polarity=label, three_hops=three_hops))
        write_jsonl(args.out, records)
    elif args.action == "blind":
        from .review import export
        export(args.test, args.control, args.dpo, args.out, args.per_domain, args.seed, args.manifest)
    else:
        from .review import score
        print(json.dumps(score(args.key, args.decisions), indent=2))


if __name__ == "__main__":
    main()
