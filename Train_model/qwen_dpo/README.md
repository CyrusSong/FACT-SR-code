# Qwen FACT-SR and LoRA-DPO

This module trains `Qwen/Qwen2.5-7B-Instruct` to predict aspect polarity and generate a three-hop explanation. The Explain stream compares two explanations that reach the same correct polarity but cite evidence for different aspects. The Predict stream compares a gold polarity with an actual error from the initial teacher. Each domain uses its own reference adapter and preference file.

Run the commands from the repository root. Install the PyTorch build for your GPU and the student dependencies. The default configuration uses BF16 LoRA on one CUDA device, rank 64, a DPO learning rate of `5e-6` and `beta=0.1`. Model commands accept `--model` for a local snapshot, `--config` for a different training configuration and `--seed` for a training seed. [Default configuration](qwen7b.json)

```bash
python -m pip install -r requirements-training.txt
python -m Train_model.qwen_dpo --help
```

## Prepare local inputs

Place the four checked JSONL files named `{restaurant,laptop}_{train,test}_ground_truth_final.jsonl` under `Groundtruth_data/`. Each aspect has a sentence ID, review text, aspect term, character offsets and gold polarity. Training rows also carry the checked `rationale`. The split groups identical normalized sentences across domains, excludes training sentences present in the official tests and reserves a development fold within each training stratum. [FACT-SR data preparation](../../data/README.md)

```bash
python -m Train_model.qwen_dpo prepare --source Groundtruth_data --out runs/qwen-data
```

The commands below use Restaurant. For Laptop use the `laptop` split, the corresponding teacher and preference files, and a separate adapter directory. Existing domain folds and prepared preference files can be passed straight to training.

## Build preferences

To propose evidence swaps, provide the local TOWE `14res/train.tsv` or `14lap/train.tsv`. Candidates pair different, nonoverlapping opinion spans from same-polarity aspects in one sentence. Review each proposed pair against its text and character offsets. Set `approved` to the JSON boolean `true` when the chosen evidence supports the target and the alternative evidence belongs to its peer. [TOWE annotation format and data](https://github.com/NJUNLP/TOWE/tree/88fd9f045ccfb52fd6fc29c2e54d7fda8e0f79aa/data)

```bash
python -m Train_model.qwen_dpo candidates --train runs/qwen-data/restaurant/train.jsonl --towe-train path/to/TOWE/data/14res/train.tsv --out runs/restaurant-review.jsonl
python -m Train_model.qwen_dpo pairs --train runs/qwen-data/restaurant/train.jsonl --reviewed runs/restaurant-review.jsonl --raw-teacher path/to/restaurant_initial_train.jsonl --out runs/restaurant-pairs.jsonl
```

`--reviewed` also accepts a local file of already adjudicated answers with `id`, `chosen` and `rejected`. For such a file, omitting `approved` marks it as preapproved. Both answers must have the training target's three-hop conclusion and gold polarity. `--raw-teacher` reads the initial teacher JSONL with `sentence_id`, `text`, `aspect_term`, `aspect_from`, `aspect_to`, `gold_polarity` and `rationale`. It matches training targets by sentence, span and label, then extracts only an actual wrong polarity when the checked answer gives the correct polarity.

The builder accepts either input source or both. It retains one pair per target, prioritizes reviewed explanations on overlap, and samples equal numbers per gold class without replacement. Pass `--unbalanced` to retain all eligible pairs, including when some polarities have no pairs. Each training pair records the target ID, prompt, chosen and rejected text, gold polarity and source.

## Train and generate

If you already have a FACT-SR causal LoRA adapter for the same Qwen backbone and prompts, pass its directory to `train --reference`. To build the reference from the base model, run the multi-task cold start. It selects a checkpoint on development Macro-F1, then runs the shared Explain SFT stage. The decoder uses the character span of the final polarity for its extra supervision and causal attention over source tokens for grounding.

```bash
python -m Train_model.qwen_dpo cold-start --train runs/qwen-data/restaurant/train.jsonl --dev runs/qwen-data/restaurant/dev.jsonl --out runs/restaurant-cold
python -m Train_model.qwen_dpo train --train runs/qwen-data/restaurant/train.jsonl --pairs runs/restaurant-pairs.jsonl --reference runs/restaurant-cold/reference --out runs/restaurant-dpo
python -m Train_model.qwen_dpo generate --adapter runs/restaurant-dpo --input runs/qwen-data/restaurant/test.jsonl --out runs/restaurant-generations.jsonl
```

`train` starts the policy at the reference adapter and caches that reference's completion log-probability differences before the first update. The response and EOS contribute to the loss. Epoch checkpoints allow the same training command to resume after interruption. Use separate output directories for different methods, inputs or training seeds.

| `--method` | Update |
| --- | --- |
| `dpo` (default) | DPO on the selected preferences |
| `chosen-sft` | Supervised training on the same prompts and chosen answers |
| `label-flip-dpo` | For an Explain pair, replace only the final class in the chosen explanation. Predict pairs retain the observed wrong teacher class |
| `dpo-nll` | DPO plus chosen-answer token NLL, with `chosen_nll_weight` defaulting to 1 |

For a controlled comparison of evidence swaps with wrong-label negatives, add `--evidence-only` to **both** training commands and use the same reference, seed and pair file. For new inference inputs, provide one JSON object per line with `text`, `aspect_term`, and optional `id`. Supply `aspect_from` and `aspect_to` for repeated mentions. Generation returns the first greedy explanation, the parsed final polarity and a three-hop format flag for each input.

## Run an anonymous comparison

Generate the same test targets with DPO and with the chosen-SFT control. The `blind` command compares full-test classifications and prepares a randomized packet for explanation review. Give reviewers only `review.jsonl`. Each distinct answer for a target appears once, with its source sentence and target span. By default the packet draws up to 40 targets per domain, one per sentence. Use `--manifest` to reuse a local file of frozen target IDs.

```bash
python -m Train_model.qwen_dpo blind --test runs/qwen-data/restaurant/test.jsonl --control runs/restaurant-control-generations.jsonl --dpo runs/restaurant-generations.jsonl --out runs/restaurant-review
python -m Train_model.qwen_dpo score --key runs/restaurant-review/private/key.jsonl --decisions runs/restaurant-review/adjudicated.jsonl
```

For a two-domain comparison, pass both domain files to each of `--test`, `--control` and `--dpo`. Save a copy of the completed packet as `adjudicated.jsonl`. Each answer needs a reason and one verdict: `supported` for evidence that supports the target, `wrong_aspect` for borrowing another aspect's evidence, `unsupported` for a substantive mismatch with the source, `uninformative` for a bare assertion, or `uninterpretable` for an unreadable answer. The joint endpoint requires both a correct generated label and supported evidence. The scorer returns domain counts, the domain-equal difference and a sentence-paired bootstrap interval.
