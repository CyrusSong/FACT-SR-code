# FACT-SR

**Scale-Invariant Multi-Task Learning for Faithful Aspect-Based Sentiment Reasoning**

FACT-SR predicts the sentiment toward a specified aspect of a review and generates a three-hop rationale. A sentence can praise a laptop’s keyboard and criticize its battery. The model must explain the polarity of the requested aspect while keeping evidence about the other aspect separate.

本仓库提供面向方面级情感分析的理据构建、Flan-T5 多任务训练与推理代码，以及在 SemEval-2014 Restaurant 和 Laptop 上的分类与理据诊断结果。

## Method

1. **Build rationale supervision.** A teacher identifies the target aspect, explains the opinion about it, and predicts a polarity. The construction pipeline checks agreement with the gold label, masks the polarity in the final hop, and asks the verifier to recover it. Depending on label agreement and sufficiency, examples are retained, rewritten and verified again, or exported for human review. The primary teacher setting used DeepSeek-V3.2. [Construction code and examples](Faithful_rationale_construction/README.md)
2. **Train one student on three input streams.** Explain generates the rationale, Predict generates the aspect polarity, and Entail recovers polarity from masked intermediate reasoning. The five objectives combine explanation generation, polarity prediction, polarity recovery, a hinge penalty on attention entropy, and a contrastive loss on aspect representations. SI-AWL uses exponential moving averages to normalize loss scales and learns bounded task weights. [Training and inference](Train_model/README.md) · [Objective definitions](Train_model/sft_losses.py)
3. **Evaluate classifications and rationales.** The Flan-T5 evaluator computes classification metrics, the neutral-class sentiment hallucination rate (SHR), and multi-aspect polarity accuracy (MAPA). The study additionally used NLI-Align for agreement between a rationale’s intermediate steps and the model’s final prediction, and MiniCheck and AlignScore for source support. This release includes the corresponding diagnostic results. [Evaluation code](Train_model/sft_evaluate.py) · [Results and provenance](results/README.md)

## Classification results

Macro-F1 (%), DeepSeek-supervised FACT-SR. Each arrow runs from the indicated control to the full method. The difference is in percentage points.

| Backbone | Control | Restaurant | Laptop |
| --- | --- | ---: | ---: |
| Flan-T5 250M | Label-only Vanilla SFT | 78.54 → **85.12** (+6.58) | 77.84 → **80.17** (+2.33) |
| Flan-T5 11B | Label-only Vanilla SFT | 84.97 → **89.24** (+4.27) | 81.38 → **85.22** (+3.84) |
| Qwen2.5-7B-Instruct | Same checked rationales, three constraints disabled | 83.35 → **87.11** (+3.76) | 80.63 → **83.99** (+3.36) |

The Flan-T5 rows reproduce the study’s table. The archived 250M Laptop Vanilla SFT predictions give 77.59 Macro-F1 when rescored, compared with 77.84 in that table. An instance-level export for the 250M Restaurant Vanilla SFT run was unavailable. Both Qwen differences were verified from archived predictions. The executable student in this repository is Flan-T5. The Qwen row documents the separately evaluated decoder-only adaptation. [Result tables and audit](results/README.md)

The ten prediction-backed rows can be recomputed from their public confusion matrices with the Python standard library.

```bash
python tools/verify_results.py
```

## Quick start

Use Python 3.12 for the student environment. From the repository root, install the student dependencies, then run the training CLI. Teacher generation uses an OpenAI-compatible endpoint and has a separate requirements file.

```bash
python -m pip install -r requirements-training.txt
python Train_model/train_sft_final.py --help
python Train_model/inference_sft.py --help
```

| To do this | Start here |
| --- | --- |
| Exercise the rationale pipeline on an original synthetic example | [Teacher quick start](Faithful_rationale_construction/README.md) |
| Obtain the benchmark and inspect the four local JSONL splits | [Data preparation and split manifest](data/README.md) |
| Select an epoch on the training split, fine-tune a student, and run inference | [Student quick start](Train_model/README.md) |
| Check which metrics were recomputed from archived predictions | [Evaluation records](results/README.md) |

The public scripts were exercised with a mock teacher endpoint and a tiny randomly initialized T5 on CPU, including grouped cross-validation, LoRA and full fine-tuning, saving, reloading and inference. The benchmark scores in the table come from the historical experiments.

## Data and license

The MIT license covers the code and original examples. Obtain the SemEval benchmark under its provider’s terms. The repository includes synthetic examples, split counts and fingerprints for checking locally held files. [MIT license](LICENSE) · [SemEval-2014 Task 4 data and tools](https://alt.qcri.org/semeval2014/task4/index.php?id=data-and-tools) · [Task paper](https://aclanthology.org/S14-2004/)
