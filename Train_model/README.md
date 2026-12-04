# Student training and inference

Run the commands below from the repository root. This example uses the Restaurant split and Flan-T5-Base. The student accepts a Hugging Face model ID or a local model directory. For offline execution, use a local model and tokenizer.

## Environment and inputs

The student code was smoke-tested with Python 3.12, PyTorch 2.9.1 and Transformers 4.57.3. Install the PyTorch build for your hardware, then install the remaining dependencies.

```bash
python -m pip install -r requirements-training.txt
```

The original Base environment list contains an invalid NumPy pin and a PyTorch release predating the AMP calls in this code. Both hardware-specific requirement files retain the original version strings as comments and install the smoke-tested stack. Exact historical environments are unverified. Full-precision CPU runs use the default settings. On CUDA, `--fp16` enables autocast and gradient scaling. `--bf16` loads BF16 backbone weights and uses BF16 autocast on a supported GPU. `--gradient_checkpointing` trades compute for activation memory. The XXL recipe uses LoRA, BF16 and gradient checkpointing.

Prepare UTF-8 JSONL files under `Groundtruth_data/` or supply paths explicitly. Training expects one aspect instance per record with `text`, `aspect_term`, `gold_polarity` and `rationale`. Valid polarities are `positive`, `negative` and `neutral`. Provide zero-based character offsets `aspect_from` and `aspect_to` (end exclusive) when available. The reader also recognizes the archived spelling `aspect_form`. Optional `hops.hop1` and `hops.hop2` provide supervision for entailment. Inference requires only the text and target aspect.

## Cross-validation and final training

Cross-validation reads only the training JSONL. It keeps all aspects of each identical stripped sentence together and stratifies the sentence groups by majority polarity. Each `fold_*_metrics.json` contains the validation results by epoch. The Restaurant example uses the archived Base recipe of 50 CV epochs, a 100-epoch scheduler, 10 folds and a final training length of 37 epochs. For new data, select the final epoch using validation metrics.

```bash
python Train_model/cv_find_epoch.py --model_name google/flan-t5-base --train_data Groundtruth_data/restaurant_train_ground_truth_final.jsonl --n_folds 10 --num_epochs 50 --scheduler_num_epochs 100 --batch_size 16 --learning_rate 3e-4 --use_lora --lora_r 64 --lora_alpha 128 --lora_dropout 0.1 --use_task_awl --output_dir runs/restaurant-cv
python Train_model/train_sft_final.py --model_name google/flan-t5-base --train_data Groundtruth_data/restaurant_train_ground_truth_final.jsonl --eval_data Groundtruth_data/restaurant_test_ground_truth_final.jsonl --target_epoch 37 --schedule_total_epochs 100 --batch_size 16 --learning_rate 3e-4 --use_lora --lora_r 64 --lora_alpha 128 --lora_dropout 0.1 --use_task_awl --output_dir runs/restaurant-final
```

Omit `--use_lora` to train all backbone parameters. `--use_task_awl` defaults to scale-invariant automatic weighting. The final script saves the fixed-epoch checkpoint under `best_model/`, then evaluates it on the supplied test file. `test_eval_results.jsonl` records per-example outputs, and `test_results.json` and `final_metrics.json` contain aggregate metrics. In the archived data, each domain has one test instance that matches a training instance on text, aspect, offsets and label. The published split sizes include those records.

## Inference

```bash
python Train_model/inference_sft.py --model_dir runs/restaurant-final/best_model --text "The soup was excellent." --aspect soup --asp_from 4 --asp_to 8
python Train_model/inference_sft.py --model_dir runs/restaurant-final/best_model --input_file Groundtruth_data/restaurant_test_ground_truth_final.jsonl --output_file runs/restaurant-final/predictions.jsonl
```

The loader recognizes PEFT adapters and full checkpoints. Pass `--base_model` with the matching ID or path when an adapter points to a moved backbone. The standalone predictor now shares the evaluation decoder. It uses the label parsed from Explain first, then uses Predict if parsing fails, following the archived evaluation protocol. The earlier standalone script used only Explain. Both paths keep the raw outputs. A label-only explanation triggers a retry, followed by a marked template if needed. Retrying the explanation leaves the chosen polarity unchanged. The batch output includes `raw_rationale`, `raw_predict`, `rationale_source` and `predicted_polarity`. `rationale_source` is one of `model`, `retry` or `template_fallback`.

## Verification scope

An offline CPU run with a randomly initialized one-layer T5 and synthetic examples completed two-fold CV, full fine-tuning, LoRA training, checkpoint reload and batch inference. Each final run produced three predictions identical to its training-time evaluation for polarity, raw Predict output and saved explanation. Both runs recorded zero skipped non-finite steps. The paper-scale benchmark results come from the archived experiments.

