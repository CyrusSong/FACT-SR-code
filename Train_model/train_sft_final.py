"""
training
"""

import json
import logging
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

from sft_config import SFTConfig
from sft_dataset import SFTDataset, SFTDataCollator
from sft_losses import FaithfulnessMultiLoss
from sft_evaluate import evaluate_generation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def get_base_model_from_peft(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def has_nan_gradients(model, multi_loss) -> bool:
    for name, param in model.named_parameters():
        if param.grad is not None and torch.isnan(param.grad).any():
            return True
    for name, param in multi_loss.named_parameters():
        if param.grad is not None and torch.isnan(param.grad).any():
            return True
    return False


def has_any_gradients(model, multi_loss) -> bool:
    for param in model.parameters():
        if param.grad is not None:
            return True
    for param in multi_loss.parameters():
        if param.grad is not None:
            return True
    return False


def load_base_model(config: SFTConfig, device: torch.device):
    """Load the base model; supports BF16 / gradient checkpointing / LoRA"""
    dtype = torch.bfloat16 if config.bf16 else torch.float32
    logger.info(f" loading backbone {config.model_name} (dtype={dtype})")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        config.model_name, torch_dtype=dtype,
    )

    #  Gradient Checkpointing
    if config.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        logger.info(" Gradient checkpointing enabled")

    #  LoRA wrap
    if config.use_lora:
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except ImportError:
            raise ImportError("LoRA requires the peft library")

        if config.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())

    model.to(device)
    return model, get_base_model_from_peft(model)


def parse_args():
    parser = argparse.ArgumentParser(description="Training")
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--train_data", type=str, default=None)
    parser.add_argument("--eval_data", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./sft_output_final")
    parser.add_argument("--best_model_dir", type=str, default=None)
    parser.add_argument("--target_epoch", type=int, required=True,
                        help="target number of epochs for full training")
    parser.add_argument("--cv_result", type=str, default=None,
                        help="optional: path to a CV result file to record in the final config")
    parser.add_argument("--schedule_total_epochs", type=int, required=True,
                        help="total epochs planned by the LR scheduler  match the CV exploration run). ")
    # Training hyperparameters
    parser.add_argument("--num_epochs", type=int, default=None,
                        help="the final number of training epochs is controlled by target_epoch")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    # Precision switches
    parser.add_argument("--fp16", action="store_true", default=None)
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true", default=None,
                        help="enable BF16 mixed precision (XXL)")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=None,
                        help="enable gradient checkpointing (XXL)")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    # Loss weights
    parser.add_argument("--alpha_exp", type=float, default=None)
    parser.add_argument("--alpha_pre", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--label_weight", type=float, default=None)
    parser.add_argument("--eval_max_new_tokens", type=int, default=None)
    parser.add_argument("--eval_num_beams", type=int, default=None)
    # Ablation switches
    parser.add_argument("--no_pre", action="store_true")
    parser.add_argument("--no_entail", action="store_true")
    parser.add_argument("--no_ground", action="store_true")
    parser.add_argument("--no_excl", action="store_true")
    parser.add_argument("--no_label_weight", action="store_true")
    # AWL
    parser.add_argument("--use_task_awl", action="store_true")
    parser.add_argument("--awl_mode", type=str, default=None,
                        choices=["si", "standard"],
                        help="AWL mode: si=SI-AWL(default), standard=AWL")
    parser.add_argument("--awl_lr", type=float, default=None)
    parser.add_argument("--awl_init_sigma2", type=float, default=None)
    parser.add_argument("--awl_ema_momentum", type=float, default=None)
    parser.add_argument("--awl_ema_floor", type=float, default=None)
    # LoRA
    parser.add_argument("--use_lora", action="store_true", help="LoRA fine-tuning")
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--lora_target_modules", type=str, nargs="+", default=None,
                        help="list of LoRA target modules, e.g.: q k v o wi_0 wi_1 wo")
    args = parser.parse_args()

    config = SFTConfig()
    for key, value in vars(args).items():
        if value is not None and hasattr(config, key):
            setattr(config, key, value)

    if args.no_pre:
        config.alpha_pre = 0.0
    if args.no_entail:
        config.beta = 0.0
    if args.no_ground:
        config.delta = 0.0
    if args.no_excl:
        config.lam = 0.0
    if args.no_label_weight:
        config.label_weight = 0.0
    if args.no_fp16:
        config.fp16 = False

    cv_info = None
    if args.cv_result:
        with open(args.cv_result, "r", encoding="utf-8") as f:
            cv_info = json.load(f)

    if min(config.batch_size, config.eval_batch_size, config.gradient_accumulation_steps) < 1:
        parser.error("Batch sizes and gradient accumulation must be positive.")
    target_epoch = args.target_epoch

    schedule_total_epochs = args.schedule_total_epochs
    if not 1 <= target_epoch <= schedule_total_epochs:
        parser.error(
            f"--target_epoch ({target_epoch}) must be between 1 and --schedule_total_epochs ({schedule_total_epochs})"
        )

    return config, args, target_epoch, schedule_total_epochs, cv_info


def train(config: SFTConfig, args, target_epoch: int, schedule_total_epochs: int, cv_info: dict = None):
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        logger.info(f" GPU: {torch.cuda.get_device_name(0)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = Path(args.best_model_dir or (args.output_dir + "/best_model"))
    best_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration
    train_config = {
        **vars(config),
        "target_epoch": target_epoch,
        "schedule_total_epochs": schedule_total_epochs,
        "cv_info": cv_info,
        "mode": "full_train_with_cv_epoch",
    }
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(train_config, f, indent=2, ensure_ascii=False)

    #  Load model (BF16 / LoRA / gradient checkpointing)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model, base_for_config = load_base_model(config, device)
    encoder_hidden_dim = base_for_config.config.d_model

    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_total = sum(p.numel() for p in model.parameters())
    logger.info(
        f" d_model={encoder_hidden_dim}, "
        f" trainable parameters: {num_trainable/1e6:.2f}M / total parameters: {num_total/1e6:.2f}M"
    )

    # Load data
    train_dataset = SFTDataset(
        data_path=config.train_data, tokenizer=tokenizer,
        max_input_length=config.max_input_length,
        max_target_length=config.max_target_length,
    )
    test_dataset = SFTDataset(
        data_path=config.eval_data, tokenizer=tokenizer,
        max_input_length=config.max_input_length,
        max_target_length=config.max_target_length,
    )
    logger.info(f" training set={len(train_dataset)} | test set={len(test_dataset)}")

    collator = SFTDataCollator(tokenizer=tokenizer)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        collate_fn=collator, num_workers=0 if device.type == "cpu" else 2, pin_memory=device.type == "cuda", drop_last=True,
    )

    #  Loss function
    multi_loss = FaithfulnessMultiLoss(
        tokenizer=tokenizer,
        alpha_exp=config.alpha_exp, alpha_pre=config.alpha_pre,
        beta=config.beta, delta=config.delta, lam=config.lam,
        label_weight=config.label_weight,
        entail_gen_weight=config.entail_gen_weight,
        entail_cls_weight=config.entail_cls_weight,
        entail_hidden_dim=config.entail_hidden_dim,
        ground_layer_idx=config.ground_layer_idx,
        ground_entropy_margin=config.ground_entropy_margin,
        excl_margin=config.excl_margin,
        excl_temperature=config.excl_temperature,
        encoder_hidden_dim=encoder_hidden_dim,
        use_task_awl=config.use_task_awl,
        awl_mode=config.awl_mode,
        awl_init_sigma2=config.awl_init_sigma2,
        awl_ema_momentum=config.awl_ema_momentum,
        awl_ema_floor=config.awl_ema_floor,
    ).to(device)

    # logger.info(
    #     f"alpha_exp={config.alpha_exp} | alpha_pre={config.alpha_pre} | "
    #     f"beta={config.beta} | delta={config.delta} | lam={config.lam} | "
    #     f"AWL={config.awl_mode if config.use_task_awl else 'disabled'}"
    # )

    #  Optimizer
    model_trainable = get_trainable_params(model)

    if config.use_task_awl:
        awl_params = list(multi_loss.log_sigma2.parameters())
        awl_param_ids = set(id(p) for p in awl_params)
        other_loss_params = [p for p in multi_loss.parameters()
                             if id(p) not in awl_param_ids]
        param_groups = [
            {"params": model_trainable + other_loss_params,
             "lr": config.learning_rate, "weight_decay": config.weight_decay},
            {"params": awl_params, "lr": config.awl_lr, "weight_decay": 0.0},
        ]
        optimizer = AdamW(param_groups)
        # logger.info(f" model lr={config.learning_rate}, AWL lr={config.awl_lr}")
    else:
        all_params = model_trainable + list(multi_loss.parameters())
        optimizer = AdamW(all_params, lr=config.learning_rate,
                          weight_decay=config.weight_decay)

    steps_per_epoch = len(train_loader) // config.gradient_accumulation_steps
    if steps_per_epoch < 1:
        raise ValueError("Training split is too small for the batch size and gradient accumulation.")
    total_steps = steps_per_epoch * schedule_total_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    use_bf16 = config.bf16 and device.type == "cuda"
    use_fp16 = config.fp16 and device.type == "cuda" and not use_bf16

    if use_bf16:
        amp_dtype = torch.bfloat16
        scaler = None
        logger.info(" BF16 mixed precision enabled (no GradScaler)")
    elif use_fp16:
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda")
        logger.info(" FP16 mixed precision enabled (with GradScaler)")
    else:
        amp_dtype = None
        scaler = None
        logger.info(" AMP: FP32")

    log_file = output_dir / "training_log.jsonl"
    global_step = 0
    nan_skip_count = 0

    for epoch in range(target_epoch):
        model.train()
        multi_loss.train()

        epoch_stats = {
            "total": 0, "exp": 0, "pre": 0, "entail": 0, "ground": 0, "excl": 0,
            "label_acc": 0, "pred_acc": 0, "entail_acc": 0, "count": 0,
        }

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{target_epoch}",
                     leave=True, dynamic_ncols=True)

        for step, batch in enumerate(pbar):
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    loss_dict = multi_loss(model, batch)
            else:
                loss_dict = multi_loss(model, batch)

            loss = loss_dict["total_loss"] / config.gradient_accumulation_steps
            if not torch.isfinite(loss).item():
                nan_skip_count += 1
                optimizer.zero_grad()
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % config.gradient_accumulation_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)

                if has_nan_gradients(model, multi_loss):
                    nan_skip_count += 1
                    optimizer.zero_grad()
                    if scaler:
                        scaler.update()
                    global_step += 1
                    continue

                if not has_any_gradients(model, multi_loss):
                    nan_skip_count += 1
                    optimizer.zero_grad()
                    if scaler:
                        scaler.update()
                    logger.warning(f"[Step {global_step}] no valid gradients detected")
                    global_step += 1
                    continue

                torch.nn.utils.clip_grad_norm_(
                    get_trainable_params(model) + list(multi_loss.parameters()),
                    config.max_grad_norm,
                )

                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                pbar.set_postfix({
                    "loss": f"{loss_dict['total_loss'].item():.3f}",
                    "exp": f"{loss_dict['exp_loss'].item():.3f}",
                    "l_acc": f"{loss_dict['label_acc'].item():.3f}",
                })

                if global_step % config.logging_steps == 0:
                    log_entry = {
                        "step": global_step, "epoch": epoch + 1,
                        "lr": round(scheduler.get_last_lr()[0], 8),
                        "total_loss": round(loss_dict["total_loss"].item(), 4),
                        "exp_loss": round(loss_dict["exp_loss"].item(), 4),
                        "pre_loss": round(loss_dict["pre_loss"].item(), 4),
                        "entail_loss": round(loss_dict["entail_loss"].item(), 4),
                        "ground_loss": round(loss_dict["ground_loss"].item(), 4),
                        "excl_loss": round(loss_dict["excl_loss"].item(), 4),
                        "label_acc": round(loss_dict["label_acc"].item(), 4),
                        "pred_acc": round(loss_dict["pred_acc"].item(), 4),
                        "entail_acc": round(loss_dict["entail_acc"].item(), 4),
                        "nan_skips": nan_skip_count,
                    }
                    if config.use_task_awl and "awl_weights" in loss_dict:
                        log_entry["awl_weights"] = loss_dict["awl_weights"]
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

            # statistics
            for key in ["total", "exp", "pre", "entail", "ground", "excl"]:
                k = f"{key}_loss" if key != "total" else "total_loss"
                epoch_stats[key] += loss_dict[k].item()
            epoch_stats["label_acc"] += loss_dict["label_acc"].item()
            epoch_stats["pred_acc"] += loss_dict["pred_acc"].item()
            epoch_stats["entail_acc"] += loss_dict["entail_acc"].item()
            epoch_stats["count"] += 1

        n = max(epoch_stats["count"], 1)
        logger.info(
            f"[Epoch {epoch+1}/{target_epoch}] "
            f"total={epoch_stats['total']/n:.4f} | "
            f"exp={epoch_stats['exp']/n:.4f} | "
            f"pre={epoch_stats['pre']/n:.4f} | "
            f"entail={epoch_stats['entail']/n:.4f} | "
            f"ground={epoch_stats['ground']/n:.4f} | "
            f"excl={epoch_stats['excl']/n:.4f} | "
            f"label_acc={epoch_stats['label_acc']/n:.3f} | "
            f"pred_acc={epoch_stats['pred_acc']/n:.3f}"
        )
        if config.use_task_awl:
            w = multi_loss.get_learned_weights()
            logger.info(
                f"[Epoch {epoch+1} AWL] "
                + " | ".join(f"{k}={v:.4f}" for k, v in w.items())
            )

    #  Save model
    logger.info(f"\n[save model] -> {best_dir}")
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    torch.save(
        multi_loss.entail_loss_fn.classifier.state_dict(),
        best_dir / "entail_classifier.pt",
    )
    if config.use_task_awl:
        torch.save(
            {name: p.data for name, p in multi_loss.log_sigma2.items()},
            best_dir / "awl_log_sigma2.pt",
        )

    #  Test set evaluation
    logger.info(f"\n[test set evaluation]")

    _saved_use_cache = getattr(base_for_config.config, "use_cache", True)
    try:
        base_for_config.config.use_cache = True
        test_metrics = evaluate_generation(
            model=model, tokenizer=tokenizer, eval_dataset=test_dataset,
            max_new_tokens=config.eval_max_new_tokens,
            num_beams=config.eval_num_beams,
            batch_size=config.eval_batch_size,
            save_path=str(output_dir / "test_eval_results.jsonl"),
        )
    finally:
        base_for_config.config.use_cache = _saved_use_cache

    logger.info(f"\n[test set results]\n{json.dumps(test_metrics, ensure_ascii=False, indent=2)}")

    #  Save results
    final_report = {
        "target_epoch": target_epoch,
        "schedule_total_epochs": schedule_total_epochs,
        "use_lora": config.use_lora,
        "nan_skips": nan_skip_count,
        "test": test_metrics,
    }
    if config.use_task_awl:
        final_report["final_awl_weights"] = multi_loss.get_learned_weights()
    if config.use_lora:
        final_report["lora_config"] = {
            "r": config.lora_r, "alpha": config.lora_alpha,
            "dropout": config.lora_dropout, "targets": config.lora_target_modules,
        }

    with open(output_dir / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)

    model_desc = f"LoRA r={config.lora_r}" if config.use_lora else "Full FT"
    test_summary = {
        "dataset": Path(config.eval_data).stem,
        "target_epoch": target_epoch,
        "schedule_total_epochs": schedule_total_epochs,
        "use_lora": config.use_lora,
        # Main metrics
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_parse_rate": test_metrics["parse_rate"],
        "test_per_class": test_metrics["per_class"],
        # Rationale generation quality
        "test_rationale_generation": test_metrics.get("rationale_generation", {}),
        # Hallucination metrics
        "test_shr": test_metrics["hallucination"]["shr"],
        "test_mapa": test_metrics["hallucination"]["mapa"],
    }
    with open(output_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(test_summary, f, ensure_ascii=False, indent=2)

    logger.info(
        f"  test: Acc={test_metrics['accuracy']:.4f} | "
        f"  F1={test_metrics['macro_f1']:.4f} | "
        f"  hallucination metrics: SHR={test_metrics['hallucination']['shr']} | "
        f"  MAPA={test_metrics['hallucination']['mapa']}\n"
        f"  NaN skipped: {nan_skip_count}\n"
        f"\n  result files:\n"
        f"    {output_dir / 'test_results.json'}\n"
        f"    {output_dir / 'test_eval_results.jsonl'}\n"
        f"    {output_dir / 'final_metrics.json'}"
    )


if __name__ == "__main__":
    config, args, target_epoch, schedule_total_epochs, cv_info = parse_args()
    train(config, args, target_epoch, schedule_total_epochs, cv_info)
