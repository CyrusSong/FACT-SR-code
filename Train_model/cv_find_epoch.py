"""
K-Fold cross validation 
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
from sft_dataset import (
    SFTDataset, SFTDataCollator, stratified_kfold,
)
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
    """base is frozen."""
    return [p for p in model.parameters() if p.requires_grad]


def get_base_model_from_peft(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def has_nan_gradients(model, multi_loss) -> bool:
    for param in model.parameters():
        if param.grad is not None and torch.isnan(param.grad).any():
            return True
    for param in multi_loss.parameters():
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


def load_model_for_fold(config: SFTConfig, device: torch.device):
    dtype = torch.bfloat16 if config.bf16 else torch.float32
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
        logger.info(
            f"[LoRA] r={config.lora_r}, alpha={config.lora_alpha}, "
            f"dropout={config.lora_dropout}, targets={config.lora_target_modules}"
        )
        logger.info(
            f"trainable parameters: {trainable/1e6:.2f}M / "
            f"total parameters: {total/1e6:.2f}M "
            f"({100*trainable/total:.3f}%)"
        )

    model.to(device)
    return model, get_base_model_from_peft(model)


def train_one_fold(
    fold_id: int,
    config: SFTConfig,
    train_dataset: SFTDataset,
    val_dataset: SFTDataset,
    tokenizer,
    device: torch.device,
    output_dir: Path,
) -> dict:
    logger.info(f" \n[Fold {fold_id+1}] training started")
    logger.info(f"  train samples={len(train_dataset)} | val samples={len(val_dataset)}")

    set_seed(config.seed + fold_id)
    model, base_for_config = load_model_for_fold(config, device)
    encoder_hidden_dim = base_for_config.config.d_model

    collator = SFTDataCollator(tokenizer=tokenizer)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        collate_fn=collator, num_workers=0 if device.type == "cpu" else 2, pin_memory=device.type == "cuda", drop_last=True,
    )

    multi_loss = FaithfulnessMultiLoss(
        tokenizer=tokenizer,
        alpha_exp=config.alpha_exp,
        alpha_pre=config.alpha_pre,
        beta=config.beta,
        delta=config.delta,
        lam=config.lam,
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
            {"params": awl_params,
             "lr": config.awl_lr, "weight_decay": 0.0},
        ]
        optimizer = AdamW(param_groups)
    else:
        all_params = model_trainable + list(multi_loss.parameters())
        optimizer = AdamW(all_params, lr=config.learning_rate,
                          weight_decay=config.weight_decay)

    opt_steps_per_epoch = len(train_loader) // config.gradient_accumulation_steps
    if opt_steps_per_epoch < 1:
        raise ValueError("Training fold is too small for the batch size and gradient accumulation.")
    scheduler_num_epochs = (
        config.scheduler_num_epochs
        if config.scheduler_num_epochs is not None
        else config.num_epochs * 2
    )
    total_steps = opt_steps_per_epoch * scheduler_num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )
    logger.info(
        f"[Fold {fold_id+1} scheduler] num_epochs={config.num_epochs} | "
        f"scheduler_num_epochs={scheduler_num_epochs} | "
        f"opt_steps/epoch={opt_steps_per_epoch} | total_steps={total_steps} | "
        f"warmup={warmup_steps}"
    )

    #  Mixed precision
    use_bf16 = config.bf16 and device.type == "cuda"
    use_fp16 = config.fp16 and device.type == "cuda" and not use_bf16

    if use_bf16:
        amp_dtype = torch.bfloat16
        scaler = None
        logger.info(" BF16 ")
    elif use_fp16:
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda")
        logger.info(" FP16 ")
    else:
        amp_dtype = None
        scaler = None

    # Training loop
    epoch_metrics = []
    global_step = 0
    nan_skip_count = 0

    for epoch in range(config.num_epochs):
        model.train()
        multi_loss.train()

        epoch_loss = {
            "total": 0.0, "exp": 0.0, "pre": 0.0,
            "entail": 0.0, "ground": 0.0, "excl": 0.0,
            "label_acc": 0.0, "pred_acc": 0.0, "entail_acc": 0.0,
            "count": 0,
        }

        pbar = tqdm(train_loader,
                     desc=f"Fold {fold_id+1} Ep {epoch+1}/{config.num_epochs}",
                     leave=False, dynamic_ncols=True)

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

            epoch_loss["total"] += loss_dict["total_loss"].item()
            epoch_loss["exp"] += loss_dict["exp_loss"].item()
            epoch_loss["pre"] += loss_dict["pre_loss"].item()
            epoch_loss["entail"] += loss_dict["entail_loss"].item()
            epoch_loss["ground"] += loss_dict["ground_loss"].item()
            epoch_loss["excl"] += loss_dict["excl_loss"].item()
            epoch_loss["label_acc"] += loss_dict["label_acc"].item()
            epoch_loss["pred_acc"] += loss_dict["pred_acc"].item()
            epoch_loss["entail_acc"] += loss_dict["entail_acc"].item()
            epoch_loss["count"] += 1

        n = max(epoch_loss["count"], 1)
        train_stats = {
            "train_total_loss": round(epoch_loss["total"] / n, 4),
            "train_exp_loss": round(epoch_loss["exp"] / n, 4),
            "train_pre_loss": round(epoch_loss["pre"] / n, 4),
            "train_entail_loss": round(epoch_loss["entail"] / n, 4),
            "train_ground_loss": round(epoch_loss["ground"] / n, 4),
            "train_excl_loss": round(epoch_loss["excl"] / n, 4),
            "train_label_acc": round(epoch_loss["label_acc"] / n, 4),
            "train_pred_acc": round(epoch_loss["pred_acc"] / n, 4),
            "train_entail_acc": round(epoch_loss["entail_acc"] / n, 4),
        }

        _saved_use_cache = getattr(base_for_config.config, "use_cache", True)
        try:
            base_for_config.config.use_cache = True
            metrics = evaluate_generation(
                model=model, tokenizer=tokenizer, eval_dataset=val_dataset,
                max_new_tokens=config.eval_max_new_tokens,
                num_beams=config.eval_num_beams,
                batch_size=config.eval_batch_size,
            )
        finally:
            base_for_config.config.use_cache = _saved_use_cache

        entry = {
            "epoch": epoch + 1,
            **train_stats,

            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_parse_rate": metrics["parse_rate"],
            "val_per_class": metrics["per_class"],

            "val_shr": metrics["hallucination"]["shr"],
            "val_mapa": metrics["hallucination"]["mapa"],
        }
        epoch_metrics.append(entry)

        logger.info(
            f"  [Fold {fold_id+1} Ep {epoch+1}] "
            f"TrainLoss={train_stats['train_total_loss']:.4f} | "
            f"Acc={metrics['accuracy']:.4f} F1={metrics['macro_f1']:.4f} | "
            f"SHR={metrics['hallucination']['shr']} | "
            f"MAPA={metrics['hallucination']['mapa']}"
        )

    result = {
        "fold_id": fold_id + 1,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "num_epochs": config.num_epochs,
        "use_lora": config.use_lora,
        "nan_skips": nan_skip_count,
        "epoch_metrics": epoch_metrics,
    }

    fold_file = output_dir / f"fold_{fold_id+1}_metrics.json"
    with open(fold_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"  [Fold {fold_id+1}] results saved -> {fold_file}")

    # Release GPU memory
    del model, multi_loss, optimizer, scheduler
    if scaler:
        del scaler
    torch.cuda.empty_cache()

    return result


def main():
    parser = argparse.ArgumentParser(description="K-Fold CV recording per-epoch metrics")
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--train_data", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./sft_output_cv")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--num_epochs", type=int, default=100,
                        help="maximum number of epochs to train per fold")
    parser.add_argument("--scheduler_num_epochs", type=int, default=None,
                        help= "defaults to 2x num_epochs. ")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    # Precision switches
    parser.add_argument("--fp16", action="store_true", default=None)
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true", default=None,
                        help="enable BF16 mixed precision")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=None,
                        help="enable gradient checkpointing (must enable for 11B)")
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
                        help="AWL mode: si=SI-AWL(default), standard=traditional AWL")
    parser.add_argument("--awl_lr", type=float, default=None)
    parser.add_argument("--awl_init_sigma2", type=float, default=None)
    parser.add_argument("--awl_ema_momentum", type=float, default=None)
    parser.add_argument("--awl_ema_floor", type=float, default=None)
    # LoRA
    parser.add_argument("--use_lora", action="store_true", help="enable LoRA fine-tuning")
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

    if args.n_folds < 2 or args.num_epochs < 1:
        parser.error("Use at least two folds and at least one epoch.")
    if min(config.batch_size, config.eval_batch_size, config.gradient_accumulation_steps) < 1:
        parser.error("Batch sizes and gradient accumulation must be positive.")
    n_folds = args.n_folds
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[device] {device}")
    logger.info(f"[CV] {n_folds}-Fold, at most {config.num_epochs} epochs per fold")
    if config.use_lora:
        logger.info(f"[LoRA] r={config.lora_r} alpha={config.lora_alpha} "
                     f"dropout={config.lora_dropout}")

    #  Save configuration
    cv_config = {**vars(config), "n_folds": n_folds}
    with open(output_dir / "cv_config.json", "w", encoding="utf-8") as f:
        json.dump(cv_config, f, indent=2, ensure_ascii=False)

    #  Load data & K-Fold split
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    full_dataset = SFTDataset(
        data_path=config.train_data, tokenizer=tokenizer,
        max_input_length=config.max_input_length,
        max_target_length=config.max_target_length,
    )
    folds = stratified_kfold(full_dataset, n_folds=n_folds, seed=config.seed)

    if any(not len(val) for _, val in folds):
        parser.error("At least one validation fold is empty. Reduce --n_folds.")

    # Train fold by fold
    for fold_id, (train_ds, val_ds) in enumerate(folds):
        train_one_fold(
            fold_id=fold_id,
            config=config,
            train_dataset=train_ds,
            val_dataset=val_ds,
            tokenizer=tokenizer,
            device=device,
            output_dir=output_dir,
        )

    logger.info(f" detailed metrics for all {n_folds} folds saved to {output_dir}/")

if __name__ == "__main__":
    main()
