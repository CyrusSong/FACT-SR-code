"""Original FACT-SR objectives with clean train/dev inputs and a causal Qwen model."""

from collections import defaultdict
import contextlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import time

import torch
from filelock import FileLock
from peft import get_peft_model, LoraConfig, TaskType
from transformers import set_seed

from .data import CONNECTOR, DECLARATION, LABELS, parse_output
from .training import _digest, _load, _write_json

from .causal_dataset import CausalDataset, collate_features
from .causal_losses import FaithfulnessMultiLoss


def _groups(dataset, size, seed):
    """Place co-occurring aspects together, splitting oversized groups without loss."""
    groups = list(dataset.sentence_groups.values())
    random.Random(seed).shuffle(groups)
    batch = []
    for group in groups:
        if batch and len(batch) + len(group) > size:
            yield batch
            batch = []
        for i in range(0, len(group), size):
            batch.extend(group[i : i + size])
            if len(batch) == size:
                yield batch
                batch = []
    if batch:
        yield batch


def conclusion_positions(row, tokenizer):
    """Find the supervised tokens by character offset in the actual encoded teacher answer."""
    answer = row["completion"]
    connectors = list(CONNECTOR.finditer(answer))
    matches = list(DECLARATION.finditer(answer, connectors[-1].end())) if connectors else []
    if len(matches) != 1 or matches[0].group(1).lower() != row["gold_polarity"]:
        raise ValueError(f"Ambiguous or inconsistent teacher conclusion: {row['id']}")
    start, end = matches[0].span(1)
    encoding = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    n = len(encoding.input_ids) + 1  # Training features append one EOS.
    result = [(n - i, encoding.input_ids[i]) for i, (a, b) in enumerate(encoding.offset_mapping)
              if a < end and start < b]
    if not result:
        raise ValueError(f"No token covers the final polarity: {row['id']}")
    return result


def label_mask(batch, positions):
    mask = torch.zeros_like(batch["exp_labels"], dtype=torch.bool)
    for i, (length, pieces) in enumerate(zip(batch["exp_attention_mask"].sum(1).tolist(), positions)):
        for offset_from_end, expected_id in pieces:
            position = length - offset_from_end
            if position < 0 or batch["exp_labels"][i, position].item() != expected_id:
                raise ValueError("Conclusion token and serialized training target disagree")
            mask[i, position] = True
    return mask


@torch.inference_mode()
def _dev(model, tokenizer, rows, cfg, device):
    model.eval()
    tokenizer.padding_side = "left"
    predictions = []
    batch = int(cfg.get("generation_batch_size", cfg.get("batch_size", 1)))
    limit = int(cfg.get("max_new_tokens", 192))
    for pos in range(0, len(rows), batch):
        current = rows[pos : pos + batch]
        x = tokenizer(
            [r["prompt"] for r in current],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
        ).to(device)
        width = x.input_ids.size(1)
        if width + limit > min(int(cfg.get("max_length", 1024)), model.config.max_position_embeddings):
            raise ValueError(f"FACT-SR dev context exceeds budget at {pos}")
        seqs = model.generate(
            **x,
            do_sample=False,
            num_beams=1,
            max_new_tokens=limit,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )[:, width:]
        for r, s in zip(current, tokenizer.batch_decode(seqs, skip_special_tokens=True)):
            y, complete = parse_output(s)
            predictions.append(
                {
                    "id": r["id"],
                    "output": s,
                    "gold": r["gold_polarity"],
                    "prediction": y,
                    "three_hops": complete,
                }
            )
    f1 = []
    for label in LABELS:
        tp = sum(r["gold"] == r["prediction"] == label for r in predictions)
        denom = sum(int(r["gold"] == label) + int(r["prediction"] == label) for r in predictions)
        f1.append(2 * tp / denom if denom else 0.0)
    tokenizer.padding_side = "right"
    return sum(f1) / len(f1), predictions


def fit_factsr(cfg, train_rows, dev_rows, out):
    if not train_rows or not dev_rows:
        raise ValueError("FACT-SR needs a nonempty training fold and a separate development fold")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    signature = _digest([cfg, train_rows, dev_rows])
    with FileLock(str(out / "training.lock"), timeout=0):
        ident = out / "run_identity.json"
        if ident.exists() and json.loads(ident.read_text(encoding="utf8"))["signature"] != signature:
            raise ValueError(f"FACT-SR input identity changed in {out}")
        _write_json(ident, {"signature": signature, "stage": "factsr", "configuration": cfg})
        if (out / "training_stats.json").is_file() and (out / "adapter_model.safetensors").is_file():
            return out
        return _fit(cfg, train_rows, dev_rows, out, signature)


def _fit(cfg, train_rows, dev_rows, out, signature):
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    tokenizer, base, device, dtype = _load(dict(cfg, attn_implementation="eager"), training=True)
    budget = min(int(cfg.get("max_length", 1024)), base.config.max_position_embeddings)
    epochs = int(cfg.get("factsr_epochs", cfg.get("sft_epochs", 1)))
    batch_size = int(cfg.get("factsr_batch_size", cfg.get("batch_size", 2)))
    accum = int(cfg.get("grad_accum", 1))
    if min(epochs, batch_size, accum) < 1:
        raise ValueError("FACT-SR needs positive epoch, batch and accumulation counts")
    dataset = CausalDataset(train_rows, tokenizer, budget)
    positions = [conclusion_positions(row, tokenizer) for row in train_rows]
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.get("lora_r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=cfg.get(
            "lora_target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"],
        ),
    )
    model = get_peft_model(base, lora)
    objective = FaithfulnessMultiLoss(
        tokenizer=tokenizer,
        architecture="causal",
        grounding_mode="self_attention",
        encoder_hidden_dim=base.config.hidden_size,
        use_task_awl=True,
        awl_mode="si",
        compact_causal=True,
    ).to(device)
    awl = list(objective.log_sigma2.parameters())
    separate = {id(p) for p in awl}
    params = [p for p in model.parameters() if p.requires_grad] + [
        p for p in objective.parameters() if id(p) not in separate
    ]
    lr = float(cfg.get("factsr_lr", cfg.get("sft_lr", 1e-4)))
    opt = torch.optim.AdamW(
        [
            {"params": params, "lr": lr},
            {"params": awl, "lr": cfg.get("awl_lr", 1e-3), "weight_decay": 0.0},
        ],
        weight_decay=cfg.get("weight_decay", 0.0),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    hist = []
    snapshots = sorted((out / "epochs").glob("epoch-*"))
    if snapshots:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        last = snapshots[-1]
        set_peft_model_state_dict(model, load_file(last / "adapter_model.safetensors"))
        state = torch.load(last / "state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        objective.load_state_dict(state["objective"])
        hist = state["history"]
    for epoch in range(len(hist), epochs):
        set_seed(seed + epoch + 1)
        tick = time.monotonic()
        model.train()
        groups = list(_groups(dataset, batch_size, seed + epoch))
        sums = defaultdict(float)
        with (out / f"steps_epoch_{epoch + 1}.jsonl").open("w", encoding="utf8") as log:
            for start in range(0, len(groups), accum):
                window = groups[start : start + accum]
                opt.zero_grad(set_to_none=True)
                denom = sum(map(len, window))
                for group in window:
                    batch = collate_features([dataset[i] for i in group], tokenizer.pad_token_id)
                    batch["conclusion_mask"] = label_mask(batch, [positions[i] for i in group])
                    for stream in ("exp", "pred", "entail"):
                        if batch[stream + "_input_ids"].size(1) > budget:
                            raise ValueError(f"FACT-SR {stream} example exceeds {budget} tokens")
                    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                    amp = (
                        torch.autocast(device.type, dtype=dtype)
                        if device.type == "cuda" and dtype != torch.float32
                        else contextlib.nullcontext()
                    )
                    with amp:
                        losses = objective(model, batch)
                    loss = losses["total_loss"]
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError("non-finite FACT-SR loss")
                    scaler.scale(loss * len(group) / denom).backward()
                    metrics = {k: v.detach().item() for k, v in losses.items() if torch.is_tensor(v)}
                    for k, v in metrics.items():
                        sums[k] += v * len(group)
                    log.write(
                        json.dumps(dict(metrics, batch_rows=len(group), awl=losses["awl_weights"]))
                        + "\n"
                    )
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    params + awl, cfg.get("max_grad_norm", 1.0), error_if_nonfinite=True
                )
                scaler.step(opt)
                scaler.update()
                if start % 50 == 0:
                    log.flush()
                    print(
                        f"FACT-SR epoch {epoch + 1} batch {start + 1}/{len(groups)} loss={metrics['total_loss']:.3f}",
                        flush=True,
                    )
        f1, dev = _dev(model, tokenizer, dev_rows, cfg, device)
        hist.append(
            {
                "epoch": epoch + 1,
                "dev_macro_f1": f1,
                "dev_complete": sum(x["three_hops"] for x in dev),
                "dev_n": len(dev),
                "seconds": time.monotonic() - tick,
                "train_means": {k: v / len(dataset) for k, v in sums.items()},
            }
        )
        (out / "epochs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out / "epochs") as tmp:
            snap = Path(tmp) / "checkpoint"
            model.save_pretrained(snap)
            _write_json(snap / "dev_predictions.json", dev)
            torch.save(
                {
                    "history": hist,
                    "objective": objective.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                snap / "state.pt",
            )
            snap.rename(out / "epochs" / f"epoch-{epoch + 1:05d}")
        print(f"FACT-SR epoch {epoch + 1}: dev macro F1={f1:.4f}", flush=True)
    best = max(hist, key=lambda x: x["dev_macro_f1"])
    snap = out / "epochs" / f"epoch-{best['epoch']:05d}"
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(snap / name, out / name)
    tokenizer.save_pretrained(out)
    _write_json(
        out / "training_stats.json",
        {
            "signature": signature,
            "stage": "factsr",
            "history": hist,
            "best_epoch": best["epoch"],
            "selection": "development first-pass macro F1; earliest epoch on tie",
            "n": len(dataset),
            "conclusion_supervised_targets": len(positions),
            "conclusion_supervised_tokens": sum(len(p) for p in positions),
        },
    )
    return out
