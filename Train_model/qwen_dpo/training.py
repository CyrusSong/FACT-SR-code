"""Causal completion log-probabilities, reference caching and LoRA updates."""

import contextlib
import hashlib
import json
from pathlib import Path
import random
import tempfile
import time

import torch
import torch.nn.functional as F
from filelock import FileLock
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed


def _write_json(path, value):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf8")
    tmp.replace(path)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()


def _hardware(cfg):
    device = cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    precision = cfg.get("dtype", "auto")
    if precision == "auto":
        dtype = torch.float32
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[precision]
    quant = cfg.get("quantization", "none")
    if quant not in ("none", "nf4") or (quant == "nf4" and device.type != "cuda"):
        raise ValueError("quantization must be none, or nf4 on a CUDA device")
    return device, dtype, quant


def _load(cfg, *, training):
    device, dtype, quant = _hardware(cfg)
    common = {"revision": cfg.get("revision"), "local_files_only": cfg.get("local_files_only", False)}
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], **common)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must declare an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = dict(common, dtype=dtype)
    if cfg.get("attn_implementation"):
        kwargs["attn_implementation"] = cfg["attn_implementation"]
    checkpointing = training and cfg.get("gradient_checkpointing", device.type == "cuda")
    if quant == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": str(device)}
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], **kwargs)
    if quant == "none":
        base.to(device)
    if training:
        base.config.use_cache = False
        if quant == "nf4":
            base = prepare_model_for_kbit_training(
                base,
                use_gradient_checkpointing=checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        elif checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return tokenizer, base, device, dtype


def _encode(rows, tokenizer, stage, limit):
    """Tokenize the inference prompt once, then append response tokens and EOS.

    Separate tokenization prevents a BPE token from crossing the loss-mask boundary.
    Long examples fail explicitly so training cannot silently drop the target or conclusion.
    """
    encoded = []
    pos = "completion" if stage == "sft" else "chosen"
    fields = [pos]
    if stage in ("hard", "easy", "anchored"):
        fields.append("easy_rejected" if stage == "easy" else "rejected")
    for i, r in enumerate(rows):
        ident = r.get("id", i)
        prefix = tokenizer.encode(r["prompt"], add_special_tokens=False)
        if not prefix:
            raise ValueError(f"Empty prompt at {ident}")
        completions = []
        for field in fields:
            if not isinstance(r[field], str) or not r[field].strip():
                raise ValueError(f"Empty {field} at {ident}")
            answer = tokenizer.encode(r[field], add_special_tokens=False)
            if answer[-1:] != [tokenizer.eos_token_id]:
                answer.append(tokenizer.eos_token_id)
            if len(prefix) + len(answer) > limit:
                raise ValueError(
                    f"{ident}/{field} uses {len(prefix) + len(answer)} tokens, limit {limit}"
                )
            completions.append(answer)
        if len(completions) == 2 and completions[0] == completions[1]:
            raise ValueError(f"Identical tokenized preference answers at {ident}")
        encoded.append((prefix, completions))
    return encoded


def _batch_scores(model, encoded, indices, pad, device, dtype):
    # Pair-major order: all chosen first, then the corresponding rejected.
    seqs = [
        (encoded[i][0], encoded[i][1][j]) for j in range(len(encoded[indices[0]][1])) for i in indices
    ]
    width = max(len(p) + len(a) for p, a in seqs)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for j, (p, a) in enumerate(seqs):
        n = len(p) + len(a)
        ids[j, :n] = torch.tensor(p + a)
        mask[j, :n] = 1
        labels[j, len(p) : n] = torch.tensor(a)
    ids, mask, labels = (x.to(device) for x in (ids, mask, labels))
    amp = (
        torch.autocast(device.type, dtype=dtype)
        if device.type == "cuda" and dtype != torch.float32
        else contextlib.nullcontext()
    )
    with amp:
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    # Prediction at t-1 scores the answer token at t. Compute CE only on supervised
    # positions, keeping intermediate FP32 conversion smaller for Qwen's large vocab.
    target = labels[:, 1:]
    owners, steps = torch.where(target != -100)
    costs = F.cross_entropy(logits[owners, steps].float(), target[owners, steps], reduction="none")
    scores = costs.new_zeros(len(seqs)).scatter_add(0, owners, -costs)
    return scores


def _reference(model, data, batch, score):
    refs = []
    with torch.no_grad():
        for start in range(0, len(data), batch):
            indices = list(range(start, min(start + batch, len(data))))
            chosen, rejected = score(model, data, indices).chunk(2)
            refs.extend((chosen - rejected).cpu().tolist())
    return refs


def _save_epoch(model, optimizer, scaler, history, directory, epoch):
    folder = directory / "epochs"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        checkpoint = Path(tmp) / "checkpoint"
        model.save_pretrained(checkpoint)
        torch.save(
            {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history},
            checkpoint / "training_state.pt",
        )
        checkpoint.rename(folder / f"epoch-{epoch:05d}")


def train_stage(cfg, stage, rows, output, reference=None, dev_rows=None):
    """Fit one adapter. Epoch checkpoints resume automatically on an identical input.

    For all post-training stages reference must point to the common SFT adapter.
    With SFT dev rows, report teacher-forced completion NLL each epoch; always keep
    the pre-specified final epoch. Human evaluation remains a separate workflow.
    """
    if stage not in ("sft", "chosen", "hard", "easy", "anchored") or not rows:
        raise ValueError(f"Invalid or empty stage: {stage}")
    if stage != "sft" and reference is None:
        raise ValueError("Post-training requires the common SFT adapter")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference = Path(reference) if reference is not None else None
    if reference and output.resolve() == reference.resolve():
        raise ValueError("Use a separate output directory for the new experiment arm")
    refhash = (
        hashlib.sha256((reference / "adapter_model.safetensors").read_bytes()).hexdigest()
        if reference
        else None
    )
    signature = _digest([cfg, stage, rows, dev_rows, refhash])
    with FileLock(str(output / "training.lock"), timeout=0):
        manifest = output / "run_identity.json"
        if (
            manifest.exists()
            and json.loads(manifest.read_text(encoding="utf8"))["signature"] != signature
        ):
            raise ValueError(f"Data, configuration or common SFT adapter changed: {output}")
        if not manifest.exists() and (
            (output / "adapter_config.json").exists() or (output / "epochs").exists()
        ):
            raise ValueError(f"Unidentified existing checkpoint: {output}")
        _write_json(
            manifest,
            {
                "signature": signature,
                "stage": stage,
                "reference_sha256": refhash,
                "training_rows_sha256": _digest(rows),
                "configuration": cfg,
            },
        )
        done = output / "training_stats.json"
        if done.exists() and (output / "adapter_model.safetensors").exists():
            return json.loads(done.read_text(encoding="utf8"))
        return _fit(cfg, stage, rows, output, reference, dev_rows or [], signature)


def _fit(cfg, stage, rows, output, reference, dev_rows, signature):
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    tokenizer, base, device, dtype = _load(cfg, training=True)
    batch = int(cfg.get("batch_size", 1))
    accumulation = int(cfg.get("grad_accum", 8))
    if stage != "sft":
        accumulation = int(cfg.get("post_grad_accum", accumulation))
    epochs = int(cfg.get("sft_epochs" if stage == "sft" else "post_epochs", 1))
    if min(epochs, batch, accumulation) < 1:
        raise ValueError("Epochs, batch and gradient accumulation must be positive")
    max_length = int(cfg.get("max_length", 1024))
    if max_length > getattr(base.config, "max_position_embeddings", max_length):
        raise ValueError("max_length exceeds model context")
    data = _encode(rows, tokenizer, stage, max_length)
    # A direct caller may provide ordinary SFT dev rows for any arm.
    dev = _encode(dev_rows, tokenizer, "sft", max_length)
    completed = sorted((output / "epochs").glob("epoch-*"))
    if reference:
        model = PeftModel.from_pretrained(base, str(reference), is_trainable=True)
    else:
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.get("lora_r", 16),
            lora_alpha=cfg.get("lora_alpha", 32),
            lora_dropout=cfg.get("lora_dropout", 0.05),
            target_modules=cfg.get(
                "lora_target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )
        model = get_peft_model(base, config)
    if stage != "sft":
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    model.train()
    dpo = stage in ("hard", "easy", "anchored")

    def score(m, d, ii):
        return _batch_scores(m, d, ii, tokenizer.pad_token_id, device, dtype)

    refs = _reference(model, data, batch, score) if dpo else None
    initial_error = None
    if dpo:
        indices = list(range(min(batch, len(data))))
        with torch.no_grad():
            pos, neg = score(model, data, indices).chunk(2)
            initial_error = float((pos - neg - pos.new_tensor(refs[: len(indices)])).abs().max())
        if initial_error > 1e-4:
            raise RuntimeError(f"Initial reference check failed ({initial_error})")
    if completed:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(model, load_file(completed[-1] / "adapter_model.safetensors"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    lr = float(cfg.get("sft_lr", 1e-4) if stage == "sft" else cfg.get("post_lr", 5e-6))
    beta = float(cfg.get("beta", 0.1))
    anchor = float(cfg.get("chosen_nll_weight", 1.0)) if stage == "anchored" else 0.0
    if anchor < 0:
        raise ValueError("The chosen NLL coefficient must be nonnegative")
    if lr <= 0 or (dpo and beta <= 0):
        raise ValueError("Learning rate and DPO beta must be positive")
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=float(cfg.get("weight_decay", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    history = []
    if completed:
        state = torch.load(completed[-1] / "training_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history), epochs):
        tick = time.monotonic()
        set_seed(seed + epoch + 1)
        order = list(range(len(data)))
        random.Random(seed + epoch + 1).shuffle(order)
        loss_sum = margin_sum = wins = total_weight = tokens = updates = 0
        dpo_sum = chosen_nll_sum = chosen_tokens_seen = 0
        for start in range(0, len(order), batch * accumulation):
            window = order[start : start + batch * accumulation]
            chosen_tokens = sum(len(data[i][1][0]) for i in window)
            weight = len(window) if dpo else chosen_tokens
            optimizer.zero_grad(set_to_none=True)
            for off in range(0, len(window), batch):
                ii = window[off : off + batch]
                logps = score(model, data, ii)
                tokens += sum(sum(map(len, data[i][1])) for i in ii)
                if dpo:
                    pos, neg = logps.chunk(2)
                    margin = pos - neg - pos.new_tensor([refs[i] for i in ii])
                    loss = -F.logsigmoid(beta * margin).sum()
                    if stage == "anchored":
                        dpo_sum += loss.detach().item()
                        chosen_nll_sum -= pos.detach().sum().item()
                        # After dividing by weight, this gives the same whole-window
                        # positive-token normalization as the matched chosen-only control.
                        loss = loss - anchor * len(window) / chosen_tokens * pos.sum()
                    margin_sum += margin.detach().sum().item()
                    wins += (margin.detach() > 0).sum().item()
                else:
                    loss = -logps.sum()
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite training loss")
                loss_sum += loss.detach().item()
                scaler.scale(loss / weight).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                trainable, float(cfg.get("max_grad_norm", 1.0)), error_if_nonfinite=True
            )
            scaler.step(optimizer)
            scaler.update()
            total_weight += weight
            chosen_tokens_seen += chosen_tokens
            updates += 1
        record = {
            "epoch": epoch + 1,
            "loss": loss_sum / total_weight,
            "updates": updates,
            "response_tokens": tokens,
        }
        if dpo:
            record.update(
                mean_train_margin=margin_sum / len(data), train_margin_positive=wins / len(data)
            )
        if stage == "anchored":
            record.update(dpo_loss=dpo_sum / len(data), chosen_nll=chosen_nll_sum / chosen_tokens_seen,
                          chosen_nll_weight=anchor)
        if dev:
            model.eval()
            with torch.no_grad():
                nll = sum(
                    -score(model, dev, list(range(i, min(i + batch, len(dev))))).sum().item()
                    for i in range(0, len(dev), batch)
                )
            record["dev_completion_nll"] = nll / sum(len(x[1][0]) for x in dev)
            model.train()
        record["seconds"] = time.monotonic() - tick
        history.append(record)
        _save_epoch(model, optimizer, scaler, history, output, epoch + 1)
        print(f"{stage} {output.name}: {json.dumps(record)}", flush=True)
    # Publish the completion marker last. An interrupted export is recovered from
    # the immutable, atomically committed epoch directory on the next invocation.
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    stats = {
        "stage": stage,
        "signature": signature,
        "n": len(rows),
        "seed": seed,
        "learning_rate": lr,
        "beta": beta if dpo else None,
        "max_length": max_length,
        "device": str(device),
        "dtype": str(dtype),
        "initial_reference_error": initial_error,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else None,
        "history": history,
    }
    _write_json(output / "training_stats.json", stats)
    return stats


@torch.inference_mode()
def generate_outputs(cfg, adapter, rows, samples=1):
    """Generate one greedy or K independently sampled completions per unchanged prompt."""
    if samples < 1:
        raise ValueError("samples must be positive")
    if not rows:
        return []
    set_seed(cfg.get("seed", 42))
    tokenizer, base, device, _ = _load(cfg, training=False)
    model = PeftModel.from_pretrained(base, str(adapter)).eval() if adapter is not None else base.eval()
    tokenizer.padding_side = "left"
    batch = int(cfg.get("generation_batch_size", cfg.get("batch_size", 1)))
    max_new = int(cfg.get("max_new_tokens", 192))
    if min(batch, max_new) < 1:
        raise ValueError("generation_batch_size and max_new_tokens must be positive")
    outputs = []
    for i in range(0, len(rows), batch):
        group = rows[i : i + batch]
        x = tokenizer(
            [r["prompt"] for r in group],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
        )
        width = x.input_ids.shape[1]
        if width + max_new > min(int(cfg.get("max_length", 1024)), base.config.max_position_embeddings):
            raise ValueError(
                f"Generation prompt + max_new_tokens exceeds budget in batch starting at {i}"
            )
        kw = {
            "do_sample": samples > 1,
            "max_new_tokens": max_new,
            "num_return_sequences": samples,
            "num_beams": 1,
            "pad_token_id": tokenizer.pad_token_id,
            "use_cache": True,
        }
        if samples > 1:
            kw.update(temperature=cfg.get("temperature", 0.8), top_p=cfg.get("top_p", 0.95), top_k=0)
        generated = model.generate(**x.to(device), **kw)
        decoded = tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
        for j, r in enumerate(group):
            outputs.append({"id": r["id"], "generations": decoded[j * samples : (j + 1) * samples]})
    return outputs
