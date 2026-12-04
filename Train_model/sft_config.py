"""
training configuration
"""

from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "Groundtruth_data"


@dataclass
class SFTConfig:
    """hyper-parameters"""

    #  Model
    model_name: str = "google/flan-t5-xxl"

    #  Data
    train_data: str = str(DATA_DIR / "restaurant_train_ground_truth_final.jsonl")
    eval_data: str = str(DATA_DIR / "restaurant_test_ground_truth_final.jsonl")
    val_ratio: float = 0.10
    max_input_length: int = 256
    max_target_length: int = 256

    #  Training
    num_epochs: int = 100
    scheduler_num_epochs: Optional[int] = None
    batch_size: int = 16
    eval_batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1

    fp16: bool = False
    bf16: bool = False
    gradient_checkpointing: bool = False

    #  LoRA configuration
    use_lora: bool = False
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q", "k", "v", "o", "wi_0", "wi_1", "wo"]
    )

    alpha_exp: float = 1.0
    alpha_pre: float = 0.5
    beta: float = 0.5
    delta: float = 0.3
    lam: float = 0.2

    use_task_awl: bool = False
    awl_mode: str = "si"
    awl_lr: float = 1e-3
    awl_init_sigma2: float = 1.0
    awl_ema_momentum: float = 0.99
    awl_ema_floor: float = 0.01

    label_weight: float = 3.0
    entail_cls_weight: float = 0.5
    entail_gen_weight: float = 0.5
    entail_hidden_dim: int = 256
    ground_layer_idx: int = -1
    ground_entropy_margin: float = 2.0
    excl_margin: float = 0.3
    excl_temperature: float = 0.1

    #  Evaluation & saving
    eval_steps: int = 200
    save_steps: int = 200
    logging_steps: int = 20
    output_dir: str = "./sft_output"
    best_model_dir: str = "./sft_output/best_model"

    # Generation-based evaluation
    eval_max_new_tokens: int = 256
    eval_num_beams: int = 4
    seed: int = 42
