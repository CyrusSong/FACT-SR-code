"""FACT-SR objectives with causal attention grounding and answer-only supervision."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import Dict, List, Tuple, Optional
import logging

from Train_model.sft_utils import (
    ASPECT_CLOSE,
    ASPECT_OPEN,
    find_marked_aspect_positions,
)

logger = logging.getLogger(__name__)


def nan_safe(loss: torch.Tensor, name: str = "") -> torch.Tensor:
    """Fail fast instead of silently disabling a scientific objective."""
    if not torch.isfinite(loss).all():
        raise FloatingPointError(f"{name or 'unnamed'} loss is NaN or Inf")
    return loss


def _distributed_ready() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


class _AllGatherWithGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor):
        ctx.rank = dist.get_rank()
        ctx.world_size = dist.get_world_size()
        ctx.shape = tensor.shape
        ctx.dtype = tensor.dtype
        ctx.device = tensor.device
        gathered = [torch.empty_like(tensor) for _ in range(ctx.world_size)]
        dist.all_gather(gathered, tensor.contiguous())
        return tuple(gathered)

    @staticmethod
    def backward(ctx, *grad_outputs):
        grads = [
            grad.contiguous()
            if grad is not None
            else torch.zeros(ctx.shape, dtype=ctx.dtype, device=ctx.device)
            for grad in grad_outputs
        ]
        stacked = torch.stack(grads, dim=0)
        dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
        return stacked[ctx.rank]


def _gather_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    if not _distributed_ready():
        return tensor
    return torch.cat(_AllGatherWithGrad.apply(tensor), dim=0)


def _gather_without_grad(tensor: torch.Tensor) -> torch.Tensor:
    if not _distributed_ready():
        return tensor
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered, dim=0)


def stable_lm_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    architecture: str = "seq2seq",
    compact_causal: bool = False,
) -> torch.Tensor:
    """Compute LM cross entropy in FP32 for stable half-weight training."""
    with torch.amp.autocast("cuda", enabled=False):
        if compact_causal and architecture == "causal":
            shifted = labels[:, 1:]
            row, pos = torch.where(shifted != -100)
            if row.numel() == 0:
                return logits[..., :1].sum() * 0
            return F.cross_entropy(logits[row, pos].float(), shifted[row, pos])
        logits = logits.float()
        if architecture == "causal":
            logits = logits[:, :-1, :].contiguous()
            labels = labels[:, 1:].contiguous()
        else:
            logits = logits.contiguous()
            labels = labels.contiguous()

        flat_labels = labels.view(-1)
        if not (flat_labels != -100).any():
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            flat_labels,
            ignore_index=-100,
        )


# ═════════════════════════════════════════════════════════════════════════════
#  L_exp: 解释生成损失
# ═════════════════════════════════════════════════════════════════════════════

class ExplanationLoss(nn.Module):
    """
    L_exp = LM_CE(Explain: input → rationale) + label_weight * L_label

    - LM_CE: 对完整三跳回答计算语言模型交叉熵
    - L_label: 仅对 Hop-3 中极性 token 位置施加额外 CE，
      强化模型在最终判断位置输出正确极性
    """

    def __init__(self, tokenizer, label_weight: float = 3.0, architecture: str = "seq2seq", compact_causal=False):
        super().__init__()
        self.label_weight = label_weight
        self.compact_causal = compact_causal
        self.architecture = architecture

        self.polarity_token_ids = {}
        for word in ["positive", "negative", "neutral"]:
            ids = tokenizer.encode(word, add_special_tokens=False)
            self.polarity_token_ids[word] = ids
        self.all_pol_ids = set()
        for ids in self.polarity_token_ids.values():
            self.all_pol_ids.update(ids)

        logger.info(f"[ExplanationLoss] 极性 token IDs: {self.polarity_token_ids}")

    def forward(
        self,
        model,
        exp_input_ids: torch.Tensor,
        exp_attention_mask: torch.Tensor,
        exp_labels: torch.Tensor,
        conclusion_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Returns:
            exp_loss: L_exp 总损失
            label_acc: 极性 token 位置准确率（监控用）
            outputs: 模型输出（含 hidden states 和 attentions，供 L_ground/L_excl 复用）
        """
        outputs = model(
            input_ids=exp_input_ids,
            attention_mask=exp_attention_mask,
            labels=None if self.compact_causal else exp_labels,
            output_hidden_states=True,
            output_attentions=True,    # L_ground 需要 cross-attention
            return_dict=True,
        )

        # 覆盖完整推理链的生成 CE。显式用 FP32 logits 计算，避免半精度路径 NaN。
        gen_loss = stable_lm_cross_entropy(
            outputs.logits,
            exp_labels,
            architecture=self.architecture,
            compact_causal=self.compact_causal,
        )

        # L_label: 极性 token 位置的额外 CE
        with torch.amp.autocast("cuda", enabled=False):
            logits_f32 = outputs.logits if self.compact_causal else outputs.logits.float()
            labels_i = exp_labels.clone()

            polarity_mask = conclusion_mask
            if polarity_mask is None:
                polarity_mask = torch.zeros_like(exp_labels, dtype=torch.bool)
                for pid in self.all_pol_ids:
                    polarity_mask |= (exp_labels == pid)

            if self.architecture == "causal":
                shifted_mask = polarity_mask[:, 1:]
                shifted_logits = logits_f32[:, :-1, :]
                shifted_labels = labels_i[:, 1:]
                valid_mask = shifted_mask & (shifted_labels != -100)
            else:
                shifted_logits = logits_f32
                shifted_labels = labels_i
                valid_mask = polarity_mask & (shifted_labels != -100)

            if valid_mask.any():
                pol_logits = shifted_logits[valid_mask].float()
                pol_labels = shifted_labels[valid_mask]
                label_loss = F.cross_entropy(pol_logits, pol_labels)
                label_loss = nan_safe(label_loss, "L_label")
            else:
                label_loss = torch.tensor(0.0, device=exp_input_ids.device)

        exp_loss = gen_loss + self.label_weight * label_loss

        # 监控准确率
        with torch.no_grad():
            if valid_mask.any():
                label_acc = (pol_logits.argmax(dim=-1) == pol_labels).float().mean()
            else:
                label_acc = torch.tensor(0.0, device=exp_input_ids.device)

        return nan_safe(exp_loss, "L_exp"), label_acc, outputs


# ═════════════════════════════════════════════════════════════════════════════
#  L_pre: 极性预测损失
# ═════════════════════════════════════════════════════════════════════════════

class PredictionLoss(nn.Module):
    """
    L_pre = LM_CE(Predict: input → polarity_label)

    独立的极性预测任务：
    - 输入带 "Predict: " 前缀，模型仅输出极性标签
    - 训练模型直接判断极性的能力（不经过推理过程）
    - 与 L_exp 形成互补：L_exp 学 "怎么推理"，L_pre 学 "直接判断"
    - 在推理阶段不使用此任务，但多任务训练中它为共享 encoder 提供
      额外的极性分类梯度信号，强化模型对情感语义的理解
    """

    def __init__(self, architecture: str = "seq2seq", compact_causal=False):
        super().__init__()
        self.architecture = architecture
        self.compact_causal = compact_causal

    def forward(
        self,
        model,
        pred_input_ids: torch.Tensor,
        pred_attention_mask: torch.Tensor,
        pred_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            pred_loss: L_pre 损失
            pred_acc: 首 token 预测准确率（监控用）
        """
        outputs = model(
            input_ids=pred_input_ids,
            attention_mask=pred_attention_mask,
            labels=None if self.compact_causal else pred_labels,
            return_dict=True,
        )
        pred_loss = stable_lm_cross_entropy(
            outputs.logits,
            pred_labels,
            architecture=self.architecture,
            compact_causal=self.compact_causal,
        )
        pred_loss = nan_safe(pred_loss, "L_pre")

        # 监控准确率（取首 token）
        with torch.no_grad():
            logits = outputs.logits
            if self.architecture == "causal":
                valid = pred_labels != -100
                if valid.any():
                    first_pos = valid.float().argmax(dim=1)
                    rows = torch.arange(pred_labels.size(0), device=pred_labels.device)
                    use = first_pos > 0
                    if use.any():
                        pred_ids = logits[rows[use], first_pos[use] - 1, :].argmax(dim=-1)
                        first_label = pred_labels[rows[use], first_pos[use]]
                        pred_acc = (pred_ids == first_label).float().mean()
                    else:
                        pred_acc = torch.tensor(0.0, device=pred_loss.device)
                else:
                    pred_acc = torch.tensor(0.0, device=pred_loss.device)
            elif logits.shape[1] > 0:
                pred_ids = logits[:, 0, :].argmax(dim=-1)
                first_label = pred_labels[:, 0]
                valid = first_label != -100
                if valid.any():
                    pred_acc = (pred_ids[valid] == first_label[valid]).float().mean()
                else:
                    pred_acc = torch.tensor(0.0, device=pred_loss.device)
            else:
                pred_acc = torch.tensor(0.0, device=pred_loss.device)

        return pred_loss, pred_acc


# ═════════════════════════════════════════════════════════════════════════════
#  L_entail: 蕴含一致性损失（逻辑自洽性）
# ═════════════════════════════════════════════════════════════════════════════

class EntailmentConsistencyLoss(nn.Module):
    """
    逻辑自洽性: Hop1 + Hop2 应该能蕴含 Hop3 的极性判断

    双重约束:
    1. L_entail_gen: seq2seq 生成损失 (Entail: masked hop1+2 → 极性词)
    2. L_entail_cls: 分类头损失 (encoder hidden → 极性类别)

    L_entail = w_gen * L_entail_gen + w_cls * L_entail_cls
    """

    def __init__(
        self,
        encoder_hidden_dim: int = 768,
        num_polarities: int = 3,
        cls_hidden_dim: int = 256,
        gen_weight: float = 0.5,
        cls_weight: float = 0.5,
        architecture: str = "seq2seq",
        compact_causal: bool = False,
    ):
        super().__init__()
        self.gen_weight = gen_weight
        self.cls_weight = cls_weight
        self.architecture = architecture
        self.compact_causal = compact_causal

        # 分类头: encoder mean-pool → MLP → polarity class
        self.classifier = nn.Sequential(
            nn.Linear(encoder_hidden_dim, cls_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(cls_hidden_dim, num_polarities),
        )

    def forward(
        self,
        model,
        entail_input_ids: torch.Tensor,
        entail_attention_mask: torch.Tensor,
        entail_labels: torch.Tensor,
        polarity_ids: torch.Tensor,
        entail_source_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entail_loss: 蕴含一致性总损失
            entail_acc: 分类准确率（监控用）
        """
        # Part 1: seq2seq 生成损失
        outputs = model(
            input_ids=entail_input_ids,
            attention_mask=entail_attention_mask,
            labels=None if self.compact_causal else entail_labels,
            output_hidden_states=True,
            return_dict=True,
        )
        gen_loss = stable_lm_cross_entropy(
            outputs.logits,
            entail_labels,
            architecture=self.architecture,
            compact_causal=self.compact_causal,
        )
        gen_loss = nan_safe(gen_loss, "L_entail_gen")

        # Part 2: 分类头损失（encoder masked mean pooling → MLP）
        if hasattr(outputs, "encoder_last_hidden_state") and outputs.encoder_last_hidden_state is not None:
            encoder_hidden = outputs.encoder_last_hidden_state  # (B, seq_len, D)
            pool_mask = entail_attention_mask
        else:
            encoder_hidden = outputs.hidden_states[-1]  # decoder-only: (B, seq_len, D)
            pool_mask = entail_source_mask if entail_source_mask is not None else entail_attention_mask

        mask_expanded = pool_mask.unsqueeze(-1).float()
        sum_hidden = (encoder_hidden * mask_expanded).sum(dim=1)
        count = mask_expanded.sum(dim=1).clamp(min=1.0)
        pooled = sum_hidden / count  # (B, D)

        with torch.amp.autocast("cuda", enabled=False):
            cls_logits = self.classifier(pooled.float())
            cls_loss = F.cross_entropy(cls_logits, polarity_ids)
            cls_loss = nan_safe(cls_loss, "L_entail_cls")

        entail_loss = self.gen_weight * gen_loss + self.cls_weight * cls_loss

        with torch.no_grad():
            cls_preds = cls_logits.argmax(dim=-1)
            cls_acc = (cls_preds == polarity_ids).float().mean()

        return nan_safe(entail_loss, "L_entail"), cls_acc


# ═════════════════════════════════════════════════════════════════════════════
#  L_ground: 事实锚定性损失
# ═════════════════════════════════════════════════════════════════════════════

class FactualGroundingLoss(nn.Module):
    """
    事实锚定性: 生成的解释应忠实于原始输入文本

    decoder cross-attention 分布应聚焦于 encoder 中的特定位置，
    而非均匀分散。高熵 = 缺乏事实依据 = 可能编造内容。

    L_ground = mean(max(0, H(attn) - margin))
    """

    def __init__(
        self,
        layer_idx: int = -1,
        entropy_margin: float = 2.0,
        mode: str = "cross_attention",
        source_mass_margin: float = 0.1,
        source_mass_weight: float = 1.0,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.entropy_margin = entropy_margin
        self.mode = mode
        self.source_mass_margin = source_mass_margin
        self.source_mass_weight = source_mass_weight
        self.last_source_mass = 0.0
        if self.mode not in {"cross_attention", "self_attention"}:
            raise ValueError(f"Unsupported grounding mode: {self.mode}")

    def forward(
        self,
        cross_attentions: Optional[Tuple[torch.Tensor, ...]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        self_attentions: Optional[Tuple[torch.Tensor, ...]] = None,
        source_mask: Optional[torch.Tensor] = None,
        response_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.mode == "self_attention":
            return self._self_attention_grounding(
                self_attentions=self_attentions,
                source_mask=source_mask,
                response_mask=response_mask,
                labels=labels,
            )

        if cross_attentions is None or len(cross_attentions) == 0:
            raise RuntimeError(
                "Factual grounding is enabled, but decoder cross-attention was not returned."
            )
        if attention_mask is None or labels is None:
            raise RuntimeError("Cross-attention grounding requires attention_mask and labels.")

        attn = cross_attentions[self.layer_idx]  # (B, H, tgt_len, src_len)

        with torch.amp.autocast("cuda", enabled=False):
            attn = attn.float()
            attn_avg = attn.mean(dim=1)  # (B, tgt_len, src_len)

            src_mask = attention_mask.float().unsqueeze(1)  # (B, 1, src_len)
            tgt_mask = (labels != -100).float()             # (B, tgt_len)

            attn_masked = attn_avg * src_mask
            attn_sum = attn_masked.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            attn_normed = attn_masked / attn_sum

            log_attn = torch.log(attn_normed + 1e-10)
            entropy = -(attn_normed * log_attn).sum(dim=-1)  # (B, tgt_len)

            entropy_masked = entropy * tgt_mask
            hinge_entropy = F.relu(entropy_masked - self.entropy_margin)

            valid_count = tgt_mask.sum().clamp(min=1.0)
            ground_loss = hinge_entropy.sum() / valid_count

        return nan_safe(ground_loss, "L_ground")

    def _self_attention_grounding(
        self,
        self_attentions: Optional[Tuple[torch.Tensor, ...]],
        source_mask: Optional[torch.Tensor],
        response_mask: Optional[torch.Tensor],
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if self_attentions is None or len(self_attentions) == 0:
            raise RuntimeError(
                "Decoder-only factual grounding requires self-attention tensors."
            )
        if source_mask is None or response_mask is None:
            raise RuntimeError(
                "Decoder-only factual grounding requires source and response masks."
            )
        if labels is None:
            raise RuntimeError("Decoder-only factual grounding requires labels.")
        if (source_mask.sum(dim=1) == 0).any():
            raise RuntimeError("Decoder-only factual grounding found a sample without source tokens.")

        attn = self_attentions[self.layer_idx]  # (B, H, seq_len, seq_len)
        with torch.amp.autocast("cuda", enabled=False):
            attn = attn.float()
            attn_avg = attn.mean(dim=1)  # (B, seq_len, seq_len)

            source = source_mask.float().unsqueeze(1)  # key mask: (B, 1, seq_len)
            response = response_mask.float()
            valid_response = response * (labels != -100).float()
            if valid_response.sum() == 0:
                raise RuntimeError("Decoder-only factual grounding found no response tokens.")

            attn_to_source = attn_avg * source
            source_mass = attn_to_source.sum(dim=-1)
            attn_normed = attn_to_source / source_mass.unsqueeze(-1).clamp(min=1e-8)

            entropy = -(attn_normed * torch.log(attn_normed + 1e-10)).sum(dim=-1)
            hinge_entropy = F.relu(entropy - self.entropy_margin) * valid_response
            mass_penalty = F.relu(self.source_mass_margin - source_mass) * valid_response
            valid_count = valid_response.sum().clamp(min=1.0)
            ground_loss = (
                hinge_entropy.sum()
                + self.source_mass_weight * mass_penalty.sum()
            ) / valid_count
            self.last_source_mass = float(
                (source_mass * valid_response).sum().detach().item() / valid_count.detach().item()
            )

        return nan_safe(ground_loss, "L_ground_self")


# ═════════════════════════════════════════════════════════════════════════════
#  L_excl: 方面词排他性损失
# ═════════════════════════════════════════════════════════════════════════════

class AspectExclusivityLoss(nn.Module):
    """
    极性感知方面词排他性 (Polarity-Aware Aspect Exclusivity)

    同句方面词根据极性关系区别对待:
    - 同句 + 不同极性 → push apart (margin 惩罚)
      例: food(+) vs price(-) → 推远
    - 同句 + 相同极性 → 不惩罚
      例: food(+) vs service(+) → 不推远
    - 全局同极性 → pull together (SupCon)

    输出保证非负，与 AWL (Task-Level Automatic Weight Learning) 兼容。
    """

    def __init__(
        self,
        margin: float = 0.3,
        temperature: float = 0.1,
        marker_open_ids: Optional[List[int]] = None,
        marker_close_ids: Optional[List[int]] = None,
    ):
        super().__init__()
        self.margin = margin
        self.temperature = temperature
        self.marker_open_ids = marker_open_ids or []
        self.marker_close_ids = marker_close_ids or []
        self.last_global_batch_size = 0
        self.last_push_pairs = 0
        self.last_pull_pairs = 0
        self.last_active_pairs = 0

    def _extract_aspect_reprs(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        aspect_token_ids_list: List[List[int]],
    ) -> torch.Tensor:
        """提取并 L2 归一化方面词表示"""
        B = hidden.shape[0]
        aspect_reprs = []
        for i in range(B):
            ids_list = input_ids[i].tolist()
            aspect_ids = aspect_token_ids_list[i]
            a_len = len(aspect_ids)
            positions = []
            if self.marker_open_ids and self.marker_close_ids:
                positions = find_marked_aspect_positions(
                    ids_list, self.marker_open_ids, self.marker_close_ids
                )
            for j in range(len(ids_list) - a_len + 1):
                if positions:
                    break
                if ids_list[j:j + a_len] == aspect_ids:
                    positions = list(range(j, j + a_len))
                    break
            if positions:
                repr_i = hidden[i, positions, :].mean(dim=0)
            else:
                mask = (input_ids[i] != 0).float().unsqueeze(-1)
                repr_i = (hidden[i] * mask).sum(0) / mask.sum(0).clamp(min=1.0)
            aspect_reprs.append(repr_i)

        aspect_reprs = torch.stack(aspect_reprs, dim=0)
        norms = aspect_reprs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return aspect_reprs / norms

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        aspect_token_ids_list: List[List[int]],
        polarity_ids: torch.Tensor,
        same_sentence_indices_list: List[List[int]],
        sample_indices: torch.Tensor,
    ) -> torch.Tensor:
        device = encoder_hidden_states.device
        hidden = encoder_hidden_states.float()

        aspect_reprs = self._extract_aspect_reprs(
            hidden, input_ids, aspect_token_ids_list,
        )
        if not torch.isfinite(aspect_reprs).all():
            raise FloatingPointError("Aspect representations contain NaN or Inf")

        local_group_ids = torch.tensor(
            [
                min([int(sample_indices[i].item())] + list(same_sentence_indices_list[i]))
                for i in range(len(same_sentence_indices_list))
            ],
            dtype=torch.long,
            device=device,
        )

        aspect_reprs = _gather_with_grad(aspect_reprs)
        polarity_ids = _gather_without_grad(polarity_ids)
        group_ids = _gather_without_grad(local_group_ids)
        global_batch_size = aspect_reprs.shape[0]
        self.last_global_batch_size = int(global_batch_size)

        if global_batch_size < 2:
            # The final singleton still contributes its language-model objectives.
            # SI-AWL excludes the contrastive component when no pairs exist.
            self.last_push_pairs = self.last_pull_pairs = self.last_active_pairs = 0
            return aspect_reprs.sum() * 0.0

        eye = torch.eye(global_batch_size, device=device)
        same_sent_mask = (group_ids.unsqueeze(0) == group_ids.unsqueeze(1)).float() - eye
        pol = polarity_ids.unsqueeze(0)
        diff_pol_mask = (pol != pol.T).float()
        push_mask = same_sent_mask * diff_pol_mask
        pos_mask = (pol == pol.T).float() - eye

        push_pairs = int(push_mask.sum().detach().item())
        pull_pairs = int(pos_mask.sum().detach().item())
        self.last_push_pairs = push_pairs
        self.last_pull_pairs = pull_pairs
        self.last_active_pairs = push_pairs + pull_pairs

        sim_matrix = torch.mm(aspect_reprs, aspect_reprs.T)
        if push_pairs > 0:
            push_loss = (F.relu(sim_matrix - self.margin) * push_mask).sum()
            push_loss = push_loss / push_mask.sum().clamp(min=1.0)
        else:
            push_loss = aspect_reprs.sum() * 0.0

        if pull_pairs > 0:
            sim_scaled = sim_matrix / self.temperature
            neg_mask = 1.0 - eye
            max_vals = (sim_scaled - eye * 1e9).max(dim=1, keepdim=True).values
            exp_sim = torch.exp(sim_scaled - max_vals) * neg_mask
            log_denom = max_vals + torch.log(
                exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8)
            )
            log_prob = sim_scaled - log_denom
            num_pos = pos_mask.sum(dim=1).clamp(min=1.0)
            pull_loss = ((-log_prob * pos_mask).sum(dim=1) / num_pos).mean()
            pull_loss = F.relu(pull_loss)
        else:
            pull_loss = aspect_reprs.sum() * 0.0

        return nan_safe(push_loss + pull_loss, "L_excl")


# ═════════════════════════════════════════════════════════════════════════════
#  联合损失计算器
# ═════════════════════════════════════════════════════════════════════════════

class FaithfulnessMultiLoss(nn.Module):
    """Combine the five student objectives with scale-invariant automatic weighting."""

    TASK_NAMES = ["exp", "pre", "entail", "ground", "excl"]

    def __init__(
        self,
        tokenizer,
        alpha_exp: float = 1.0,
        alpha_pre: float = 0.5,
        beta: float = 0.5,
        delta: float = 0.3,
        lam: float = 0.2,
        label_weight: float = 3.0,
        entail_gen_weight: float = 0.5,
        entail_cls_weight: float = 0.5,
        entail_hidden_dim: int = 256,
        ground_layer_idx: int = -1,
        ground_entropy_margin: float = 2.0,
        ground_source_mass_margin: float = 0.1,
        ground_source_mass_weight: float = 1.0,
        excl_margin: float = 0.3,
        excl_temperature: float = 0.1,
        encoder_hidden_dim: int = 768,
        use_task_awl: bool = False,
        awl_mode: str = "si",
        awl_init_sigma2: float = 1.0,
        awl_ema_momentum: float = 0.99,
        awl_ema_floor: float = 0.01,
        architecture: str = "seq2seq",
        grounding_mode: str = "auto",
        compact_causal: bool = False,
    ):
        super().__init__()
        self.use_task_awl = use_task_awl
        self.awl_mode = awl_mode
        self.architecture = architecture
        if self.architecture not in {"seq2seq", "causal"}:
            raise ValueError(f"Unsupported architecture: {self.architecture}")
        if grounding_mode == "auto":
            grounding_mode = "self_attention" if self.architecture == "causal" else "cross_attention"
        self.grounding_mode = grounding_mode
        if self.awl_mode not in {"si", "standard"}:
            raise ValueError(f"Unknown awl_mode: {self.awl_mode}")

        # 固定权重（AWL 关闭时使用）
        self.alpha_exp = alpha_exp
        self.alpha_pre = alpha_pre
        self.beta = beta
        self.delta = delta
        self.lam = lam

        # ── AWL 参数 ─────────────────────────────────────────────
        if self.use_task_awl:
            import math
            K = len(self.TASK_NAMES)

            if self.awl_mode == "si":
                # (b) σ² 边界: 由任务数 K 推导, 无需手动调参
                #     σ²_min = 1/K → 最大权重 = K
                #     σ²_max = K   → 最小权重 = 1/K
                self.sigma2_min = 1.0 / K
                self.sigma2_max = float(K)

                # (a) 可学习参数: 通过 sigmoid 映射到 [σ²_min, σ²_max]
                sigma2_range = self.sigma2_max - self.sigma2_min
                target_sigmoid = (awl_init_sigma2 - self.sigma2_min) / sigma2_range
                target_sigmoid = max(0.01, min(0.99, target_sigmoid))  # 避免 log(0)
                init_val = math.log(target_sigmoid / (1.0 - target_sigmoid))
            else:
                # 传统 AWL: s_i = log σ_i², σ_i² = exp(s_i)
                # 初始化为 log(awl_init_sigma2)。
                init_val = math.log(max(awl_init_sigma2, 1e-6))

            self.log_sigma2 = nn.ParameterDict({
                name: nn.Parameter(torch.tensor(init_val))
                for name in self.TASK_NAMES
            })

            if self.awl_mode == "si":
                # (c) EMA 损失追踪器: 非参数 buffer, 不参与梯度计算
                self.ema_momentum = awl_ema_momentum
                self.ema_floor = awl_ema_floor
                for name in self.TASK_NAMES:
                    # 初始值设为 1.0, 首次 forward 时会用实际损失值校准
                    self.register_buffer(f"ema_{name}", torch.tensor(1.0))
                    self.register_buffer(f"ema_initialized_{name}", torch.tensor(False))

                logger.info(
                    f"[SI-AWL] 启用 Scale-Invariant AWL | "
                    f"K={K} | σ²∈[{self.sigma2_min:.2f}, {self.sigma2_max:.1f}] | "
                    f"EMA: β={awl_ema_momentum}, ε={awl_ema_floor} | "
                    f"init_σ²={awl_init_sigma2}"
                )
            else:
                logger.info(
                    f"[Standard-AWL] 启用传统 AWL | "
                    f"σ²=exp(s), init_σ²={awl_init_sigma2}"
                )

        self.exp_loss_fn = ExplanationLoss(
            tokenizer=tokenizer,
            label_weight=label_weight,
            architecture=architecture,
            compact_causal=compact_causal and architecture == "causal",
        )
        self.pre_loss_fn = PredictionLoss(architecture=architecture, compact_causal=compact_causal and architecture == "causal")
        self.entail_loss_fn = EntailmentConsistencyLoss(
            encoder_hidden_dim=encoder_hidden_dim, num_polarities=3,
            cls_hidden_dim=entail_hidden_dim,
            gen_weight=entail_gen_weight, cls_weight=entail_cls_weight,
            architecture=architecture,
            compact_causal=compact_causal and architecture == "causal",
        )
        self.ground_loss_fn = FactualGroundingLoss(
            layer_idx=ground_layer_idx,
            entropy_margin=ground_entropy_margin,
            mode=self.grounding_mode,
            source_mass_margin=ground_source_mass_margin,
            source_mass_weight=ground_source_mass_weight,
        )
        marker_open_ids = tokenizer.encode(ASPECT_OPEN, add_special_tokens=False)
        marker_close_ids = tokenizer.encode(ASPECT_CLOSE, add_special_tokens=False)
        self.excl_loss_fn = AspectExclusivityLoss(
            margin=excl_margin, temperature=excl_temperature,
            marker_open_ids=marker_open_ids,
            marker_close_ids=marker_close_ids,
        )

        mode_str = f"{awl_mode}-AWL" if use_task_awl else "固定权重"
        logger.info(
            f"[FaithfulnessMultiLoss] 模式={mode_str} | "
            f"α_exp={alpha_exp} α_pre={alpha_pre} β(entail)={beta} "
            f"δ(ground)={delta} λ(excl)={lam} | "
            f"architecture={architecture} grounding={self.grounding_mode}"
        )

    def _update_ema(
        self,
        losses: Dict[str, torch.Tensor],
        enabled_flags: Dict[str, bool],
    ):
        """
        更新各任务损失的 EMA 追踪器。

        首次调用时使用当前值直接初始化 (跳过动量平滑),
        后续调用使用标准 EMA 更新: μ ← β·μ + (1-β)·L
        """
        with torch.no_grad():
            for name in self.TASK_NAMES:
                if not enabled_flags.get(name, False):
                    continue
                new_val = losses[name].detach().clone()
                if _distributed_ready():
                    dist.all_reduce(new_val, op=dist.ReduceOp.SUM)
                    new_val.div_(dist.get_world_size())
                new_val.clamp_(min=self.ema_floor)
                ema_buf = getattr(self, f"ema_{name}")
                initialized = getattr(self, f"ema_initialized_{name}")
                if not initialized.item():
                    ema_buf.fill_(new_val.item())
                    initialized.fill_(True)
                else:
                    ema_buf.mul_(self.ema_momentum).add_(
                        new_val, alpha=1.0 - self.ema_momentum
                    )
                    ema_buf.clamp_(min=self.ema_floor)

    def _awl_weighted_loss(
        self,
        losses: Dict[str, torch.Tensor],
        enabled_flags: Dict[str, bool],
    ) -> torch.Tensor:
        """
        Scale-Invariant ALF2:

          σ_i² = σ²_min + (σ²_max - σ²_min) · sigmoid(x_i)
          L_total = Σ (L_i / μ_i) / σ_i² + Σ ln(σ_i² + 1)

        其中:
          μ_i = max(EMA(L_i), ε)   ← 损失尺度归一化因子
          σ_i² ∈ (σ²_min, σ²_max)  ← sigmoid 映射保证有界且全域可微
        """
        if self.awl_mode == "standard":
            return self._standard_awl_weighted_loss(losses, enabled_flags)

        # 先更新 EMA (用 detached 的损失值, 不影响梯度)
        self._update_ema(losses, enabled_flags)

        total = torch.tensor(0.0, device=next(iter(losses.values())).device)

        for name in self.TASK_NAMES:
            if not enabled_flags.get(name, False):
                continue

            loss_i = losses[name]

            # (1) EMA 归一化: L̃ = L / max(μ, ε)
            ema_val = getattr(self, f"ema_{name}")
            loss_normalized = loss_i / ema_val

            # (2) σ² = σ²_min + (σ²_max - σ²_min) · sigmoid(x)
            #     全域可微, 严格有界于 (σ²_min, σ²_max)
            log_s2 = self.log_sigma2[name]
            sigma2 = self.sigma2_min + (self.sigma2_max - self.sigma2_min) * torch.sigmoid(log_s2)

            # (3) ALF2: L̃/σ² + ln(σ²+1)
            weighted = loss_normalized / sigma2 + torch.log(sigma2 + 1.0)
            total = total + weighted

        return total

    def _standard_awl_weighted_loss(
        self,
        losses: Dict[str, torch.Tensor],
        enabled_flags: Dict[str, bool],
    ) -> torch.Tensor:
        """
        传统 AWL / homoscedastic uncertainty weighting.

        不做 EMA 归一化, 不做 SI-AWL 的有界 sigmoid 映射:
          σ_i² = exp(s_i)
          L_total = Σ L_i / σ_i² + Σ ln(σ_i² + 1)
        """
        total = torch.tensor(0.0, device=next(iter(losses.values())).device)
        for name in self.TASK_NAMES:
            if not enabled_flags.get(name, False):
                continue
            sigma2 = torch.exp(self.log_sigma2[name]).clamp(min=1e-6, max=1e6)
            weighted = losses[name] / sigma2 + torch.log(sigma2 + 1.0)
            total = total + weighted
        return total

    def _fixed_weighted_loss(
        self,
        losses: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """固定权重加权（原始模式）"""
        return (
            self.alpha_exp * losses["exp"]
            + self.alpha_pre * losses["pre"]
            + self.beta * losses["entail"]
            + self.delta * losses["ground"]
            + self.lam * losses["excl"]
        )

    def get_learned_weights(self) -> Dict[str, float]:
        """
        获取 AWL 的完整状态:
          - w_{name}: 等效权重 = 1/(μ_i · σ²_i) (对原始损失的实际缩放)
          - sigma2_{name}: σ² 当前值 (有界)
          - ema_{name}: EMA 当前值 (归一化因子)
          - wnorm_{name}: 归一化权重 = 1/σ²_i (对归一化损失的权重)
        """
        if not self.use_task_awl:
            return {
                "exp": self.alpha_exp, "pre": self.alpha_pre,
                "entail": self.beta, "ground": self.delta, "excl": self.lam,
            }

        if self.awl_mode == "standard":
            weights = {}
            for name in self.TASK_NAMES:
                sigma2 = torch.exp(self.log_sigma2[name]).item()
                w_effective = 1.0 / max(sigma2, 1e-6)
                weights[f"sigma2_{name}"] = round(sigma2, 4)
                weights[f"weff_{name}"] = round(w_effective, 4)
            return weights

        import math
        weights = {}
        sigma2_range = self.sigma2_max - self.sigma2_min
        for name in self.TASK_NAMES:
            x = self.log_sigma2[name].item()
            sig = 1.0 / (1.0 + math.exp(-x))
            sigma2 = self.sigma2_min + sigma2_range * sig
            ema_val = getattr(self, f"ema_{name}").item()
            w_norm = 1.0 / sigma2
            w_effective = w_norm / ema_val

            weights[f"wnorm_{name}"] = round(w_norm, 4)
            weights[f"sigma2_{name}"] = round(sigma2, 4)
            weights[f"ema_{name}"] = round(ema_val, 6)
            weights[f"weff_{name}"] = round(w_effective, 4)

        return weights

    def forward(
        self, model, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:

        device = batch["exp_input_ids"].device

        # 判断哪些任务启用（兼容消融实验）
        # pre_enabled = self.alpha_pre > 0 or self.use_task_awl
        # entail_enabled = self.beta > 0 or self.use_task_awl
        # ground_enabled = self.delta > 0 or self.use_task_awl
        # excl_enabled = self.lam > 0 or self.use_task_awl
        pre_enabled = self.alpha_pre > 0
        entail_enabled = self.beta > 0
        ground_enabled = self.delta > 0
        excl_enabled = self.lam > 0
        # ════════════════════════════════════════════════════════
        # 1. L_exp: 解释生成损失
        # ════════════════════════════════════════════════════════
        exp_loss, label_acc, exp_outputs = self.exp_loss_fn(
            model=model,
            exp_input_ids=batch["exp_input_ids"],
            exp_attention_mask=batch["exp_attention_mask"],
            exp_labels=batch["exp_labels"],
            conclusion_mask=batch.get("conclusion_mask"),
        )

        # ════════════════════════════════════════════════════════
        # 2. L_pre: 极性预测损失
        # ════════════════════════════════════════════════════════
        if pre_enabled:
            pre_loss, pred_acc = self.pre_loss_fn(
                model=model,
                pred_input_ids=batch["pred_input_ids"],
                pred_attention_mask=batch["pred_attention_mask"],
                pred_labels=batch["pred_labels"],
            )
        else:
            pre_loss = torch.tensor(0.0, device=device)
            pred_acc = torch.tensor(0.0, device=device)

        # ════════════════════════════════════════════════════════
        # 3. L_entail: 蕴含一致性损失
        # ════════════════════════════════════════════════════════
        if entail_enabled:
            entail_loss, entail_acc = self.entail_loss_fn(
                model=model,
                entail_input_ids=batch["entail_input_ids"],
                entail_attention_mask=batch["entail_attention_mask"],
                entail_labels=batch["entail_labels"],
                polarity_ids=batch["polarity_ids"],
                entail_source_mask=batch.get("entail_source_mask"),
            )
        else:
            entail_loss = torch.tensor(0.0, device=device)
            entail_acc = torch.tensor(0.0, device=device)

        # ════════════════════════════════════════════════════════
        # 4. L_ground: 事实锚定性损失
        # ════════════════════════════════════════════════════════
        if ground_enabled and self.grounding_mode == "cross_attention" and hasattr(exp_outputs, 'cross_attentions') and exp_outputs.cross_attentions is not None:
            ground_loss = self.ground_loss_fn(
                cross_attentions=exp_outputs.cross_attentions,
                attention_mask=batch["exp_attention_mask"],
                labels=batch["exp_labels"],
            )
        elif ground_enabled and self.grounding_mode == "self_attention" and hasattr(exp_outputs, "attentions") and exp_outputs.attentions is not None:
            ground_loss = self.ground_loss_fn(
                self_attentions=exp_outputs.attentions,
                source_mask=batch.get("exp_grounding_mask", batch.get("exp_source_mask")),
                response_mask=batch.get("exp_response_mask"),
                labels=batch["exp_labels"],
            )
        elif ground_enabled:
            raise RuntimeError(
                f"Factual grounding is enabled in {self.grounding_mode} mode, "
                "but the model did not return the required attention tensors."
            )
        else:
            ground_loss = torch.tensor(0.0, device=device)

        # ════════════════════════════════════════════════════════
        # 5. L_excl: 方面词排他性损失
        # ════════════════════════════════════════════════════════
        if excl_enabled:
            if hasattr(exp_outputs, "encoder_last_hidden_state") and exp_outputs.encoder_last_hidden_state is not None:
                aspect_hidden = exp_outputs.encoder_last_hidden_state
            else:
                aspect_hidden = exp_outputs.hidden_states[-1]
            with torch.amp.autocast("cuda", enabled=False):
                excl_loss = self.excl_loss_fn(
                    encoder_hidden_states=aspect_hidden,
                    input_ids=batch["exp_input_ids"],
                    aspect_token_ids_list=batch["aspect_token_ids_list"],
                    polarity_ids=batch["polarity_ids"],
                    same_sentence_indices_list=batch["same_sentence_indices_list"],
                    sample_indices=batch["sample_indices"],
                )
        else:
            excl_loss = torch.tensor(0.0, device=device)
            self.excl_loss_fn.last_active_pairs = 0

        # ════════════════════════════════════════════════════════
        # 6. 总损失
        # ════════════════════════════════════════════════════════
        raw_losses = {
            "exp": exp_loss, "pre": pre_loss, "entail": entail_loss,
            "ground": ground_loss, "excl": excl_loss,
        }
        enabled_flags = {
            "exp": True, "pre": pre_enabled,
            "entail": entail_enabled, "ground": ground_enabled,
            "excl": excl_enabled and self.excl_loss_fn.last_active_pairs > 0,
        }

        if self.use_task_awl:
            total_loss = self._awl_weighted_loss(raw_losses, enabled_flags)
        else:
            total_loss = self._fixed_weighted_loss(raw_losses)

        total_loss = nan_safe(total_loss, "total")

        result = {
            "total_loss": total_loss,
            "exp_loss": exp_loss.detach(),
            "pre_loss": pre_loss.detach() if isinstance(pre_loss, torch.Tensor) else torch.tensor(0.0),
            "entail_loss": entail_loss.detach() if isinstance(entail_loss, torch.Tensor) else torch.tensor(0.0),
            "ground_loss": ground_loss.detach() if isinstance(ground_loss, torch.Tensor) else torch.tensor(0.0),
            "excl_loss": excl_loss.detach() if isinstance(excl_loss, torch.Tensor) else torch.tensor(0.0),
            "ground_source_mass": torch.tensor(
                self.ground_loss_fn.last_source_mass,
                dtype=torch.float32,
                device=device,
            ),
            "excl_active_pairs": torch.tensor(
                self.excl_loss_fn.last_active_pairs,
                dtype=torch.long,
                device=device,
            ),
            "excl_push_pairs": torch.tensor(
                self.excl_loss_fn.last_push_pairs,
                dtype=torch.long,
                device=device,
            ),
            "excl_pull_pairs": torch.tensor(
                self.excl_loss_fn.last_pull_pairs,
                dtype=torch.long,
                device=device,
            ),
            "label_acc": label_acc.detach(),
            "pred_acc": pred_acc.detach() if isinstance(pred_acc, torch.Tensor) else torch.tensor(0.0),
            "entail_acc": entail_acc.detach() if isinstance(entail_acc, torch.Tensor) else torch.tensor(0.0),
        }

        if self.use_task_awl:
            result["awl_weights"] = self.get_learned_weights()

        return result
