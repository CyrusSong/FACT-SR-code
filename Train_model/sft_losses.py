"""
faithfulness constraint loss module
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import logging

from sft_utils import (
    ASPECT_CLOSE,
    ASPECT_OPEN,
    find_marked_aspect_positions,
)

logger = logging.getLogger(__name__)


def nan_safe(loss: torch.Tensor, name: str = "") -> torch.Tensor:
    if torch.isnan(loss) or torch.isinf(loss):
        logger.warning(f" {name} loss is NaN/Inf, skipped")
        return torch.tensor(0.0, device=loss.device, requires_grad=True)
    return loss


class ExplanationLoss(nn.Module):

    def __init__(self, tokenizer, label_weight: float = 3.0):
        super().__init__()
        self.label_weight = label_weight

        self.polarity_token_ids = {}
        for word in ["positive", "negative", "neutral"]:
            ids = tokenizer.encode(word, add_special_tokens=False)
            self.polarity_token_ids[word] = ids
        self.all_pol_ids = set()
        for ids in self.polarity_token_ids.values():
            self.all_pol_ids.update(ids)


    def forward(
        self,
        model,
        exp_input_ids: torch.Tensor,
        exp_attention_mask: torch.Tensor,
        exp_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        outputs = model(
            input_ids=exp_input_ids,
            attention_mask=exp_attention_mask,
            labels=exp_labels,
            output_hidden_states=True,
            output_attentions=True,
            return_dict=True,
        )

        gen_loss = outputs.loss

        with torch.cuda.amp.autocast(enabled=False):
            logits_f32 = outputs.logits.float()
            labels_i = exp_labels.clone()

            polarity_mask = torch.zeros_like(exp_labels, dtype=torch.bool)
            for pid in self.all_pol_ids:
                polarity_mask |= (exp_labels == pid)

            if polarity_mask.any():
                pol_logits = logits_f32[polarity_mask]
                pol_labels = labels_i[polarity_mask]
                label_loss = F.cross_entropy(pol_logits, pol_labels)
                label_loss = nan_safe(label_loss, "L_label")
            else:
                label_loss = torch.tensor(0.0, device=exp_input_ids.device)

        exp_loss = gen_loss + self.label_weight * label_loss

        with torch.no_grad():
            if polarity_mask.any():
                pred_ids = outputs.logits.argmax(dim=-1)
                correct = (pred_ids == exp_labels) & polarity_mask
                label_acc = correct.float().sum() / polarity_mask.float().sum()
            else:
                label_acc = torch.tensor(0.0, device=exp_input_ids.device)

        return nan_safe(exp_loss, "L_exp"), label_acc, outputs



class PredictionLoss(nn.Module):

    def forward(
        self,
        model,
        pred_input_ids: torch.Tensor,
        pred_attention_mask: torch.Tensor,
        pred_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = model(
            input_ids=pred_input_ids,
            attention_mask=pred_attention_mask,
            labels=pred_labels,
            return_dict=True,
        )
        pred_loss = nan_safe(outputs.loss, "L_pre")

        with torch.no_grad():
            logits = outputs.logits
            if logits.shape[1] > 0:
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



class EntailmentConsistencyLoss(nn.Module):

    def __init__(
        self,
        encoder_hidden_dim: int = 768,
        num_polarities: int = 3,
        cls_hidden_dim: int = 256,
        gen_weight: float = 0.5,
        cls_weight: float = 0.5,
    ):
        super().__init__()
        self.gen_weight = gen_weight
        self.cls_weight = cls_weight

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = model(
            input_ids=entail_input_ids,
            attention_mask=entail_attention_mask,
            labels=entail_labels,
            output_hidden_states=True,
            return_dict=True,
        )
        gen_loss = nan_safe(outputs.loss, "L_entail_gen")

        encoder_hidden = outputs.encoder_last_hidden_state
        mask_expanded = entail_attention_mask.unsqueeze(-1).float()
        sum_hidden = (encoder_hidden * mask_expanded).sum(dim=1)
        count = mask_expanded.sum(dim=1).clamp(min=1.0)
        pooled = sum_hidden / count

        with torch.cuda.amp.autocast(enabled=False):
            cls_logits = self.classifier(pooled.float())
            cls_loss = F.cross_entropy(cls_logits, polarity_ids)
            cls_loss = nan_safe(cls_loss, "L_entail_cls")

        entail_loss = self.gen_weight * gen_loss + self.cls_weight * cls_loss

        with torch.no_grad():
            cls_preds = cls_logits.argmax(dim=-1)
            cls_acc = (cls_preds == polarity_ids).float().mean()

        return nan_safe(entail_loss, "L_entail"), cls_acc



class FactualGroundingLoss(nn.Module):

    def __init__(self, layer_idx: int = -1, entropy_margin: float = 2.0):
        super().__init__()
        self.layer_idx = layer_idx
        self.entropy_margin = entropy_margin

    def forward(
        self,
        cross_attentions: Tuple[torch.Tensor, ...],
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if cross_attentions is None or len(cross_attentions) == 0:
            return torch.tensor(0.0, device=attention_mask.device, requires_grad=True)

        attn = cross_attentions[self.layer_idx]

        with torch.cuda.amp.autocast(enabled=False):
            attn = attn.float()
            attn_avg = attn.mean(dim=1)

            src_mask = attention_mask.float().unsqueeze(1)
            tgt_mask = (labels != -100).float()

            attn_masked = attn_avg * src_mask
            attn_sum = attn_masked.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            attn_normed = attn_masked / attn_sum

            log_attn = torch.log(attn_normed + 1e-10)
            entropy = -(attn_normed * log_attn).sum(dim=-1)

            entropy_masked = entropy * tgt_mask
            hinge_entropy = F.relu(entropy_masked - self.entropy_margin)

            valid_count = tgt_mask.sum().clamp(min=1.0)
            ground_loss = hinge_entropy.sum() / valid_count

        return nan_safe(ground_loss, "L_ground")



class AspectExclusivityLoss(nn.Module):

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

    def _extract_aspect_reprs(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        aspect_token_ids_list: List[List[int]],
    ) -> torch.Tensor:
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

        B = encoder_hidden_states.shape[0]
        device = encoder_hidden_states.device

        if B < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        hidden = encoder_hidden_states.float()

        aspect_reprs = self._extract_aspect_reprs(
            hidden, input_ids, aspect_token_ids_list,
        )
        if torch.isnan(aspect_reprs).any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        sample_idx_list = sample_indices.tolist()
        idx_to_batch = {sid: bi for bi, sid in enumerate(sample_idx_list)}

        same_sent_mask = torch.zeros(B, B, device=device)
        for i in range(B):
            for partner_idx in same_sentence_indices_list[i]:
                if partner_idx in idx_to_batch:
                    j = idx_to_batch[partner_idx]
                    if i != j:
                        same_sent_mask[i, j] = 1.0

        pol = polarity_ids.unsqueeze(0)
        diff_pol_mask = (pol != pol.T).float()
        push_mask = same_sent_mask * diff_pol_mask

        if push_mask.sum() > 0:
            sim_matrix = torch.mm(aspect_reprs, aspect_reprs.T)
            push_loss = (F.relu(sim_matrix - self.margin) * push_mask).sum()
            push_loss = push_loss / push_mask.sum().clamp(min=1.0)
        else:
            push_loss = torch.tensor(0.0, device=device)

        pos_mask = (pol == pol.T).float()
        eye = torch.eye(B, device=device)
        pos_mask = pos_mask - eye

        if pos_mask.sum() > 0:
            sim_scaled = torch.mm(aspect_reprs, aspect_reprs.T) / self.temperature
            neg_mask = 1.0 - eye

            max_vals = sim_scaled.max(dim=1, keepdim=True).values
            exp_sim = torch.exp(sim_scaled - max_vals) * neg_mask
            log_denom = max_vals + torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))

            log_prob = sim_scaled - log_denom

            pull_loss_per_pair = -log_prob * pos_mask
            num_pos = pos_mask.sum(dim=1).clamp(min=1.0)
            pull_loss = (pull_loss_per_pair.sum(dim=1) / num_pos).mean()

            pull_loss = F.relu(pull_loss)
        else:
            pull_loss = torch.tensor(0.0, device=device)

        return nan_safe(push_loss + pull_loss, "L_excl")



class FaithfulnessMultiLoss(nn.Module):
    """Joint loss"""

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
        excl_margin: float = 0.3,
        excl_temperature: float = 0.1,
        encoder_hidden_dim: int = 768,
        use_task_awl: bool = False,
        awl_mode: str = "si",
        awl_init_sigma2: float = 1.0,
        awl_ema_momentum: float = 0.99,
        awl_ema_floor: float = 0.01,
    ):
        super().__init__()
        self.use_task_awl = use_task_awl
        self.awl_mode = awl_mode
        if self.awl_mode not in {"si", "standard"}:
            raise ValueError(f"Unknown awl_mode: {self.awl_mode}")

        self.alpha_exp = alpha_exp
        self.alpha_pre = alpha_pre
        self.beta = beta
        self.delta = delta
        self.lam = lam

        if self.use_task_awl:
            import math
            K = len(self.TASK_NAMES)

            if self.awl_mode == "si":
                self.sigma2_min = 1.0 / K
                self.sigma2_max = float(K)

                sigma2_range = self.sigma2_max - self.sigma2_min
                target_sigmoid = (awl_init_sigma2 - self.sigma2_min) / sigma2_range
                target_sigmoid = max(0.01, min(0.99, target_sigmoid))
                init_val = math.log(target_sigmoid / (1.0 - target_sigmoid))
            else:
                init_val = math.log(max(awl_init_sigma2, 1e-6))

            self.log_sigma2 = nn.ParameterDict({
                name: nn.Parameter(torch.tensor(init_val))
                for name in self.TASK_NAMES
            })

            if self.awl_mode == "si":
                self.ema_momentum = awl_ema_momentum
                self.ema_floor = awl_ema_floor
                for name in self.TASK_NAMES:
                    self.register_buffer(f"ema_{name}", torch.tensor(1.0))
                self.register_buffer("ema_initialized", torch.tensor(False))

            #     logger.info(
            #         f" mode=SI-AWL "
            #     )
            # else:
            #     logger.info(
            #         f" mode=AWL "
            #     )

        self.exp_loss_fn = ExplanationLoss(tokenizer=tokenizer, label_weight=label_weight)
        self.pre_loss_fn = PredictionLoss()
        self.entail_loss_fn = EntailmentConsistencyLoss(
            encoder_hidden_dim=encoder_hidden_dim, num_polarities=3,
            cls_hidden_dim=entail_hidden_dim,
            gen_weight=entail_gen_weight, cls_weight=entail_cls_weight,
        )
        self.ground_loss_fn = FactualGroundingLoss(
            layer_idx=ground_layer_idx, entropy_margin=ground_entropy_margin,
        )
        marker_open_ids = tokenizer.encode(ASPECT_OPEN, add_special_tokens=False)
        marker_close_ids = tokenizer.encode(ASPECT_CLOSE, add_special_tokens=False)
        self.excl_loss_fn = AspectExclusivityLoss(
            margin=excl_margin, temperature=excl_temperature,
            marker_open_ids=marker_open_ids,
            marker_close_ids=marker_close_ids,
        )

        mode_str = f"{awl_mode}-AWL" if use_task_awl else "fixed weights"
        # logger.info(
        #     f"mode={mode_str} "
        # )

    def _update_ema(self, losses: Dict[str, torch.Tensor]):
        with torch.no_grad():
            if not self.ema_initialized.item():
                for name in self.TASK_NAMES:
                    val = losses[name].detach().clamp(min=self.ema_floor)
                    getattr(self, f"ema_{name}").fill_(val.item())
                self.ema_initialized.fill_(True)
            else:
                for name in self.TASK_NAMES:
                    ema_buf = getattr(self, f"ema_{name}")
                    new_val = losses[name].detach()
                    ema_buf.mul_(self.ema_momentum).add_(
                        new_val, alpha=1.0 - self.ema_momentum
                    )
                    ema_buf.clamp_(min=self.ema_floor)

    def _awl_weighted_loss(
        self,
        losses: Dict[str, torch.Tensor],
        enabled_flags: Dict[str, bool],
    ) -> torch.Tensor:
        if self.awl_mode == "standard":
            return self._standard_awl_weighted_loss(losses, enabled_flags)

        self._update_ema(losses)

        total = torch.tensor(0.0, device=next(iter(losses.values())).device)

        for name in self.TASK_NAMES:
            if not enabled_flags.get(name, False):
                continue

            loss_i = losses[name]

            ema_val = getattr(self, f"ema_{name}")
            loss_normalized = loss_i / ema_val

            log_s2 = self.log_sigma2[name]
            sigma2 = self.sigma2_min + (self.sigma2_max - self.sigma2_min) * torch.sigmoid(log_s2)

            weighted = loss_normalized / sigma2 + torch.log(sigma2 + 1.0)
            total = total + weighted

        return total

    def _standard_awl_weighted_loss(
        self,
        losses: Dict[str, torch.Tensor],
        enabled_flags: Dict[str, bool],
    ) -> torch.Tensor:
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
        return (
            self.alpha_exp * losses["exp"]
            + self.alpha_pre * losses["pre"]
            + self.beta * losses["entail"]
            + self.delta * losses["ground"]
            + self.lam * losses["excl"]
        )

    def get_learned_weights(self) -> Dict[str, float]:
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

        pre_enabled = self.alpha_pre > 0
        entail_enabled = self.beta > 0
        ground_enabled = self.delta > 0
        excl_enabled = self.lam > 0

        # 1. L_exp
        exp_loss, label_acc, exp_outputs = self.exp_loss_fn(
            model=model,
            exp_input_ids=batch["exp_input_ids"],
            exp_attention_mask=batch["exp_attention_mask"],
            exp_labels=batch["exp_labels"],
        )

        # 2. L_pre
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

        # 3. L_entail
        if entail_enabled:
            entail_loss, entail_acc = self.entail_loss_fn(
                model=model,
                entail_input_ids=batch["entail_input_ids"],
                entail_attention_mask=batch["entail_attention_mask"],
                entail_labels=batch["entail_labels"],
                polarity_ids=batch["polarity_ids"],
            )
        else:
            entail_loss = torch.tensor(0.0, device=device)
            entail_acc = torch.tensor(0.0, device=device)

        # 4. L_ground
        if ground_enabled and hasattr(exp_outputs, 'cross_attentions') and exp_outputs.cross_attentions is not None:
            ground_loss = self.ground_loss_fn(
                cross_attentions=exp_outputs.cross_attentions,
                attention_mask=batch["exp_attention_mask"],
                labels=batch["exp_labels"],
            )
        else:
            ground_loss = torch.tensor(0.0, device=device)

        # 5. L_excl
        if excl_enabled:
            with torch.cuda.amp.autocast(enabled=False):
                excl_loss = self.excl_loss_fn(
                    encoder_hidden_states=exp_outputs.encoder_last_hidden_state,
                    input_ids=batch["exp_input_ids"],
                    aspect_token_ids_list=batch["aspect_token_ids_list"],
                    polarity_ids=batch["polarity_ids"],
                    same_sentence_indices_list=batch["same_sentence_indices_list"],
                    sample_indices=batch["sample_indices"],
                )
        else:
            excl_loss = torch.tensor(0.0, device=device)

        raw_losses = {
            "exp": exp_loss, "pre": pre_loss, "entail": entail_loss,
            "ground": ground_loss, "excl": excl_loss,
        }
        enabled_flags = {
            "exp": True, "pre": pre_enabled,
            "entail": entail_enabled, "ground": ground_enabled,
            "excl": excl_enabled,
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
            "label_acc": label_acc.detach(),
            "pred_acc": pred_acc.detach() if isinstance(pred_acc, torch.Tensor) else torch.tensor(0.0),
            "entail_acc": entail_acc.detach() if isinstance(entail_acc, torch.Tensor) else torch.tensor(0.0),
        }

        if self.use_task_awl:
            result["awl_weights"] = self.get_learned_weights()

        return result
