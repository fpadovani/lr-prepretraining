"""
GPT-2 variant of the PPT pruning model (analogous to modeling_ppt_neox.py).
Adds L0-regularised attention-head gates (log_alpha_heads) and mean-activation
ablation support to a standard HuggingFace GPT-2 model.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

from transformers import GPT2Config
from transformers.models.gpt2.modeling_gpt2 import (
    GPT2Attention,
    GPT2Block,
    GPT2Model,
    GPT2LMHeadModel,
)
from transformers.utils import ModelOutput

from l0 import sample_z_from_log_alpha, deterministic_z_from_log_alpha


def get_mask(log_alpha, training=False):
    if training:
        return sample_z_from_log_alpha(log_alpha)
    return deterministic_z_from_log_alpha(log_alpha)


@dataclass
class CausalLMOutputWithPastZs(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple] = None
    hidden_states: Optional[Tuple] = None
    attentions: Optional[Tuple] = None
    z_sum: Optional[torch.FloatTensor] = None
    zs_loss: Optional[torch.FloatTensor] = None
    target_sparsity: Optional[float] = None
    model_sparsity: Optional[float] = None


class PPTGpt2Attention(GPT2Attention):
    """
    Extends GPT2Attention with L0-regularised head gates and mean-activation ablation.

    Instead of overriding forward (which breaks across transformers versions), we
    register a pre-hook on c_proj.  At that point the input is always
    [batch, seq_len, num_heads * head_dim], which we reshape, mask, and reshape back.
    This is version-agnostic.
    """

    def __init__(self, config, is_cross_attention=False, layer_idx=None):
        super().__init__(config, is_cross_attention=is_cross_attention, layer_idx=layer_idx)

        self.log_alpha_heads = nn.Parameter(torch.empty(self.num_heads))
        self.log_alpha_heads.data.normal_(mean=5.0, std=0.1)

        self.should_read_avg_activation = False
        self.read_avg_activation = torch.zeros(self.num_heads, self.head_dim)
        self.bsz_sum = 0
        self.avg_activation = None  # loaded via set_avg_activation for ablation
        self._last_z_sum = None     # written by hook, read by PPTGpt2Model

        # Hook intercepts input to c_proj: [batch, seq, num_heads * head_dim]
        self.c_proj.register_forward_pre_hook(self._mask_hook)

    def _mask_hook(self, module, args):
        x = args[0]  # [batch, seq_len, num_heads * head_dim]
        batch, seq_len, _ = x.shape

        x = x.view(batch, seq_len, self.num_heads, self.head_dim)

        log_alpha = self.log_alpha_heads
        if torch.isnan(log_alpha).any() or torch.isinf(log_alpha).any():
            log_alpha = torch.full_like(log_alpha, 5.0)
        mask = get_mask(log_alpha, training=self.training)
        self._last_z_sum = mask.sum()

        if self.avg_activation is None:
            x = x * mask[None, None, :, None]
        else:
            avg = self.avg_activation[None, None, :, :]
            x = (x - avg) * mask[None, None, :, None] + avg

        if self.should_read_avg_activation:
            self.read_avg_activation += x.detach().sum(dim=0).sum(dim=0)
            self.bsz_sum += batch * seq_len

        return (x.view(batch, seq_len, self.num_heads * self.head_dim),)

    def reset_read_avg_activation(self):
        self.should_read_avg_activation = True
        self.read_avg_activation = torch.zeros(
            self.num_heads, self.head_dim, device=self.log_alpha_heads.device
        )
        self.bsz_sum = 0

    def get_avg_activation(self):
        if self.bsz_sum == 0 or not self.should_read_avg_activation:
            return None
        return self.read_avg_activation / self.bsz_sum

    def set_avg_activation(self, avg_activation):
        self.avg_activation = avg_activation.to(self.log_alpha_heads.device)


class PPTGpt2Block(GPT2Block):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx=layer_idx)
        self.attn = PPTGpt2Attention(config, layer_idx=layer_idx)


class PPTGpt2Model(GPT2Model):
    def __init__(self, config):
        super().__init__(config)
        self.h = nn.ModuleList(
            [PPTGpt2Block(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.post_init()

    def reset_read_avg_activation(self):
        for block in self.h:
            block.attn.reset_read_avg_activation()

    def reinit_log_alpha(self):
        """Reinitialise log_alpha gates to N(5, 0.1) — call after from_pretrained."""
        for block in self.h:
            block.attn.log_alpha_heads.data.normal_(mean=5.0, std=0.1)

    def get_num_alpha_params(self):
        return sum(block.attn.log_alpha_heads.numel() for block in self.h)

    def set_log_alpha_params(self, log_alpha_heads: torch.Tensor):
        """
        log_alpha_heads: [num_layers, num_heads]
        """
        for i, block in enumerate(self.h):
            block.attn.log_alpha_heads.data = log_alpha_heads[i]

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        # Run the standard GPT-2 forward pass
        outputs = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        )
        # Accumulate z_sum from all attention layers
        z_sum = sum(
            block.attn._last_z_sum
            for block in self.h
            if block.attn._last_z_sum is not None
        )
        return outputs, z_sum


class PPTGpt2LMHeadModel(GPT2LMHeadModel):
    def __init__(self, config):
        super().__init__(config)
        # Replace standard transformer with our PPT version (preserves lm_head + weight tying)
        self.transformer = PPTGpt2Model(config)
        self.sparsity_lambda_1 = nn.Parameter(torch.tensor(1.0))
        self.sparsity_lambda_2 = nn.Parameter(torch.tensor(1.0))
        self.num_alpha_params = self.transformer.get_num_alpha_params()
        self.tie_weights()

    def reset_read_avg_activation(self):
        self.transformer.reset_read_avg_activation()

    def get_num_alpha_params(self):
        return self.transformer.get_num_alpha_params()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        past_key_values=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        target_sparsity=None,
    ):
        transformer_outputs, z_sum = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        hidden_states = transformer_outputs[0]
        lm_logits = self.lm_head(hidden_states)

        lm_loss = None
        if labels is not None:
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous().to(lm_logits.device)
            lm_loss = CrossEntropyLoss()(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            )

        if target_sparsity is not None:
            current_sparsity = 1 - (z_sum / self.num_alpha_params)
            zs_loss = (
                self.sparsity_lambda_1 * (target_sparsity - current_sparsity)
                + self.sparsity_lambda_2 * (target_sparsity - current_sparsity) ** 2
            )
        else:
            current_sparsity = None
            zs_loss = None

        return CausalLMOutputWithPastZs(
            loss=lm_loss,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
            z_sum=z_sum,
            zs_loss=zs_loss,
            target_sparsity=target_sparsity,
            model_sparsity=current_sparsity,
        )
