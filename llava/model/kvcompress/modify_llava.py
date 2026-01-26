import math
from typing import List, Optional, Tuple, Union
from types import MethodType

import pdb
import torch
from torch import nn
import torch.utils.checkpoint

import torch.nn.functional as F
# from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    rotate_half,
    # apply_rotary_pos_emb,
    LlamaRotaryEmbedding,
    # apply_rotary_pos_emb,
)
import numpy as np
import sys

# from modeling_llama import LlamaForCausalLM
import types
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, LlamaLinearScalingRotaryEmbedding, LlamaDynamicNTKScalingRotaryEmbedding, LlamaAttention, LlamaDecoderLayer, LlamaModel, logger
from transformers.modeling_outputs import BaseModelOutputWithPast
import torch
import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
# import seaborn as sns

__all__ = ["H2OLlamaForCausalLM", "H2OLlamaAttention"]


from transformers.configuration_utils import PretrainedConfig

LLAMA_PRETRAINED_CONFIG_ARCHIVE_MAP = {}

class LlamaConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`LlamaModel`]. It is used to instantiate an LLaMA
    model according to the specified arguments, defining the model architecture. Instantiating a configuration with the
    defaults will yield a similar configuration to that of the LLaMA-7B.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.


    Args:
        vocab_size (`int`, *optional*, defaults to 32000):
            Vocabulary size of the LLaMA model. Defines the number of different tokens that can be represented by the
            `inputs_ids` passed when calling [`LlamaModel`]
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 11008):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer in the Transformer decoder.
        num_key_value_heads (`int`, *optional*):
            This is the number of key_value heads that should be used to implement Grouped Query Attention. If
            `num_key_value_heads=num_attention_heads`, the model will use Multi Head Attention (MHA), if
            `num_key_value_heads=1 the model will use Multi Query Attention (MQA) otherwise GQA is used. When
            converting a multi-head checkpoint to a GQA checkpoint, each group key and value head should be constructed
            by meanpooling all the original heads within that group. For more details checkout [this
            paper](https://arxiv.org/pdf/2305.13245.pdf). If it is not specified, will default to
            `num_attention_heads`.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function (function or string) in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 2048):
            The maximum sequence length that this model might ever be used with. Llama 1 supports up to 2048 tokens,
            Llama 2 up to 4096, CodeLlama up to 16384.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            The epsilon used by the rms normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether or not the model should return the last key/values attentions (not used by all models). Only
            relevant if `config.is_decoder=True`.
        pad_token_id (`int`, *optional*):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning of stream token id.
        eos_token_id (`int`, *optional*, defaults to 2):
            End of stream token id.
        pretraining_tp (`int`, *optional*, defaults to 1):
            Experimental feature. Tensor parallelism rank used during pretraining. Please refer to [this
            document](https://huggingface.co/docs/transformers/parallelism) to understand more about it. This value is
            necessary to ensure exact reproducibility of the pretraining results. Please refer to [this
            issue](https://github.com/pytorch/pytorch/issues/76232).
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie weight embeddings
        rope_theta (`float`, *optional*, defaults to 10000.0):
            The base period of the RoPE embeddings.
        rope_scaling (`Dict`, *optional*):
            Dictionary containing the scaling configuration for the RoPE embeddings. Currently supports two scaling
            strategies: linear and dynamic. Their scaling factor must be a float greater than 1. The expected format is
            `{"type": strategy name, "factor": scaling factor}`. When using this flag, don't update
            `max_position_embeddings` to the expected new maximum. See the following thread for more information on how
            these scaling strategies behave:
            https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/. This is an
            experimental feature, subject to breaking API changes in future versions.
        attention_bias (`bool`, defaults to `False`, *optional*, defaults to `False`):
            Whether to use a bias in the query, key, value and output projection layers during self-attention.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.

    ```python
    >>> from transformers import LlamaModel, LlamaConfig

    >>> # Initializing a LLaMA llama-7b style configuration
    >>> configuration = LlamaConfig()

    >>> # Initializing a model from the llama-7b style configuration
    >>> model = LlamaModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "llama"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=11008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=None,
        hidden_act="silu",
        max_position_embeddings=2048,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        pretraining_tp=1,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.pretraining_tp = pretraining_tp
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self._rope_scaling_validation()
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def _rope_scaling_validation(self):
        """
        Validate the `rope_scaling` configuration.
        """
        if self.rope_scaling is None:
            return

        if not isinstance(self.rope_scaling, dict) or len(self.rope_scaling) != 2:
            raise ValueError(
                "`rope_scaling` must be a dictionary with with two fields, `type` and `factor`, "
                f"got {self.rope_scaling}"
            )
        rope_scaling_type = self.rope_scaling.get("type", None)
        rope_scaling_factor = self.rope_scaling.get("factor", None)
        if rope_scaling_type is None or rope_scaling_type not in ["linear", "dynamic"]:
            raise ValueError(
                f"`rope_scaling`'s type field must be one of ['linear', 'dynamic'], got {rope_scaling_type}"
            )
        if rope_scaling_factor is None or not isinstance(rope_scaling_factor, float) or rope_scaling_factor <= 1.0:
            raise ValueError(f"`rope_scaling`'s factor field must be a float > 1, got {rope_scaling_factor}")



def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


# the same as the original code 
def _make_causal_mask(
    bsz: int, tgt_len: int, past_key_values_length: int, dtype: torch.dtype, device: torch.device):
    """
    Make causal mask used for bi-directional self-attention.
    """
    mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


def apply_rotary_pos_emb_single(x, cos, sin, position_ids):
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    x_embed = (x * cos) + (rotate_half(x) * sin)
    return x_embed


        

def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class PoolingWindowLlamaAttention_drop(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self._init_rope()

        if not hasattr(self.config, 'kernel_size'):

            self.config.kernel_size = 7

        if not hasattr(self.config, 'pooling'):

            self.config.pooling = 'maxpool'
        
        self.kv_cache = PoolingKVCache_LayerWise(
            hh_size=config.hh_size,
            recent_size=config.recent_size,
            k_seq_dim=2,
            v_seq_dim=2,
            hh_ratio=config.hh_ratio,
            recent_ratio=config.recent_ratio,
            kernel_size = self.config.kernel_size,
            pooling = self.config.pooling
         )

    def _init_rope(self):
        if self.config.rope_scaling is None:
            self.rotary_emb = LlamaRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = LlamaLinearScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = LlamaDynamicNTKScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _clean_cache(self):
        self.kv_cache._clean_scores()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        bsz, q_len, _ = hidden_states.size()
        # name = "hidden/hid"+str(self.config.layer_idx)+'.pt'
        # torch.save(hidden_states[0],name)
        # if self.config.layer_idx==31:
        #     pdb.set_trace()
        # print('hidden_states', hidden_states.shape)
        if self.config.pretraining_tp > 1:
            key_value_slicing = (
                self.num_key_value_heads * self.head_dim
            ) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [
                F.linear(hidden_states, query_slices[i])
                for i in range(self.config.pretraining_tp)
            ]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [
                F.linear(hidden_states, key_slices[i])
                for i in range(self.config.pretraining_tp)
            ]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [
                F.linear(hidden_states, value_slices[i])
                for i in range(self.config.pretraining_tp)
            ]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)
        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        # remake causal mask
        # pdb.set_trace()
        attention_mask = _make_causal_mask(
            bsz=bsz,
            tgt_len=q_len,
            past_key_values_length=past_key_value[0].shape[-2] if past_key_value is not None else 0,
            dtype=query_states.dtype,
            device=query_states.device,
        )

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]

        position_length = kv_seq_len
        if not position_ids.nelement() > 1:
            if position_length < position_ids.item()+1:
                position_length = position_ids.item()+1

        cos, sin = self.rotary_emb(value_states, seq_len=position_length)
        ### Shift Pos: query pos is min(cache_size, idx)
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
        query_states = apply_rotary_pos_emb_single(query_states, cos, sin, position_ids)
        key_states = apply_rotary_pos_emb_single(key_states, cos, sin, position_ids)

        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(
            self.head_dim
        )

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask
        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )

        ######################## new add here for the pooling windows kv ####################################
        # pdb.set_trace()
        # name = "attn/attn"+str(self.config.layer_idx)+'.pt'
        # torch.save(attn_weights[0][0],name)
        # if self.config.layer_idx==31:
        #     pdb.set_trace()
        # print('hidden_states', hidden_states.shape)
        
        past_key_value = self.kv_cache(past_key_value, query_states, attn_weights.detach().clone(), attention_mask)
        # print('kv_cache shpae', past_key_value[0].shape)

        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(
                self.hidden_size // self.config.pretraining_tp, dim=2
            )
            o_proj_slices = self.o_proj.weight.split(
                self.hidden_size // self.config.pretraining_tp, dim=1
            )
            attn_output = sum(
                [
                    F.linear(attn_output[i], o_proj_slices[i])
                    for i in range(self.config.pretraining_tp)
                ]
            )
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None
        # if self.config.layer_idx==31:
        #     pdb.set_trace()
        return attn_output, attn_weights, past_key_value

class PoolingKVCache_LayerWise:

    def __init__(
        self,
        hh_size=4,
        recent_size=512,
        k_seq_dim=2,
        v_seq_dim=2,
        hh_ratio=None,
        recent_ratio=None,
        ######### add for pooling window ##############
        kernel_size=None,
        pooling=None,

    ):
        # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
        self.hh_size = hh_size
        self.recent_size = recent_size
        self.cache_size = hh_size + recent_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.hh_score = None
        self.hh_ratio = hh_ratio
        self.recent_ratio = recent_ratio


        ############## add for pooling window #################

        # self.window_size = window_size
        # self.max_capacity_prompt = max_capacity_prompt
        # assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        # pdb.set_trace()


        print(f"SnapKVCache-LayerWise: {hh_ratio}, {recent_ratio}")

    def _clean_scores(self):
        self.hh_score = None

    def __call__(self, past_key_values=None, query_states=None, attn_score_cache=None, attention_mask=None):
        # pdb.set_trace()
        if attn_score_cache.shape[-2]>1:
            self.hh_size = int(attn_score_cache.shape[-1] * self.hh_ratio)
            self.recent_size = int(attn_score_cache.shape[-1] * self.recent_ratio)
            self.cache_size = self.hh_size + self.recent_size
            
            ####### add new here ###########################
 
            key_states = past_key_values[0]
            value_states = past_key_values[1]


            assert key_states.shape[-2] == query_states.shape[-2]

            bsz, num_heads, q_len, head_dim = query_states.shape

            if q_len < self.cache_size:

                return key_states, value_states

            else:

                attn_weights = torch.matmul(query_states[..., -self.recent_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)

                mask = torch.full((self.recent_size, self.recent_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
                mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
                mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
                mask = mask.to(attn_weights.device)
                attention_mask = mask[None, None, :, :]

                attn_weights[:, :, -self.recent_size:, -self.recent_size:] += attention_mask

                attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
                attn_weights_sum = attn_weights[:, :, -self.recent_size:, : -self.recent_size].sum(dim = -2)
                if self.pooling == 'avgpool':
                    attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
                elif self.pooling == 'maxpool':
                    attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
                else:
                    raise ValueError('Pooling method not supported')
                indices = attn_cache.topk(self.cache_size - self.recent_size, dim=-1).indices  # here is important token rate hh_size
                indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
                k_past_compress = key_states[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
                v_past_compress = value_states[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
                k_cur = key_states[:, :, -self.recent_size:, :]
                v_cur = value_states[:, :, -self.recent_size:, :]
                key_states = torch.cat([k_past_compress, k_cur], dim = 2)
                value_states = torch.cat([v_past_compress, v_cur], dim = 2)

                return (key_states, value_states)
        else:
            # directly return key and values without any operation
            return past_key_values
        

    
################ours####################
def calculate_entropy(attention_scores):
    attention_scores = attention_scores.to(torch.float32)
    attention_scores = attention_scores/attention_scores.sum(-1).unsqueeze(-1)
    # pdb.set_trace()
    # entropy = torch.sum(attention_scores,dim=-1).mean().item()
    # entropy1 = torch.sum(attention_scores[:,:,35:35+576] + 1e-10,dim=-1).mean().item()
    entropy2 = torch.mean(attention_scores,dim=-1).mean().item()
    entropy3 = torch.mean(attention_scores[:,:,35:35+576] + 1e-10,dim=-1).mean().item()
    
    rate2 = entropy3/entropy2
    
    return rate2

pre_entropy = 1
flag = True

class oursKVCache_LayerWise:
    def __init__(
        self,
        hh_size=4,
        recent_size=512,
        k_seq_dim=2,
        v_seq_dim=2,
        hh_ratio=None,
        recent_ratio=None,
        kernel_size=None,
        pooling=None,
        layer_idx = None,
    ):
        # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
        self.hh_size = hh_size
        self.recent_size = recent_size
        self.cache_size = hh_size + recent_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.hh_score = None
        self.hh_ratio = hh_ratio
        self.recent_ratio = recent_ratio
        self.layer_idx = layer_idx

        ############## add for pooling window #################

        # self.window_size = window_size
        # self.max_capacity_prompt = max_capacity_prompt
        # assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.beta=2
        self.layer_nums = 32
        self.mid_layer = 13
        # self.pre_entropy = 1
        # self.flag = True
        # pdb.set_trace()


        print(f"oursKVCache-LayerWise: {hh_ratio}, {recent_ratio}")

    def _clean_scores(self):
        self.hh_score = None
        global pre_entropy, flag
        pre_entropy = 1
        flag = True

    def __call__(self, past_key_values=None, query_states=None, attn_score_cache=None, attention_mask=None):
        # pdb.set_trace()
        if attn_score_cache.shape[-2]>1:
            self.hh_size = int(attn_score_cache.shape[-1] * self.hh_ratio)
            self.recent_size = int(attn_score_cache.shape[-1] * self.recent_ratio)
            self.cache_size = self.hh_size + self.recent_size
            
            ####### add new here ###########################
 
            key_states = past_key_values[0]
            value_states = past_key_values[1]
            # pdb.set_trace()

            assert key_states.shape[-2] == query_states.shape[-2]

            bsz, num_heads, q_len, head_dim = query_states.shape

            # min_num = self.hh_size // self.beta
            # max_num = self.hh_size * 2 - min_num
            # if self.layer_idx<10:
            #     if max_num >= q_len - self.recent_size:
            #         max_num = q_len - self.recent_size
            #         min_num = self.hh_size * 2 - max_num
                
            #     steps = (max_num - min_num) // (self.mid_layer - 1)
            #     self.hh_size = max_num - self.layer_idx * steps
            # else:
            #     if max_num >= q_len - self.recent_size:
            #         max_num = q_len - self.recent_size
            #         min_num = self.hh_size * 2 - max_num
                
            #     steps = (max_num - min_num) // (self.layer_nums - self.mid_layer)
            #     self.hh_size = min_num + self.layer_idx * steps
            # pdb.set_trace()

            if q_len < self.cache_size:
                return key_states, value_states
            else:
                attn_weights = torch.matmul(query_states[..., -self.recent_size:, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)
                # image_attn_weights = torch.matmul(query_states[..., 35+576-self.recent_size:35+576, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)

                mask = torch.full((self.recent_size, self.recent_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
                mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
                mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
                mask = mask.to(attn_weights.device)
                attention_mask = mask[None, None, :, :]
                # pdb.set_trace()
                # mask2 = torch.full((1, 32, self.recent_size, q_len-611), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
                # mask2[:, :, -self.recent_size:, :self.recent_size] = attention_mask
                # attention_mask2 = mask2.to(attn_weights.device)
                # # pdb.set_trace()
                # image_attn_weights[:,:,-self.recent_size:,611:]+=attention_mask2

                attn_weights[:, :, -self.recent_size:, -self.recent_size:] += attention_mask

                # image_attn_weights = nn.functional.softmax(image_attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
                attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

                attn_weights_sum = attn_weights[:, :, -self.recent_size:, : -self.recent_size].sum(dim = -2)
                # image_attn_weights_sum = image_attn_weights[:, :, -self.recent_size:, : -self.recent_size].sum(dim = -2)
                if self.pooling == 'avgpool':
                    attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
                elif self.pooling == 'maxpool':
                    # image_attn_cache = F.max_pool1d(image_attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
                    # attn_cache2 = F.max_pool1d(attn_weights_sum, kernel_size = 3, padding=1, stride=1)
                    attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
                else:
                    raise ValueError('Pooling method not supported')
                ####add#####
                # pdb.set_trace()
                global pre_entropy, flag
                if flag:
                    print(self.layer_idx)
                    entroy = calculate_entropy(attn_weights_sum)
                    delta = pre_entropy-entroy
                    pre_entropy = entroy
                    if delta>0.4:
                        flag=False
                    
                # rate = calculate_entropy(attn_cache)
                # print(attn_cache[:,:,self.image_position:self.image_position+576].sum()/attn_cache.sum())
                if flag:
                    image_position = self.image_position.clone()
                    for i in range(self.image_position.shape[0]):
                        image_position[i] = image_position[i] + 575 * i
                    anti_image_mask = torch.full((attn_cache.shape[1], attn_cache.shape[2]), 0)
                    anti_text_mask = torch.full((attn_cache.shape[1], attn_cache.shape[2]), -65504)
                    for i in range(self.image_position.shape[0]):
                        anti_image_mask[:, image_position[i]:image_position[i]+576] = -65504
                        anti_text_mask[:, image_position[i]:image_position[i]+576] = 0
                    anti_image_mask = anti_image_mask.unsqueeze(0).to(device=attn_cache.device, dtype=attn_cache.dtype)
                    anti_text_mask = anti_text_mask.unsqueeze(0).to(device=attn_cache.device, dtype=attn_cache.dtype)
                    # pdb.set_trace()
                    # if self.layer_idx==1:
                    #     self.image_ratio = 0.8
                    # else:
                    #     self.image_ratio = 0.7
                    # pdb.set_trace()
                    # print(rate)
                    # self.image_ratio = np.clip(rate,0.5,0.75).item()
                    self.image_ratio = 0.5
                    # pdb.set_trace()
                    # print(calculate_entropy(attn_cache))
                    # self.image_ratio = attn_cache[:,:,self.image_position:self.image_position+576].sum()/attn_cache.sum()

                    image_size = int(self.hh_size*self.image_ratio)
                    text_size = self.hh_size-image_size
                    # pdb.set_trace()
                    mask_image_attn_cache = attn_cache + anti_image_mask
                    mask_text_attn_cache =  attn_cache + anti_text_mask
                    # pdb.set_trace()
                    text_indices = mask_image_attn_cache.topk(text_size,dim=-1).indices
                    image_indices = mask_text_attn_cache.topk(image_size,dim=-1).indices
                    indices = torch.cat([text_indices,image_indices],dim=-1)
                # pdb.set_trace()
                #####add#######
                else:
                    # pdb.set_trace()
                    indices = attn_cache.topk(self.hh_size, dim=-1).indices  # here is important token rate hh_size
                indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
                k_past_compress = key_states[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
                v_past_compress = value_states[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
                k_cur = key_states[:, :, -self.recent_size:, :]
                v_cur = value_states[:, :, -self.recent_size:, :]
                key_states = torch.cat([k_past_compress, k_cur], dim = 2)
                value_states = torch.cat([v_past_compress, v_cur], dim = 2)

                return (key_states, value_states)
        else:
            # directly return key and values without any operation
            return past_key_values

# class oursKVCache_LayerWise:
#     def __init__(
#         self,
#         hh_size=4,
#         recent_size=512,
#         k_seq_dim=2,
#         v_seq_dim=2,
#         hh_ratio=None,
#         recent_ratio=None,
#         kernel_size=None,
#         pooling=None,
#         layer_idx = None,
#     ):
#         # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
#         self.hh_size = hh_size
#         self.recent_size = recent_size
#         self.cache_size = hh_size + recent_size
#         self.k_seq_dim = k_seq_dim
#         self.v_seq_dim = v_seq_dim
#         self.hh_score = None
#         self.hh_ratio = hh_ratio
#         self.recent_ratio = recent_ratio
#         self.layer_idx = layer_idx

#         ############## add for pooling window #################

#         # self.window_size = window_size
#         # self.max_capacity_prompt = max_capacity_prompt
#         # assert self.max_capacity_prompt - self.window_size > 0
#         self.kernel_size = kernel_size
#         self.pooling = pooling
#         self.beta=2
#         self.layer_nums = 32
#         self.mid_layer = 13
#         # pdb.set_trace()


#         print(f"oursh2oKVCache-LayerWise: {hh_ratio}, {recent_ratio}")

#     def _clean_scores(self):
#         self.hh_score = None

#     def __call__(self, past_key_values=None, query_states=None, attn_score_cache=None, attention_mask=None):
#         # pdb.set_trace()
#         if attn_score_cache.shape[-2]>1:
#             self.hh_size = int(attn_score_cache.shape[-1] * self.hh_ratio)
#             self.recent_size = int(attn_score_cache.shape[-1] * self.recent_ratio)
#             self.cache_size = self.hh_size + self.recent_size
            
#             ####### add new here ###########################
 
#             key_states = past_key_values[0]
#             value_states = past_key_values[1]
#             # pdb.set_trace()

#             assert key_states.shape[-2] == query_states.shape[-2]

#             bsz, num_heads, q_len, head_dim = query_states.shape

#             # min_num = self.hh_size // self.beta
#             # max_num = self.hh_size * 2 - min_num
#             # if self.layer_idx<10:
#             #     if max_num >= q_len - self.recent_size:
#             #         max_num = q_len - self.recent_size
#             #         min_num = self.hh_size * 2 - max_num
                
#             #     steps = (max_num - min_num) // (self.mid_layer - 1)
#             #     self.hh_size = max_num - self.layer_idx * steps
#             # else:
#             #     if max_num >= q_len - self.recent_size:
#             #         max_num = q_len - self.recent_size
#             #         min_num = self.hh_size * 2 - max_num
                
#             #     steps = (max_num - min_num) // (self.layer_nums - self.mid_layer)
#             #     self.hh_size = min_num + self.layer_idx * steps
#             # pdb.set_trace()

#             if q_len < self.cache_size:
#                 return key_states, value_states
#             else:
#                 attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(head_dim)
#                 # image_attn_weights = torch.matmul(query_states[..., 35+576-self.recent_size:35+576, :], key_states.transpose(2, 3)) / math.sqrt(head_dim)

#                 mask = torch.full((q_len, q_len), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
#                 mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
#                 mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
#                 mask = mask.to(attn_weights.device)
#                 attention_mask = mask[None, None, :, :]
#                 # pdb.set_trace()
#                 # mask2 = torch.full((1, 32, self.recent_size, q_len-611), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
#                 # mask2[:, :, -self.recent_size:, :self.recent_size] = attention_mask
#                 # attention_mask2 = mask2.to(attn_weights.device)
#                 # # pdb.set_trace()
#                 # image_attn_weights[:,:,-self.recent_size:,611:]+=attention_mask2

#                 attn_weights += attention_mask
#                 # pdb.set_trace()

#                 # image_attn_weights = nn.functional.softmax(image_attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
#                 attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

#                 attn_cache = attn_weights[:, :, :, : -self.recent_size].sum(dim = -2)
#                 # image_attn_weights_sum = image_attn_weights[:, :, -self.recent_size:, : -self.recent_size].sum(dim = -2)
#                 # if self.pooling == 'avgpool':
#                 #     attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
#                 # elif self.pooling == 'maxpool':
#                 #     # image_attn_cache = F.max_pool1d(image_attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
#                 #     # attn_cache2 = F.max_pool1d(attn_weights_sum, kernel_size = 3, padding=1, stride=1)
#                 #     attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
#                 # else:
#                 #     raise ValueError('Pooling method not supported')
#                 ####add#####
#                 # pdb.set_trace()
#                 print(calculate_entropy(attn_weights_sum))
#                 # rate = calculate_entropy(attn_cache)
#                 # print(attn_cache[:,:,self.image_position:self.image_position+576].sum()/attn_cache.sum())
#                 if self.layer_idx<2:
#                     image_position = self.image_position.clone()
#                     for i in range(self.image_position.shape[0]):
#                         image_position[i] = image_position[i] + 575 * i
#                     anti_image_mask = torch.full((attn_cache.shape[1], attn_cache.shape[2]), 0)
#                     anti_text_mask = torch.full((attn_cache.shape[1], attn_cache.shape[2]), -65504)
#                     for i in range(self.image_position.shape[0]):
#                         anti_image_mask[:, image_position[i]:image_position[i]+576] = -65504
#                         anti_text_mask[:, image_position[i]:image_position[i]+576] = 0
#                     anti_image_mask = anti_image_mask.unsqueeze(0).to(device=attn_cache.device, dtype=attn_cache.dtype)
#                     anti_text_mask = anti_text_mask.unsqueeze(0).to(device=attn_cache.device, dtype=attn_cache.dtype)
#                     # pdb.set_trace()
#                     # if self.layer_idx==1:
#                     #     self.image_ratio = 0.8
#                     # else:
#                     #     self.image_ratio = 0.7
#                     # pdb.set_trace()
#                     # print(rate)
#                     # self.image_ratio = np.clip(rate,0.5,0.75).item()
#                     self.image_ratio = 0.5
#                     # pdb.set_trace()
#                     # print(calculate_entropy(attn_cache))
#                     # self.image_ratio = attn_cache[:,:,self.image_position:self.image_position+576].sum()/attn_cache.sum()

#                     image_size = int(self.hh_size*self.image_ratio)
#                     text_size = self.hh_size-image_size
#                     # pdb.set_trace()
#                     mask_image_attn_cache = attn_cache + anti_image_mask
#                     mask_text_attn_cache =  attn_cache + anti_text_mask
#                     # pdb.set_trace()
#                     text_indices = mask_image_attn_cache.topk(text_size,dim=-1).indices
#                     image_indices = mask_text_attn_cache.topk(image_size,dim=-1).indices
#                     indices = torch.cat([text_indices,image_indices],dim=-1)
#                 # pdb.set_trace()
#                 #####add#######
#                 else:
#                     # pdb.set_trace()
#                     indices = attn_cache.topk(self.hh_size, dim=-1).indices  # here is important token rate hh_size
#                 indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
#                 k_past_compress = key_states[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
#                 v_past_compress = value_states[:, :, :-self.recent_size, :].gather(dim = 2, index = indices)
#                 k_cur = key_states[:, :, -self.recent_size:, :]
#                 v_cur = value_states[:, :, -self.recent_size:, :]
#                 key_states = torch.cat([k_past_compress, k_cur], dim = 2)
#                 value_states = torch.cat([v_past_compress, v_cur], dim = 2)

#                 return (key_states, value_states)
#         else:
#             # directly return key and values without any operation
#             return past_key_values

class oursLlamaAttention_drop(PoolingWindowLlamaAttention_drop):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.kv_cache = oursKVCache_LayerWise(
            hh_size=config.hh_size,
            recent_size=config.recent_size,
            k_seq_dim=2,
            v_seq_dim=2,
            hh_ratio=config.hh_ratio,
            recent_ratio=config.recent_ratio,
            kernel_size = self.config.kernel_size,
            pooling = self.config.pooling,
            layer_idx=self.config.layer_idx
         )