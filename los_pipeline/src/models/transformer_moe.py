from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn


@dataclass
class TransformerMoEConfig:
    d_model: int = 192
    nhead: int = 8
    num_layers: int = 3
    dim_feedforward: int = 384
    dropout: float = 0.1
    activation: str = "gelu"
    num_experts: int = 4
    expert_hidden_dim: int = 256
    pooling: str = "attention"  # "attention" | "mean" | "cls"
    moe_top_k: int = 2
    load_balance_alpha: float = 0.2


@dataclass
class TransformerMoEOutput:
    point: torch.Tensor
    quantiles: Optional[torch.Tensor]
    aux_loss: torch.Tensor
    routing: List[Dict[str, torch.Tensor]]
    pool_weights: Optional[torch.Tensor] = None  # (B, T) softmax weights over timesteps


class AttentionPooling(nn.Module):
    """
    Learns a scalar relevance score per timestep then takes a softmax-weighted sum.

    score_t = W h_t          (B, T, D) -> (B, T)
    weight_t = softmax(score) over T
    pooled   = Σ_t weight_t * h_t   -> (B, D)

    Why this helps for LOS:
    - Mean pooling gives equal weight to every hour, diluting the clinical
      signal that predicts long stays (e.g. deteriorating vitals at t22-t23).
    - Attention pooling lets the model concentrate on the highest-signal
      timesteps per patient, so long-stay patients with late deterioration
      and short-stay patients with stable early vitals can both be handled.
    - pool_weights (B, T) are returned for downstream interpretability.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(
        self,
        h: torch.Tensor,                            # (B, T, D)
        key_padding_mask: Optional[torch.Tensor] = None,  # (B, T) True = padded
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(h).squeeze(-1)          # (B, T)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.bool(), float("-inf"))
        weights = torch.softmax(scores, dim=-1)     # (B, T)
        pooled  = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (B, D)
        return pooled, weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len]
        return self.dropout(x)


class MoEFeedForward(nn.Module):
    def __init__(self, d_model: int, config: TransformerMoEConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = max(1, min(config.moe_top_k, self.num_experts))
        hidden = config.expert_hidden_dim
        activation = config.activation.lower()
        if activation == "relu":
            activation_cls = nn.ReLU
        elif activation == "gelu":
            activation_cls = nn.GELU
        elif activation == "silu":
            activation_cls = nn.SiLU
        else:
            raise ValueError(f"Unsupported activation {config.activation}")
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, hidden),
                activation_cls(),
                nn.Linear(hidden, d_model),
            )
            for _ in range(self.num_experts)
        ])
        self.gate = nn.Linear(d_model, self.num_experts)
        self.dropout = nn.Dropout(config.dropout)


    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # logits: (B, S, E)
        logits = self.gate(x)
    
        topk_vals, topk_indices = torch.topk(logits, self.top_k, dim=-1)
    
        gates = torch.softmax(topk_vals, dim=-1)
        if gates.dtype != logits.dtype:
            gates = gates.to(logits.dtype)
    
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=2)  # (B, S, E, D)
        if expert_outputs.dtype != logits.dtype:
            expert_outputs = expert_outputs.to(logits.dtype)
    
        full_gates = logits.new_zeros(logits.shape)
        topk_indices = topk_indices.long()
    
        full_gates.scatter_(-1, topk_indices, gates)
    
        combined = torch.sum(full_gates.unsqueeze(-1) * expert_outputs, dim=2)
        combined = self.dropout(combined)
    
        probs = torch.softmax(logits, dim=-1)
    
        importance = full_gates.mean(dim=(0, 1))
        load = importance
        eps = torch.finfo(full_gates.dtype).eps
        entropy = -(full_gates.clamp(min=eps) * torch.log(full_gates.clamp(min=eps))).sum(dim=-1).mean()
    
        time_distribution = full_gates.mean(dim=0)  # (S, E)
    
        load_loss = torch.sum(probs.mean(dim=(0, 1)) * load) * self.num_experts
        load_loss = load_loss.to(logits.dtype)
    
        stats = {
            "importance": importance.detach(),
            "load": load.detach(),
            "avg_gates": full_gates.mean(dim=(0, 1)).detach(),
            "entropy": entropy.detach(),
            "time_distribution": time_distribution.detach(),
        }
        return combined, load_loss, stats



class TransformerMoEEncoderLayer(nn.Module):
    def __init__(self, config: TransformerMoEConfig) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.nhead,
            dropout=config.dropout,
            batch_first=True,
        )
        self.moe = MoEFeedForward(config.d_model, config)
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # Pre-LN: norm before sublayer, residual around sublayer
        x_norm = self.norm1(x)
        attn_output, _ = self.self_attn(x_norm, x_norm, x_norm, key_padding_mask=src_key_padding_mask)
        x = x + self.dropout1(attn_output)
        x_norm = self.norm2(x)
        ff_output, load_loss, stats = self.moe(x_norm)
        x = x + self.dropout2(ff_output)
        return x, load_loss, stats


class TransformerMoERegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        config: TransformerMoEConfig,
        quantiles: Optional[List[float]] = None,
        static_dim: int = 0,
    ) -> None:
        super().__init__()
        self.config = config
        self.quantiles = quantiles or []
        self.static_dim = static_dim
        self.input_proj = nn.Linear(input_dim, config.d_model)
        self.layers = nn.ModuleList([TransformerMoEEncoderLayer(config) for _ in range(config.num_layers)])
        self.positional_encoding = PositionalEncoding(config.d_model, dropout=config.dropout)
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        if config.pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        else:
            self.cls_token = None

        if config.pooling == "attention":
            self.attn_pool = AttentionPooling(config.d_model)
        else:
            self.attn_pool = None

        # Static feature projection (if any static features exist)
        # Architecture: Linear Embedding -> GELU -> Dropout(0.1) -> Linear Projection -> LayerNorm
        if static_dim > 0:
            self.static_embedding = nn.Linear(static_dim, config.d_model)
            self.static_activation = nn.GELU()
            self.static_dropout = nn.Dropout(p=0.1)
            self.static_projection = nn.Linear(config.d_model, config.d_model)
            self.static_norm = nn.LayerNorm(config.d_model)
        else:
            self.static_embedding = None
            self.static_activation = None
            self.static_dropout = None
            self.static_projection = None
            self.static_norm = None

        # Output heads now take d_model (from pooled dynamic) + d_model (from static) if static exists
        output_dim = config.d_model * 2 if static_dim > 0 else config.d_model

        # LayerNorm after concatenation
        self.combined_norm = nn.LayerNorm(output_dim)

        head_hidden = output_dim // 2
        self.point_head = nn.Sequential(
            nn.Linear(output_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(head_hidden, 1),
        )
        self.quantile_head = (
            nn.Sequential(
                nn.Linear(output_dim, head_hidden),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(head_hidden, len(self.quantiles)),
            ) if self.quantiles else None
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _prepare_inputs(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        if self.cls_token is not None:
            batch_size = x.size(0)
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            h = torch.cat([cls_tokens, h], dim=1)
        h = self.positional_encoding(h)
        return h

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        static: Optional[torch.Tensor] = None,
    ) -> TransformerMoEOutput:
        # Only dynamic features go through transformer encoder
        h = self._prepare_inputs(x)
        aux_losses: List[torch.Tensor] = []
        routing: List[Dict[str, torch.Tensor]] = []

        # Self-attention on dynamic features only
        for layer in self.layers:
            h, load_loss, stats = layer(h, src_key_padding_mask=src_key_padding_mask)
            aux_losses.append(load_loss)
            routing.append(stats)

        h = self.norm(h)
        pool_weights: Optional[torch.Tensor] = None
        if self.config.pooling == "attention" and self.attn_pool is not None:
            pooled, pool_weights = self.attn_pool(h, key_padding_mask=src_key_padding_mask)
        elif self.config.pooling == "cls" and self.cls_token is not None:
            pooled = h[:, 0]
        else:
            pooled = h.mean(dim=1)
        pooled = self.dropout(pooled)

        # Combine with static features after pooling
        # Static branch: Embedding -> GELU -> Dropout(0.1) -> Projection -> LayerNorm
        if static is not None and self.static_embedding is not None:
            h_static = self.static_embedding(static)
            h_static = self.static_activation(h_static)
            h_static = self.static_dropout(h_static)
            h_static = self.static_projection(h_static)
            h_static = self.static_norm(h_static)
            combined = torch.cat([pooled, h_static], dim=-1)
        else:
            combined = pooled

        # Apply LayerNorm after concatenation
        combined = self.combined_norm(combined)

        point = self.point_head(combined).squeeze(-1)
        quantiles = None
        if self.quantile_head is not None:
            quantiles = self.quantile_head(combined)

        aux_loss = torch.stack(aux_losses).mean() if aux_losses else torch.tensor(0.0, device=x.device)

        return TransformerMoEOutput(
            point=point,
            quantiles=quantiles,
            aux_loss=aux_loss,
            routing=routing,
            pool_weights=pool_weights.detach() if pool_weights is not None else None,
        )



