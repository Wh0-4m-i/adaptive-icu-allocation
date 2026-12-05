"""
CSDI Implementation

Contains both the original CSDINetwork and the ImprovedCSDINetwork variants.
"""
from __future__ import annotations
import math
from typing import Optional, Tuple, Literal
import torch
from torch import nn
import torch.nn.functional as F


# ---------- Time Embedding ----------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        param_dtype = next(self.proj.parameters()).dtype
        dtype = t.dtype if torch.is_floating_point(t) else param_dtype

        half_dim = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, half_dim, device=device, dtype=dtype)
            / max(half_dim - 1, 1)
        )
        args = t.to(dtype).unsqueeze(-1) * freqs.unsqueeze(0)
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if embedding.shape[-1] < self.embed_dim:
            embedding = torch.nn.functional.pad(
                embedding, (0, self.embed_dim - embedding.shape[-1])
            )
        return self.proj(embedding)


# ---------- Transformer Block ----------
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


# ---------- CSDI Core ----------
class CSDINetwork(nn.Module):
    """
    input_mode:
      - 'noisy_mask_time'           -> concat [noisy, mask, time]       = 2*C + 1
      - 'noisy_cond_mask_time'      -> concat [noisy, cond, mask, time] = 3*C + 1
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
        input_mode: str = "noisy_cond_mask_time",
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.input_mode = input_mode
        self._logged_once = False

        if input_mode == "noisy_mask_time":
            input_dim = feature_dim * 2 + 1
        elif input_mode == "noisy_cond_mask_time":
            input_dim = feature_dim * 3 + 1
        else:
            raise ValueError(f"Unknown input_mode: {input_mode}")

        print(f"[CSDI] feature_dim={feature_dim}, mode={input_mode}, in_features={input_dim}")

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.time_embed = SinusoidalTimeEmbedding(hidden_dim)
        self.layers = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, dropout) for _ in range(num_layers)
        ])
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(
        self,
        noisy_sample: torch.Tensor,
        conditional_sample: Optional[torch.Tensor],
        observation_mask: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        B, T, C = noisy_sample.shape
        dtype = noisy_sample.dtype

        if conditional_sample is None:
            conditional_sample = noisy_sample * observation_mask

        conditional_sample = conditional_sample.to(dtype)
        observation_mask = observation_mask.to(dtype).clamp(0.0, 1.0)

        time_feat = timesteps.to(dtype).view(B, 1, 1).expand(B, T, 1)

        if self.input_mode == "noisy_mask_time":
            emb_input = torch.cat([noisy_sample, observation_mask, time_feat], dim=-1)
        else:
            emb_input = torch.cat([noisy_sample, conditional_sample, observation_mask, time_feat], dim=-1)

        if not self._logged_once:
            print(f"[CSDI] emb_input={emb_input.size(-1)}, expected={self.input_proj.in_features}")
            self._logged_once = True

        assert emb_input.size(-1) == self.input_proj.in_features, \
            f"in_features mismatch: got {emb_input.size(-1)}, need {self.input_proj.in_features}"

        h = self.input_proj(emb_input)

        time_emb = self.time_embed(timesteps)
        while time_emb.dim() < h.dim():
            time_emb = time_emb.unsqueeze(1)
        h = h + time_emb

        for layer in self.layers:
            h = layer(h)

        predicted_noise = self.output_proj(h)
        return predicted_noise


# ---------- Improved Transformer Block with Time/Feature Separation ----------
class ImprovedTransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float,
        use_time_feature_separation: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dim)

        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, seq_len=None, num_features=None) -> torch.Tensor:
        # Standard attention
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        h = self.norm1(x + self.dropout(attn_out))
        
        # Feed-forward
        ff_out = self.ff(h)
        out = self.norm2(h + self.dropout(ff_out))
        return out

# ---------- Improved CSDI Network with Skip Connections ----------
class ImprovedCSDINetwork(nn.Module):
    """
    Enhanced CSDI Network combining best practices:
    - Time/feature separation for better temporal modeling
    - Skip connections for improved gradient flow
    - Configurable architecture
    - Better numerical stability

    Args:
        feature_dim: Number of features in the time series
        hidden_dim: Hidden dimension for transformer layers
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        dropout: Dropout rate
        use_time_feature_separation: Enable time/feature attention separation
        use_skip_connections: Enable skip connections across layers
        input_mode: Input concatenation mode
            - 'noisy_mask_time': concat [noisy, mask, time] = 2*C + 1
            - 'noisy_cond_mask_time': concat [noisy, cond, mask, time] = 3*C + 1
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
        use_time_feature_separation: bool = True,
        use_skip_connections: bool = False,
        input_mode: Literal["noisy_mask_time", "noisy_cond_mask_time"] = "noisy_cond_mask_time",
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_mode = input_mode
        self.use_time_feature_separation = use_time_feature_separation
        self.use_skip_connections = use_skip_connections
        self._logged_once = False

        # Calculate input dimension
        if input_mode == "noisy_mask_time":
            input_dim = feature_dim * 2 + 1
        elif input_mode == "noisy_cond_mask_time":
            input_dim = feature_dim * 3 + 1
        else:
            raise ValueError(f"Unknown input_mode: {input_mode}")

        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Time embedding
        self.time_embed = SinusoidalTimeEmbedding(hidden_dim)

        # Transformer layers
        self.layers = nn.ModuleList([
            ImprovedTransformerBlock(
                hidden_dim,
                num_heads,
                dropout,
                use_time_feature_separation=use_time_feature_separation,
            )
            for _ in range(num_layers)
        ])

        # Skip connection projections (if enabled)
        if use_skip_connections:
            self.skip_projections = nn.ModuleList([
                nn.Linear(hidden_dim, hidden_dim)
                for _ in range(num_layers)
            ])

        # Output projection      
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, feature_dim),
        )

        # Use default PyTorch initialization for output projection

   # def forward(
   #      self,
   #      noisy_sample: torch.Tensor,                    # (B, T, C)
   #      conditional_sample: Optional[torch.Tensor],    # (B, T, C) or None
   #      observation_mask: torch.Tensor,                # (B, T, C) 1=observed, 0=missing
   #      timesteps: torch.Tensor,                       # (B,)
   #  ) -> torch.Tensor:
   #      B, T, C = noisy_sample.shape
   #      dtype = noisy_sample.dtype
   #      device = noisy_sample.device
    
   #      # Prepare conditional sample
   #      if conditional_sample is None:
   #          conditional_sample = noisy_sample * observation_mask
    
   #      conditional_sample = conditional_sample.to(dtype)
   #      observation_mask = observation_mask.to(dtype).clamp(0.0, 1.0)
    
   #      # Create time feature
   #      time_feat = timesteps.to(dtype).view(B, 1, 1).expand(B, T, 1)
    
   #      # Concatenate inputs based on mode
   #      if self.input_mode == "noisy_mask_time":
   #          emb_input = torch.cat([noisy_sample, observation_mask, time_feat], dim=-1)
   #      else:
   #          emb_input = torch.cat([
   #              noisy_sample, conditional_sample, observation_mask, time_feat
   #          ], dim=-1)
    
   #      # Debug log
   #      if not self._logged_once:
   #          print(f"[ImprovedCSDI] input shape: {emb_input.shape}")
   #          print(f"[ImprovedCSDI] expected features: {self.input_proj.in_features}")
   #          self._logged_once = True
    
   #      # Process input: (B, T, input_dim) -> (B, T, hidden_dim)
   #      h = self.input_proj(emb_input)  # (B, T, hidden_dim)
        
   #      # Add time embedding
   #      time_emb = self.time_embed(timesteps)  # (B, hidden_dim)
   #      h = h + time_emb.unsqueeze(1)  # (B, T, hidden_dim)
    
   #      skip_connections = []
   #      for i, layer in enumerate(self.layers):
            
   #          if self.use_skip_connections:
   #              skip = self.skip_projections[i](h)
   #              skip_connections.append(skip)
    
   #      # Combine skip connections
   #      if self.use_skip_connections and skip_connections:
   #          h = sum(skip_connections) / math.sqrt(len(skip_connections))
    
   #      # Output projection: (B, T, hidden_dim) -> (B, T, C)
   #      predicted_noise = self.output_proj(h)  # (B, T, C)
    
   #      # Numerical stability check
   #      if torch.isnan(predicted_noise).any() or torch.isinf(predicted_noise).any():
   #          print("[WARNING] NaN or Inf detected in predicted_noise, clamping...")
   #          predicted_noise = torch.nan_to_num(
   #              predicted_noise, nan=0.0, posinf=1.0, neginf=-1.0
   #          )
    
   #      return predicted_noise

    def forward(
        self,
        noisy_sample: torch.Tensor,                    # (B, T, C)
        conditional_sample: Optional[torch.Tensor],    # (B, T, C) or None
        observation_mask: torch.Tensor,                # (B, T, C)
        timesteps: torch.Tensor,                       # (B,)
    ) -> torch.Tensor:
        B, T, C = noisy_sample.shape
        dtype = noisy_sample.dtype
    
        if conditional_sample is None:
            conditional_sample = noisy_sample * observation_mask
    
        conditional_sample = conditional_sample.to(dtype)
        observation_mask = observation_mask.to(dtype).clamp(0.0, 1.0)
    
        # Create time feature
        time_feat = timesteps.to(dtype).view(B, 1, 1).expand(B, T, 1)
    
        # Concatenate inputs
        if self.input_mode == "noisy_mask_time":
            emb_input = torch.cat([noisy_sample, observation_mask, time_feat], dim=-1)
        else:
            emb_input = torch.cat([
                noisy_sample, conditional_sample, observation_mask, time_feat
            ], dim=-1)
    
        if not self._logged_once:
            print(f"[ImprovedCSDI] input shape: {emb_input.shape}")
            print(f"[ImprovedCSDI] expected features: {self.input_proj.in_features}")
            self._logged_once = True
    
        # Project input: (B, T, input_dim) -> (B, T, hidden_dim)
        h = self.input_proj(emb_input)
        
        # Add time embedding
        time_emb = self.time_embed(timesteps)  # (B, hidden_dim)
        h = h + time_emb.unsqueeze(1)
    
        # Process through layers
        skip_connections = []
        for i, layer in enumerate(self.layers):
            h = layer(h)  # (B, T, hidden_dim)
            
            if self.use_skip_connections:
                skip = self.skip_projections[i](h)
                skip_connections.append(skip)
    
        # Combine skip connections
        if self.use_skip_connections and skip_connections:
            h = sum(skip_connections) / math.sqrt(len(skip_connections))
    
        # Output projection: (B, T, hidden_dim) -> (B, T, C)
        predicted_noise = self.output_proj(h)
    
        if torch.isnan(predicted_noise).any() or torch.isinf(predicted_noise).any():
            predicted_noise = torch.nan_to_num(predicted_noise, nan=0.0, posinf=1.0, neginf=-1.0)
    
        return predicted_noise
    
# ---------- Keep existing DiffusionSchedule (already good) ----------
class DiffusionSchedule(nn.Module):
    """
    Register buffers for diffusion schedule and provide helper methods.
    Supports:
      - linear beta schedule (default)
      - cosine alpha_cumprod schedule (Nichol & Dhariwal)
    """

    def __init__(
        self,
        num_steps: int,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        schedule: str = "linear",
        cosine_s: float = 0.008,
    ):
        super().__init__()
        self.num_steps = int(num_steps)
        schedule = (schedule or "linear").lower()

        if schedule == "cosine":
            t = torch.linspace(0, self.num_steps, self.num_steps + 1, dtype=torch.float64)
            f = torch.cos(((t / self.num_steps) + cosine_s) / (1.0 + cosine_s) * (math.pi / 2)) ** 2
            alpha_bar = (f / f[0]).clamp(min=1e-12)
            alphas = alpha_bar[1:] / alpha_bar[:-1]
            betas = (1.0 - alphas).to(torch.float32)
        else:
            betas = torch.linspace(beta_start, beta_end, self.num_steps, dtype=torch.float32)
            alphas = 1.0 - betas
            alpha_bar = torch.cumprod(alphas.to(torch.float64), dim=0).to(torch.float32)

        alphas = (1.0 - betas)
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        alpha_cumprod_prev = torch.cat(
            [torch.tensor([1.0], dtype=alpha_cumprod.dtype), alpha_cumprod[:-1]]
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)
        self.register_buffer("alpha_cumprod_prev", alpha_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alpha_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alpha_cumprod))

        pv = betas * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod)
        self.register_buffer("posterior_variance", pv.clamp_min(1e-20))

    def device(self, device: torch.device) -> "DiffusionSchedule":
        super().to(device)
        return self

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        return self

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.randint(0, self.num_steps, (batch_size,), device=device)

    def q_sample(
        self, x_start: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        sqrt_alpha = self.sqrt_alphas_cumprod[timesteps].view(-1, 1, 1)
        sqrt_one_min = self.sqrt_one_minus_alphas_cumprod[timesteps].view(-1, 1, 1)
        return sqrt_alpha * x_start + sqrt_one_min * noise

    def predict_x0(
        self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_min = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return (x_t - sqrt_one_min * noise) / (sqrt_alpha + 1e-8)  # Add epsilon for stability

    def posterior_mean(
        self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        alpha_t = self.alpha_cumprod[t].view(-1, 1, 1)
        alpha_p = self.alpha_cumprod_prev[t].view(-1, 1, 1)
        beta_t = 1.0 - self.alphas[t].view(-1, 1, 1)
        coef1 = beta_t * torch.sqrt(alpha_p) / (1.0 - alpha_t + 1e-8)
        coef2 = (1.0 - alpha_p) * torch.sqrt(self.alphas[t].view(-1, 1, 1)) / (1.0 - alpha_t + 1e-8)
        return coef1 * x_start + coef2 * x_t
