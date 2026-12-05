# src/csdi.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import torch.amp as amp
import torch.cuda.amp as cuda_amp

from src.data.dataset_loader import TimeSeriesBatch
from src.models.csdi import CSDINetwork, DiffusionSchedule


def _nan_to_num(array: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf with finite numbers to keep graphs stable."""
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


# ===========================
# Configs
# ===========================
@dataclass
class CSDITrainingConfig:
    # Model
    diffusion_steps: int = 50
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 3
    dropout: float = 0.2

    # Optim
    batch_size: int = 64
    max_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    patience: int = 50
    min_delta: float = 5e-4

    # System
    device: str = "cuda"
    use_amp: bool = True
    grad_accum_steps: int = 2

    # Training-time masking
    random_mask_prob: float = 0.20
    span_mask_prob: float = 0.15
    span_min: int = 3
    span_max: int = 6
    feature_mask_prob: float = 0.05
    cond_mask_dropout: float = 0.10

    # Diffusion schedule (see src/models/csdi.py)
    noise_schedule: str = "cosine"  # "linear" | "cosine"
    cosine_s: float = 0.008

    # Auxiliary reconstruction loss
    recon_loss: str = "huber"        # "l1" | "l2" | "huber"
    recon_huber_delta: float = 0.5
    recon_lambda: float = 0.5        # weight for recon loss

    # Sampling
    sampler_steps: int = 50          # <= diffusion_steps
    eta: float = 1.0                 # 0..1 scale for sampling noise
    samples_per_point: int = 4

    # Postprocess
    clip_to_bounds: bool = True


@dataclass
class CSDIStates:
    losses: List[float] = field(default_factory=list)
    best_loss: float = float("inf")


# ===========================
# Imputer
# ===========================
class CSDIImputer:
    def __init__(self, config: CSDITrainingConfig) -> None:
        self.config = config
        self.model: Optional[CSDINetwork] = None
        self.schedule: Optional[DiffusionSchedule] = None
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.states = CSDIStates()

    # ---------- helpers ----------
    def _build_model(self, feature_dim: int) -> None:
        self.model = CSDINetwork(
            feature_dim=feature_dim,
            hidden_dim=self.config.hidden_dim,
            num_heads=self.config.num_heads,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
        ).to(self.device)

        sched_name = (self.config.noise_schedule or "linear").lower()
        self.schedule = DiffusionSchedule(
            num_steps=int(self.config.diffusion_steps),
            schedule=("cosine" if sched_name == "cosine" else "linear"),
            cosine_s=float(self.config.cosine_s),
        ).device(self.device)

    def _make_training_masks(self, obs_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return:
          train_miss: positions to compute loss on (simulate missing), shape (B,T,C), float {0,1}
          cond_mask : conditional mask used to create 'cond' inputs with dropout, float {0,1}
        """
        cfg = self.config
        B, T, C = obs_mask.shape
        device = obs_mask.device

        miss = torch.zeros_like(obs_mask, dtype=torch.bool)

        # random point masking
        if cfg.random_mask_prob > 0:
            miss |= (torch.rand_like(obs_mask) < cfg.random_mask_prob)

        # span masking
        if cfg.span_mask_prob > 0:
            n_spans = max(1, int(T * cfg.span_mask_prob))
            for b in range(B):
                for _ in range(n_spans):
                    L = torch.randint(cfg.span_min, cfg.span_max + 1, ()).item()
                    s = torch.randint(0, max(T - L, 1), ()).item()
                    miss[b, s:s + L, :] |= True

        # feature-wise masking
        if cfg.feature_mask_prob > 0:
            feat_mask = (torch.rand((B, 1, C), device=device) < cfg.feature_mask_prob).expand(-1, T, -1)
            miss |= feat_mask

        # only mask originally observed positions
        miss = miss & obs_mask.bool()

        # conditional dropout on observed values
        cond_mask = obs_mask.clone()
        if cfg.cond_mask_dropout > 0:
            cond_mask = cond_mask * (torch.rand_like(cond_mask) > cfg.cond_mask_dropout).float()

        return miss.float(), cond_mask.float()

    # ---------- training ----------
    def fit(self, batch: TimeSeriesBatch, artifacts_dir: Optional[Path] = None) -> "CSDIImputer":
        sequences = _nan_to_num(batch.sequences)                      # (N, T, C)
        mask_np = np.isnan(batch.sequences)
        missing_mask = torch.tensor(mask_np, dtype=torch.float32)     # 1=missing
        observed_mask = torch.tensor(1.0 - mask_np.astype(np.float32))# 1=observed

        tensor_sequences = torch.tensor(sequences, dtype=torch.float32)
        dataset = TensorDataset(tensor_sequences, observed_mask, missing_mask)

        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=4,
            pin_memory=(self.device.type == "cuda"),
        )

        feature_dim = sequences.shape[-1]
        if self.model is None:
            self._build_model(feature_dim)
        assert self.model is not None and self.schedule is not None

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        use_cuda_amp = (self.device.type == "cuda") and self.config.use_amp
        scaler = amp.GradScaler("cuda", enabled=use_cuda_amp)

        best_loss = float("inf")
        epochs_no_improve = 0
        acc_steps = max(1, int(self.config.grad_accum_steps))

        for epoch in range(self.config.max_epochs):
            self.model.train()
            epoch_losses: List[float] = []
            progress = tqdm(loader, desc=f"CSDI Epoch {epoch + 1}/{self.config.max_epochs}", leave=False)

            optimizer.zero_grad(set_to_none=True)
            since_update = 0

            for batch_inputs, obs_mask, _miss_mask in progress:
                batch_inputs = batch_inputs.to(self.device, non_blocking=True)
                obs_mask = obs_mask.to(self.device, non_blocking=True)

                # masks for training and conditional dropout
                train_miss, cond_mask = self._make_training_masks(obs_mask)
                cond = batch_inputs * cond_mask

                timesteps = self.schedule.sample_timesteps(batch_inputs.size(0), self.device)
                noise = torch.randn_like(batch_inputs)
                noisy_samples = self.schedule.q_sample(batch_inputs, timesteps, noise)

                # autocast only on CUDA
                with cuda_amp.autocast(enabled=use_cuda_amp, dtype=torch.bfloat16):
                    eps = self.model(noisy_samples, cond, cond_mask, timesteps)  # predicted noise

                    # noise MSE weighted on the simulated-missing region
                    loss_weights = train_miss
                    if loss_weights.sum().item() == 0:
                        loss_weights = torch.ones_like(loss_weights)

                    feat_std = torch.clamp(batch_inputs.reshape(-1, batch_inputs.size(-1)).std(dim=0), min=1e-3)
                    mse = ((eps - noise) ** 2) / feat_std.view(1,1,-1)
                    noise_mse = (mse * loss_weights).sum() / loss_weights.sum()

                    # auxiliary reconstruction loss on x0
                    x0_pred = self.schedule.predict_x0(noisy_samples, timesteps, eps)
                    if self.config.recon_loss == "l2":
                        recon_raw = (x0_pred - batch_inputs) ** 2
                    elif self.config.recon_loss == "huber":
                        delta = float(self.config.recon_huber_delta)
                        diff = x0_pred - batch_inputs
                        recon_raw = torch.where(
                            diff.abs() <= delta,
                            0.5 * diff ** 2,
                            delta * (diff.abs() - 0.5 * delta),
                        )
                    else:  # "l1"
                        recon_raw = (x0_pred - batch_inputs).abs()
                    recon = (recon_raw * loss_weights).sum() / loss_weights.sum()

                    loss = noise_mse + float(self.config.recon_lambda) * recon
                    loss = loss / acc_steps  # scale for grad accumulation

                # backward
                if use_cuda_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                since_update += 1

                # update when reached acc_steps
                if since_update % acc_steps == 0:
                    if use_cuda_amp:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)

                    if use_cuda_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()

                    optimizer.zero_grad(set_to_none=True)
                    since_update = 0

                # log loss on original scale
                epoch_losses.append(loss.item() * acc_steps)
                progress.set_postfix({"loss": f"{(loss.item() * acc_steps):.4f}"})

            # flush remaining partial accumulation
            if since_update > 0:
                if use_cuda_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                if use_cuda_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
            self.states.losses.append(mean_loss)

            improved = mean_loss + self.config.min_delta < best_loss
            if improved:
                best_loss = mean_loss
                epochs_no_improve = 0
                if artifacts_dir is not None:
                    self.save(artifacts_dir)
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.config.patience:
                break

        self.states.best_loss = best_loss
        return self

    # ---------- sampling ----------
    @torch.inference_mode()
    def sample(
        self,
        base: torch.Tensor,      # (B,T,C)
        cond: torch.Tensor,      # (B,T,C)
        obs_mask: torch.Tensor,  # (B,T,C)
        num_samples: int = 1,
        batch_size: int = 4,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """DDPM reverse sampling with batch chunking and optional step thinning."""
        assert self.model is not None and self.schedule is not None
        self.model.eval()
        self.schedule = self.schedule.device(base.device)

        B = base.size(0)
        out = torch.empty_like(base)

        steps = int(getattr(self.config, "sampler_steps", self.schedule.num_steps))
        steps = max(1, min(steps, int(self.schedule.num_steps)))
        eta = float(getattr(self.config, "eta", 1.0))
        n_samp = max(1, int(getattr(self.config, "samples_per_point", num_samples)))

        for i in range(0, B, batch_size):
            j = min(i + batch_size, B)
            x_base = base[i:j]
            x_cond = cond[i:j]
            m = obs_mask[i:j]

            acc = torch.zeros_like(x_base)

            for _ in range(n_samp):
                x_t = torch.randn_like(x_base)

                with amp.autocast("cuda", enabled=use_amp and x_base.is_cuda, dtype=amp_dtype):
                    for k in reversed(range(steps)):
                        if steps == 1:
                            t_index = torch.zeros((x_t.size(0),), device=x_t.device, dtype=torch.long)
                        else:
                            t_index = torch.full(
                                (x_t.size(0),),
                                int(k * (self.schedule.num_steps - 1) / (steps - 1)),
                                device=x_t.device,
                                dtype=torch.long,
                            )

                        eps = self.model(x_t, x_cond, m, t_index)
                        x0 = self.schedule.predict_x0(x_t, t_index, eps)
                        mean = self.schedule.posterior_mean(x0, x_t, t_index)

                        if k > 0:
                            var = self.schedule.posterior_variance[t_index].view(-1, 1, 1)
                            noise = torch.randn_like(x_t)
                            x_t = mean + torch.sqrt(torch.clamp(var, min=1e-5)) * (eta * noise)
                        else:
                            x_t = mean

                        # respect observed values
                        x_t = x_cond + (1.0 - m) * x_t

                acc += x_t / float(n_samp)

            out[i:j] = acc

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return out

    # ---------- impute API ----------
    def impute(
        self,
        batch: TimeSeriesBatch,
        num_samples: int = 1,
        batch_size: int = 4,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16,
        feature_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> np.ndarray:
        """Impute missing values and optionally clip to per-feature bounds."""
        if self.model is None or self.schedule is None:
            raise RuntimeError("Model must be fitted before imputation")

        sequences = _nan_to_num(batch.sequences)
        obs_mask = torch.tensor(~np.isnan(batch.sequences), dtype=torch.float32)
        cond = torch.tensor(sequences, dtype=torch.float32) * obs_mask

        base = torch.tensor(sequences, dtype=torch.float32).to(self.device, non_blocking=True)
        cond = cond.to(self.device, non_blocking=True)
        obs_mask = obs_mask.to(self.device, non_blocking=True)

        imputed = self.sample(
            base,
            cond,
            obs_mask,
            num_samples=num_samples,
            batch_size=batch_size,
            use_amp=use_amp and (self.device.type == "cuda"),
            amp_dtype=amp_dtype,
        )

        completed = cond + (1.0 - obs_mask) * imputed
        arr = completed.detach().cpu().numpy().astype("float32")

        # optional clipping to data bounds
        if self.config.clip_to_bounds and feature_bounds and feature_names:
            for ci, name in enumerate(feature_names):
                if name in feature_bounds:
                    lo, hi = feature_bounds[name]
                    arr[:, :, ci] = np.clip(arr[:, :, ci], lo, hi)

        return arr

    # ---------- IO ----------
    def save(self, artifacts_dir: Path) -> None:
        assert self.model is not None
        path = Path(artifacts_dir) / "csdi_imputer.pt"
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "config": self.config.__dict__,
                "losses": self.states.losses,
            },
            path,
        )

    def load(self, checkpoint_path: Path, feature_dim: int) -> None:
        self._build_model(feature_dim)
        assert self.model is not None
        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state["model_state"])
