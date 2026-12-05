from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.data.dataset_loader import TimeSeriesBatch
from src.models.csdi import CSDINetwork, DiffusionSchedule


def _nan_to_num(array: np.ndarray) -> np.ndarray:
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class CSDITrainingConfig:
    diffusion_steps: int = 60
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.2

    # optim
    batch_size: int = 256
    max_epochs: int = 50
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    patience: int = 20
    min_delta: float = 5e-4

    # system
    device: str = "cuda"
    use_amp: bool = True
    grad_checkpointing: bool = True
    grad_accum_steps: int = 2  


    # masking - new
    random_mask_prob: float = 0.20
    span_mask_prob: float = 0.15
    span_min: int = 3
    span_max: int = 6
    feature_mask_prob: float = 0.05
    cond_mask_dropout: float = 0.10

    # diffusion schedule - new
    noise_schedule: str = "cosine"
    sigma_min: float = 0.005
    sigma_max: float = 0.5

    # reconstruction loss - new
    recon_loss: str = "huber"      # "l1" | "l2" | "huber"
    recon_huber_delta: float = 0.5

    # sampling - new
    sampler_steps: int = 64
    eta: float = 0.0
    samples_per_point: int = 4

    # postprocess - new
    clip_to_bounds: bool = True
    
@dataclass
class CSDIStates:
    losses: List[float] = field(default_factory=list)
    best_loss: float = float("inf")


class CSDIImputer:
    def __init__(self, config: CSDITrainingConfig) -> None:
        self.config = config
        self.model: Optional[CSDINetwork] = None
        self.schedule: Optional[DiffusionSchedule] = None
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.states = CSDIStates()

    def _build_model(self, feature_dim: int) -> None:
        self.model = CSDINetwork(
            feature_dim=feature_dim,
            hidden_dim=self.config.hidden_dim,
            num_heads=self.config.num_heads,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
        ).to(self.device)
        self.schedule = DiffusionSchedule(
            num_steps=self.config.diffusion_steps,
            schedule="cosine" if getattr(self.config, "noise_schedule", "linear") == "cosine" else "linear"
        ).device(self.device)

    def fit(self, batch: TimeSeriesBatch, artifacts_dir: Optional[Path] = None) -> "CSDIImputer":
        sequences = _nan_to_num(batch.sequences)
        mask = np.isnan(batch.sequences)
        missing_mask = torch.tensor(mask, dtype=torch.float32)
        observed_mask = torch.tensor(1.0 - mask.astype(np.float32))

        tensor_sequences = torch.tensor(sequences, dtype=torch.float32)
        dataset = TensorDataset(tensor_sequences, observed_mask, missing_mask)
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True, drop_last=False)

        feature_dim = sequences.shape[-1]
        if self.model is None:
            self._build_model(feature_dim)
        assert self.model is not None and self.schedule is not None

        optim = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        best_loss = float("inf")
        epochs_no_improve = 0

        for epoch in range(self.config.max_epochs):
            self.model.train()
            epoch_losses: List[float] = []
            for batch_inputs, obs_mask, miss_mask in tqdm(loader, desc=f"CSDI Epoch {epoch+1}/{self.config.max_epochs}", leave=False):
                batch_inputs = batch_inputs.to(self.device)
                obs_mask = obs_mask.to(self.device)
                miss_mask = miss_mask.to(self.device)

                cond = batch_inputs * obs_mask
                timesteps = self.schedule.sample_timesteps(batch_inputs.size(0), self.device)
                noise = torch.randn_like(batch_inputs)
                noisy_samples = self.schedule.q_sample(batch_inputs, timesteps, noise)

                pred = self.model(noisy_samples, cond, obs_mask, timesteps)
                weights = miss_mask
                if weights.sum().item() == 0:
                    weights = torch.ones_like(weights)
                mse = (pred - noise) ** 2
                loss = (mse * weights).sum() / weights.sum()

                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                optim.step()

                epoch_losses.append(float(loss.item()))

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

    @torch.inference_mode()
    def sample(self, base: torch.Tensor, cond: torch.Tensor, obs_mask: torch.Tensor, num_samples: int = 1) -> torch.Tensor:
        assert self.model is not None and self.schedule is not None
        self.model.eval()
        x0 = torch.zeros_like(base)
        for _ in range(num_samples):
            x_t = torch.randn_like(base)
            for step in reversed(range(self.schedule.num_steps)):
                t = torch.full((base.size(0),), step, device=self.device, dtype=torch.long)
                eps = self.model(x_t, cond, obs_mask, t)
                x0_pred = self.schedule.predict_x0(x_t, t, eps)
                mean = self.schedule.posterior_mean(x0_pred, x_t, t)
                if step > 0:
                    var = self.schedule.posterior_variance[t].view(-1, 1, 1)
                    x_t = mean + torch.sqrt(torch.clamp(var, min=1e-5)) * torch.randn_like(x_t)
                else:
                    x_t = mean
                x_t = cond + (1.0 - obs_mask) * x_t
            x0 = x0 + x_t
        return x0 / float(max(1, num_samples))

    def impute(self, batch: TimeSeriesBatch, num_samples: int = 5) -> np.ndarray:
        if self.model is None or self.schedule is None:
            raise RuntimeError("Model must be fitted before imputation")
        sequences = _nan_to_num(batch.sequences)
        obs_mask = torch.tensor(~np.isnan(batch.sequences), dtype=torch.float32)
        cond = torch.tensor(sequences, dtype=torch.float32) * obs_mask

        base = torch.tensor(sequences, dtype=torch.float32).to(self.device)
        cond = cond.to(self.device)
        obs_mask = obs_mask.to(self.device)

        xhat = self.sample(base, cond, obs_mask, num_samples=num_samples)
        completed = cond + (1.0 - obs_mask) * xhat
        return completed.detach().cpu().numpy().astype("float32")

    def save(self, artifacts_dir: Path) -> None:
        assert self.model is not None
        path = Path(artifacts_dir) / "csdi_imputer.pt"
        torch.save(
            {"model_state": self.model.state_dict(),
             "config": self.config.__dict__,
             "losses": self.states.losses},
            path
        )

    def load(self, checkpoint_path: Path, feature_dim: int) -> None:
        self._build_model(feature_dim)
        assert self.model is not None
        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state["model_state"])
