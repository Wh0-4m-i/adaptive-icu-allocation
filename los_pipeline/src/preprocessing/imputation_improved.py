"""
Improved CSDI Imputation Module

Enhancements:
- Median aggregation option (more robust to outliers than mean)
- Support for improved CSDI architecture
- Better memory management
- Enhanced error handling and logging
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Literal
import logging

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.data.dataset_loader import TimeSeriesBatch
from src.models.csdi_improved import ImprovedCSDINetwork, DiffusionSchedule

logger = logging.getLogger(__name__)


def _nan_to_num(array: np.ndarray) -> np.ndarray:
    """Convert NaN/Inf to finite values."""
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class ImprovedCSDITrainingConfig:
    """Configuration for improved CSDI imputer training."""
    # Diffusion parameters
    diffusion_steps: int = 60
    noise_schedule: str = "cosine"  # "linear" or "cosine"

    # Architecture parameters
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.2
    use_time_feature_separation: bool = True  # NEW: Enable time/feature separation
    use_skip_connections: bool = True          # NEW: Enable skip connections

    # Training parameters
    batch_size: int = 256
    max_epochs: int = 150
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    patience: int = 20
    min_delta: float = 5e-4

    # System parameters
    device: str = "cuda"
    use_amp: bool = True
    grad_accum_steps: int = 1

    # Sampling parameters
    sampler_steps: int = 64
    samples_per_point: int = 4
    aggregation_method: Literal["mean", "median"] = "median"  # NEW: Aggregation method

    # Data augmentation (from TRANS_CSDI)
    random_mask_prob: float = 0.15
    use_random_masking: bool = True


@dataclass
class CSDIStates:
    """Training states for CSDI imputer."""
    losses: List[float] = field(default_factory=list)
    best_loss: float = float("inf")
    best_epoch: int = 0


class ImprovedCSDIImputer:
    """
    Improved CSDI Imputer with enhanced features:
    - Time/feature separation architecture
    - Skip connections
    - Median aggregation option
    - Better numerical stability
    - Enhanced logging
    """

    def __init__(self, config: ImprovedCSDITrainingConfig) -> None:
        self.config = config
        self.model: Optional[ImprovedCSDINetwork] = None
        self.schedule: Optional[DiffusionSchedule] = None
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.states = CSDIStates()

        logger.info(f"Initialized ImprovedCSDIImputer on device: {self.device}")
        logger.info(f"Time/feature separation: {config.use_time_feature_separation}")
        logger.info(f"Skip connections: {config.use_skip_connections}")
        logger.info(f"Aggregation method: {config.aggregation_method}")

    def _build_model(self, feature_dim: int) -> None:
        """Build the improved CSDI model and diffusion schedule."""
        logger.info(f"Building model with feature_dim={feature_dim}")

        self.model = ImprovedCSDINetwork(
            feature_dim=feature_dim,
            hidden_dim=self.config.hidden_dim,
            num_heads=self.config.num_heads,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout,
            use_time_feature_separation=self.config.use_time_feature_separation,
            use_skip_connections=self.config.use_skip_connections,
        ).to(self.device)

        self.schedule = DiffusionSchedule(
            num_steps=self.config.diffusion_steps,
            schedule=self.config.noise_schedule,
        ).device(self.device)

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    def _apply_random_masking(
        self, observed_mask: torch.Tensor, mask_prob: float
    ) -> torch.Tensor:
        """
        Apply random masking to observed values (from TRANS_CSDI).

        This helps the model learn to impute even when some observed values are masked,
        improving robustness.
        """
        rand_for_mask = torch.rand_like(observed_mask) * observed_mask
        rand_for_mask = rand_for_mask.reshape(len(rand_for_mask), -1)

        for i in range(len(observed_mask)):
            sample_ratio = np.random.rand() * mask_prob
            num_observed = observed_mask[i].sum().item()
            num_masked = round(num_observed * sample_ratio)
            if num_masked > 0:
                rand_for_mask[i][rand_for_mask[i].topk(num_masked).indices] = -1

        cond_mask = (rand_for_mask > 0).reshape(observed_mask.shape).float()
        return cond_mask

    def fit(
        self,
        batch: TimeSeriesBatch,
        artifacts_dir: Optional[Path] = None,
    ) -> "ImprovedCSDIImputer":
        """
        Train the CSDI imputer on the provided batch.

        Args:
            batch: TimeSeriesBatch containing training data
            artifacts_dir: Directory to save artifacts

        Returns:
            self for method chaining
        """
        logger.info("Starting CSDI imputer training")

        # Prepare data
        sequences = _nan_to_num(batch.sequences)
        mask = np.isnan(batch.sequences)
        missing_mask = torch.tensor(mask, dtype=torch.float32)
        observed_mask = torch.tensor(1.0 - mask.astype(np.float32))

        tensor_sequences = torch.tensor(sequences, dtype=torch.float32)
        dataset = TensorDataset(tensor_sequences, observed_mask, missing_mask)
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
        )

        # Build model
        feature_dim = sequences.shape[-1]
        if self.model is None:
            self._build_model(feature_dim)
        assert self.model is not None and self.schedule is not None

        # Setup optimizer
        optim = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Setup AMP scaler
        scaler = torch.cuda.amp.GradScaler() if self.config.use_amp and torch.cuda.is_available() else None

        # Training loop
        best_loss = float("inf")
        epochs_no_improve = 0

        for epoch in range(self.config.max_epochs):
            self.model.train()
            epoch_losses: List[float] = []

            pbar = tqdm(
                loader,
                desc=f"CSDI Epoch {epoch+1}/{self.config.max_epochs}",
                leave=False
            )

            for batch_idx, (batch_inputs, obs_mask, miss_mask) in enumerate(pbar):
                batch_inputs = batch_inputs.to(self.device)
                obs_mask = obs_mask.to(self.device)
                miss_mask = miss_mask.to(self.device)

                # Apply random masking for robustness (from TRANS_CSDI)
                if self.config.use_random_masking:
                    training_mask = self._apply_random_masking(
                        obs_mask, self.config.random_mask_prob
                    )
                else:
                    training_mask = obs_mask

                cond = batch_inputs * training_mask

                # Forward pass with AMP
                with torch.cuda.amp.autocast(enabled=self.config.use_amp and torch.cuda.is_available()):
                    timesteps = self.schedule.sample_timesteps(batch_inputs.size(0), self.device)
                    noise = torch.randn_like(batch_inputs)
                    noisy_samples = self.schedule.q_sample(batch_inputs, timesteps, noise)

                    pred = self.model(noisy_samples, cond, training_mask, timesteps)

                    # Loss on missing values
                    weights = miss_mask
                    if weights.sum().item() == 0:
                        weights = torch.ones_like(weights)

                    mse = (pred - noise) ** 2
                    loss = (mse * weights).sum() / (weights.sum() + 1e-8)

                # Backward pass with gradient accumulation
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if (batch_idx + 1) % self.config.grad_accum_steps == 0:
                        scaler.unscale_(optim)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.gradient_clip
                        )
                        scaler.step(optim)
                        scaler.update()
                        optim.zero_grad()
                else:
                    loss.backward()
                    if (batch_idx + 1) % self.config.grad_accum_steps == 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.gradient_clip
                        )
                        optim.step()
                        optim.zero_grad()

                epoch_losses.append(float(loss.item()))
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            # Epoch statistics
            mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
            self.states.losses.append(mean_loss)

            logger.info(f"Epoch {epoch+1}/{self.config.max_epochs} - Loss: {mean_loss:.4f}")

            # Early stopping check
            improved = mean_loss + self.config.min_delta < best_loss
            if improved:
                best_loss = mean_loss
                self.states.best_epoch = epoch
                epochs_no_improve = 0
                if artifacts_dir is not None:
                    self.save(artifacts_dir)
                logger.info(f"  ✓ Best loss updated: {best_loss:.4f}")
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.config.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

        self.states.best_loss = best_loss
        logger.info(f"Training completed. Best loss: {best_loss:.4f} at epoch {self.states.best_epoch+1}")

        return self

    @torch.inference_mode()
    def sample(
        self,
        base: torch.Tensor,
        cond: torch.Tensor,
        obs_mask: torch.Tensor,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """
        Sample from the diffusion model.

        Args:
            base: Base tensor (B, T, C)
            cond: Conditional values (B, T, C)
            obs_mask: Observation mask (B, T, C)
            num_samples: Number of samples to generate

        Returns:
            Averaged samples (B, T, C)
        """
        assert self.model is not None and self.schedule is not None
        self.model.eval()

        samples_list = []

        for _ in range(num_samples):
            x_t = torch.randn_like(base)

            # Reverse diffusion process
            for step in reversed(range(self.schedule.num_steps)):
                t = torch.full((base.size(0),), step, device=self.device, dtype=torch.long)

                # Predict noise
                eps = self.model(x_t, cond, obs_mask, t)

                # Predict x0
                x0_pred = self.schedule.predict_x0(x_t, t, eps)

                # Compute posterior mean
                mean = self.schedule.posterior_mean(x0_pred, x_t, t)

                # Add noise for non-final steps
                if step > 0:
                    var = self.schedule.posterior_variance[t].view(-1, 1, 1)
                    noise = torch.randn_like(x_t)
                    x_t = mean + torch.sqrt(torch.clamp(var, min=1e-8)) * noise
                else:
                    x_t = mean

                # Apply conditioning
                x_t = cond + (1.0 - obs_mask) * x_t

            samples_list.append(x_t)

        # Aggregate samples
        samples_tensor = torch.stack(samples_list, dim=0)  # (num_samples, B, T, C)

        if self.config.aggregation_method == "median":
            # Use median (more robust to outliers)
            aggregated = torch.median(samples_tensor, dim=0).values
        else:
            # Use mean (default)
            aggregated = torch.mean(samples_tensor, dim=0)

        return aggregated

    def impute(
        self,
        batch: TimeSeriesBatch,
        num_samples: Optional[int] = None,
        batch_size: int = 32,
        use_amp: bool = True,
    ) -> np.ndarray:
        """
        Impute missing values in the batch.

        Args:
            batch: TimeSeriesBatch with missing values
            num_samples: Number of samples to generate (default: config.samples_per_point)
            batch_size: Batch size for imputation
            use_amp: Use automatic mixed precision

        Returns:
            Imputed sequences as numpy array (N, T, C)
        """
        if self.model is None or self.schedule is None:
            raise RuntimeError("Model must be fitted before imputation")

        num_samples = num_samples or self.config.samples_per_point

        logger.info(f"Imputing with {num_samples} samples, method={self.config.aggregation_method}")

        sequences = _nan_to_num(batch.sequences)
        obs_mask = torch.tensor(~np.isnan(batch.sequences), dtype=torch.float32)
        cond = torch.tensor(sequences, dtype=torch.float32) * obs_mask

        # Process in batches to manage memory
        n_total = sequences.shape[0]
        all_imputed = []

        for start_idx in range(0, n_total, batch_size):
            end_idx = min(start_idx + batch_size, n_total)

            base_batch = torch.tensor(sequences[start_idx:end_idx], dtype=torch.float32).to(self.device)
            cond_batch = cond[start_idx:end_idx].to(self.device)
            mask_batch = obs_mask[start_idx:end_idx].to(self.device)

            # Sample with AMP if enabled
            with torch.cuda.amp.autocast(enabled=use_amp and torch.cuda.is_available()):
                xhat = self.sample(base_batch, cond_batch, mask_batch, num_samples=num_samples)

            completed = cond_batch + (1.0 - mask_batch) * xhat
            all_imputed.append(completed.cpu().numpy())

            # Clean up GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Concatenate all batches
        imputed_full = np.concatenate(all_imputed, axis=0).astype("float32")

        logger.info(f"Imputation completed for {n_total} samples")

        return imputed_full

    def save(self, artifacts_dir: Path) -> None:
        """Save model checkpoint."""
        assert self.model is not None
        path = Path(artifacts_dir) / "csdi_imputer_improved.pt"
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state": self.model.state_dict(),
                "config": {
                    "feature_dim": self.model.feature_dim,
                    "hidden_dim": self.model.hidden_dim,
                    "num_heads": self.config.num_heads,
                    "num_layers": self.config.num_layers,
                    "dropout": self.config.dropout,
                    "use_time_feature_separation": self.config.use_time_feature_separation,
                    "use_skip_connections": self.config.use_skip_connections,
                    "diffusion_steps": self.config.diffusion_steps,
                    "noise_schedule": self.config.noise_schedule,
                },
                "losses": self.states.losses,
                "best_epoch": self.states.best_epoch,
            },
            path,
        )
        logger.info(f"Model saved to {path}")

    def load(self, checkpoint_path: Path, feature_dim: int) -> None:
        """Load model from checkpoint."""
        logger.info(f"Loading model from {checkpoint_path}")

        state = torch.load(checkpoint_path, map_location=self.device)

        # Rebuild model with saved config
        saved_config = state.get("config", {})
        self._build_model(feature_dim)

        assert self.model is not None
        self.model.load_state_dict(state["model_state"])

        if "losses" in state:
            self.states.losses = state["losses"]
        if "best_epoch" in state:
            self.states.best_epoch = state["best_epoch"]

        logger.info("Model loaded successfully")
