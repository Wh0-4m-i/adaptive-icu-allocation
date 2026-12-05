from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import copy
import warnings

import numpy as np
import torch
from torch import nn
from torch import amp
from torch.utils.data import DataLoader
from tqdm import tqdm
from inspect import signature
from src.evaluation.metrics import compute_regression_metrics
import contextlib

@dataclass
class RegressionTrainingConfig:
    max_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 32
    gradient_clip: float = 1.0
    patience: int = 15
    min_delta: float = 1e-4
    loss_type: str = "mse"  # or "huber"
    huber_delta: float = 1.0
    quantiles: List[float] = field(default_factory=list)
    use_crps: bool = False
    load_balance_alpha: float = 0.01
    amp: bool = True
    quantile_weight: float = 1.0
    crps_weight: float = 1.0


@dataclass
class EpochStats:
    train: Dict[str, float]
    val: Dict[str, float]
    routing: List[Dict[str, object]]


@dataclass
class TrainingHistory:
    epochs: List[EpochStats] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


class RegressionTrainer:
    def __init__(self, model: nn.Module, config: RegressionTrainingConfig, device: torch.device) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.loss_type = config.loss_type.lower()
        if self.loss_type not in {"mse", "huber", "mae"}:
            raise ValueError("loss_type must be 'mse', 'huber', or 'mae'")
        if self.loss_type == "mse":
            self.point_criterion = nn.MSELoss()
        elif self.loss_type == "huber":
            self.point_criterion = nn.SmoothL1Loss(beta=config.huber_delta)
        else:
            self.point_criterion = nn.L1Loss()

        self.quantiles = sorted(config.quantiles)
        self.quantile_tensor = (
            torch.tensor(self.quantiles, device=self.device).unsqueeze(0)
            if self.quantiles
            else None
        )
        self.use_crps = config.use_crps and bool(self.quantiles)
        self.load_balance_alpha = float(config.load_balance_alpha)

        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        
        # self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        #     self.optimizer, mode="min", factor=0.5, patience=5, verbose=False
        # )

        # plateau_kwargs = dict(mode="min", factor=0.5, patience=5)
        # if "verbose" in signature(torch.optim.lr_scheduler.ReduceLROnPlateau).parameters:

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=20, T_mult=2, eta_min=1e-6
        )
        self._scheduler_is_cosine = True

        self.history = TrainingHistory()
        
        # self.scaler = GradScaler(enabled=config.amp and torch.cuda.is_available())

        self.use_amp = bool(config.amp and torch.cuda.is_available())
        self.scaler = amp.GradScaler("cuda") if self.use_amp else None
        self.last_quantile_predictions: Optional[np.ndarray] = None
        
        # self.model.to(self.device)

    # ----------------------------
    # Loss helpers
    # ----------------------------
    def _quantile_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        assert self.quantile_tensor is not None
        diff = targets.unsqueeze(-1) - predictions
        q = self.quantile_tensor.to(diff.device)
        loss = torch.where(diff >= 0, q, q - 1.0) * diff
        return loss.mean()

    def _crps_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        assert self.quantile_tensor is not None
        diff = torch.abs(targets.unsqueeze(-1) - predictions)
        q = self.quantile_tensor.to(diff.device)
        weights = torch.where(targets.unsqueeze(-1) >= predictions, q, 1.0 - q)
        return (weights * diff).mean()

    # ----------------------------
    # Routing accumulation
    # ----------------------------
    def _init_routing_summary(self, routing: List[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
        summaries: List[Dict[str, torch.Tensor]] = []
        for stats in routing:
            summaries.append({key: torch.zeros_like(value) for key, value in stats.items()})
        return summaries

    def _accumulate_routing(
        self,
        accumulator: List[Dict[str, torch.Tensor]],
        routing: List[Dict[str, torch.Tensor]],
    ) -> List[Dict[str, torch.Tensor]]:
        if not routing:
            return accumulator
        if not accumulator:
            accumulator = self._init_routing_summary(routing)
        for layer_idx, stats in enumerate(routing):
            for key, value in stats.items():
                accumulator[layer_idx][key] = accumulator[layer_idx][key] + value.to(accumulator[layer_idx][key].device)
        return accumulator

    def _finalize_routing(
        self,
        accumulator: List[Dict[str, torch.Tensor]],
        batches: int,
    ) -> List[Dict[str, object]]:
        if not accumulator or batches == 0:
            return []
        summaries: List[Dict[str, object]] = []
        for stats in accumulator:
            summaries.append(
                {
                    "importance": (stats["importance"] / batches).cpu().tolist(),
                    "load": (stats["load"] / batches).cpu().tolist(),
                    "avg_gates": (stats["avg_gates"] / batches).cpu().tolist(),
                    "entropy": float((stats["entropy"] / batches).cpu().item()),
                    "time_distribution": (stats["time_distribution"] / batches).cpu().tolist(),
                }
            )
        return summaries

    # ----------------------------
    # Epoch loop
    # ----------------------------
    def _run_epoch(self, loader: DataLoader, train: bool = True) -> Tuple[float, Dict[str, float], List[Dict[str, object]]]:
        if train:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        total_point_loss = 0.0
        total_quantile_loss = 0.0
        total_crps_loss = 0.0
        total_aux_loss = 0.0
        total_samples = 0
        routing_accumulator: List[Dict[str, torch.Tensor]] = []
        batches = 0

        iterator = tqdm(loader, desc="train" if train else "val", leave=False)
        for batch_data in iterator:
            sequences, targets, static = batch_data
            sequences = sequences.to(self.device)
            targets = targets.to(self.device)
            static = static.to(self.device) if static is not None else None
            batch_size = targets.size(0)

            if train:
                self.optimizer.zero_grad()

            ctx = amp.autocast("cuda") if self.use_amp else contextlib.nullcontext()
            with ctx:
                output = self.model(sequences, static=static)
                point_loss = self.point_criterion(output.point, targets)
                quantile_loss = None
                crps_loss = None
                if self.quantile_tensor is not None and output.quantiles is not None:
                    quantile_loss = self._quantile_loss(output.quantiles, targets)
                    if self.use_crps:
                        crps_loss = self._crps_loss(output.quantiles, targets)
                aux_loss = output.aux_loss
                loss = point_loss
                if quantile_loss is not None:
                    loss = loss + self.config.quantile_weight * quantile_loss
                if crps_loss is not None:
                    loss = loss + self.config.crps_weight * crps_loss
                loss = loss + self.load_balance_alpha * aux_loss
        
            if train:
                if self.scaler:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                    self.optimizer.step()

            batch_loss = loss.detach().item()
            iterator.set_postfix({"loss": f"{batch_loss:.4f}"})

            total_loss += batch_loss * batch_size
            total_point_loss += point_loss.detach().item() * batch_size
            if quantile_loss is not None:
                total_quantile_loss += quantile_loss.detach().item() * batch_size
            if crps_loss is not None:
                total_crps_loss += crps_loss.detach().item() * batch_size
            total_aux_loss += output.aux_loss.detach().item() * batch_size
            total_samples += batch_size
            routing_accumulator = self._accumulate_routing(routing_accumulator, output.routing)
            batches += 1

        mean_loss = total_loss / max(total_samples, 1)
        mean_point = total_point_loss / max(total_samples, 1)
        mean_quantile = total_quantile_loss / max(total_samples, 1) if self.quantile_tensor is not None else 0.0
        mean_crps = total_crps_loss / max(total_samples, 1) if self.use_crps else 0.0
        mean_aux = total_aux_loss / max(total_samples, 1)
        routing_summary = self._finalize_routing(routing_accumulator, batches)

        components = {
            "loss": mean_loss,
            "point_loss": mean_point,
            "quantile_loss": mean_quantile if self.quantile_tensor is not None else None,
            "crps": mean_crps if self.use_crps else None,
            "aux_loss": mean_aux,
        }
        return mean_loss, components, routing_summary

    # ----------------------------
    # Public API
    # ----------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> TrainingHistory:
        best_val_point_loss = float("inf")
        epochs_no_improve = 0
        best_state = None

        for epoch in range(self.config.max_epochs):
            train_loss, train_components, train_routing = self._run_epoch(train_loader, train=True)
            with torch.no_grad():
                val_loss, val_components, val_routing = self._run_epoch(val_loader, train=False)

            val_point = val_components["point_loss"]
            self.scheduler.step(epoch)

            stats = EpochStats(
                train={key: value for key, value in train_components.items() if value is not None},
                val={key: value for key, value in val_components.items() if value is not None},
                routing=val_routing,
            )
            self.history.epochs.append(stats)

            if val_point + self.config.min_delta < best_val_point_loss:
                best_val_point_loss = val_point
                epochs_no_improve = 0
                best_state = copy.deepcopy(self.model.state_dict())  # snapshot: state_dict() aliases live tensors
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.config.patience:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self.history

    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        predictions: List[torch.Tensor] = []
        targets_list: List[torch.Tensor] = []
        quantile_predictions: List[torch.Tensor] = []
        with torch.no_grad():
            for batch_data in loader:
                sequences, target, static = batch_data
                sequences = sequences.to(self.device)
                target = target.to(self.device)
                static = static.to(self.device) if static is not None else None
                output = self.model(sequences, static=static)
                predictions.append(output.point.detach().cpu())
                targets_list.append(target.detach().cpu())
                if output.quantiles is not None:
                    quantile_predictions.append(output.quantiles.detach().cpu())

        y_pred = torch.cat(predictions).numpy()
        y_true = torch.cat(targets_list).numpy()

        # Diagnose non-finite predictions/targets early
        y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
        y_true = np.asarray(y_true, dtype=float).reshape(-1)
        finite = np.isfinite(y_true) & np.isfinite(y_pred)
        total = y_true.size
        dropped = int((~finite).sum())
        if dropped > 0:
            t_nan = int(np.isnan(y_true).sum())
            p_nan = int(np.isnan(y_pred).sum())
            t_inf = int(np.isinf(y_true).sum())
            p_inf = int(np.isinf(y_pred).sum())
            warnings.warn(
                f"evaluate: dropped {dropped}/{total} non-finite pairs "
                f"(true_nan={t_nan}, pred_nan={p_nan}, true_inf={t_inf}, pred_inf={p_inf}).",
                RuntimeWarning,
            )
        if dropped == total:
            raise ValueError(
                "Evaluation aborted: all prediction/target pairs are non-finite. "
                "Model likely produced NaN/Inf. Check data pipeline, loss explosions, or AMP settings."
            )
        metrics = compute_regression_metrics(y_true, y_pred)

        if quantile_predictions and self.quantile_tensor is not None:
            quantile_array = torch.cat(quantile_predictions).numpy()
            self.last_quantile_predictions = quantile_array
            quantile_levels = np.asarray(self.quantiles, dtype=np.float32)
            for quantile, column in zip(quantile_levels, quantile_array.T):
                diff = y_true - column
                pinball = np.mean(np.where(diff >= 0, quantile, quantile - 1) * diff)
                metrics[f"pinball_q{int(quantile * 100)}"] = float(pinball)
            if self.use_crps:
                crps = np.mean(
                    np.sum(
                        np.where(y_true[:, None] >= quantile_array, quantile_levels, 1 - quantile_levels)
                        * np.abs(y_true[:, None] - quantile_array),
                        axis=1,
                    )
                )
                metrics["crps"] = float(crps)
        else:
            self.last_quantile_predictions = None

        self.history.metrics = metrics
        return metrics

    def predict(self, loader: DataLoader) -> Dict[str, np.ndarray]:
        self.model.eval()
        point_outputs: List[torch.Tensor] = []
        quantile_outputs: List[torch.Tensor] = []
        with torch.no_grad():
            for batch_data in loader:
                sequences, _, static = batch_data
                sequences = sequences.to(self.device)
                static = static.to(self.device) if static is not None else None
                output = self.model(sequences, static=static)
                point_outputs.append(output.point.detach().cpu())
                if output.quantiles is not None:
                    quantile_outputs.append(output.quantiles.detach().cpu())
        point_array = torch.cat(point_outputs).numpy()
        # Warn if point predictions contain non-finite values
        if not np.all(np.isfinite(point_array)):
            n_bad = int((~np.isfinite(point_array)).sum())
            warnings.warn(
                f"predict: point predictions contain {n_bad} non-finite values. Downstream metrics will drop them.",
                RuntimeWarning,
            )
        quantile_array = torch.cat(quantile_outputs).numpy() if quantile_outputs else None
        if quantile_array is not None and not np.all(np.isfinite(quantile_array)):
            n_bad_q = int((~np.isfinite(quantile_array)).sum())
            warnings.warn(
                f"predict: quantile predictions contain {n_bad_q} non-finite values.",
                RuntimeWarning,
            )
        return {"point": point_array, "quantiles": quantile_array}
