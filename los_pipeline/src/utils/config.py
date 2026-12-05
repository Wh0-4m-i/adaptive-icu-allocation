from __future__ import annotations


from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

@dataclass
class ImputerIO:
    ckpt: str

@dataclass
class PredictorIO:
    ckpt: str

@dataclass
class PathsConfig:
    data_mimic_iii: str
    data_mimic_iv: str
    data_mimic_eicu: str
    out_dir: str

    def as_dict(self) -> Dict[str, str]:
        return {
            "mimic3": self.data_mimic_iii,
            "mimic4": self.data_mimic_iv,
            "eicu": self.data_mimic_eicu,
        }


@dataclass
class PreprocessingConfig:
    scaler: str = "robust"
    target: str = "none"

    clip_target: bool = False
    clip_target_min: float = 0.0
    # clip_target_max: float = 60.0
    clip_target_max: Optional[float] = None 

    eval_use_original_target: bool = True

    def __post_init__(self) -> None:
        normalized = self.scaler.lower()
        if normalized not in {"standard", "robust", "quantile"}:
            raise ValueError("Preprocessing scaler must be 'standard', 'robust', or 'quantile'")
        self.scaler = normalized

@dataclass
class TrainingConfig:
    loss: str = "mse"
    huber_delta: float = 1.0
    quantiles: List[float] = field(default_factory=list)
    use_crps: bool = False
    moe_top_k: int = 2
    save_quantiles: bool = True
    load_balance_alpha: float = 0.01
    k_folds: int = 0
# --- add trainer-related knobs (safe defaults) ---
    max_epochs: int = 100
    patience: int = 15
    min_delta: float = 1e-4
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    amp: bool = True
    quantile_weight: float = 1.0
    crps_weight: float = 1.0
    # model architecture overrides
    dropout: float = 0.1
    num_experts: int = 4
    d_model: int = 192
    num_layers: int = 3
    expert_hidden_dim: int = 256

    def __post_init__(self) -> None:
        normalized_loss = self.loss.lower()
        if normalized_loss not in {"mse", "mae", "huber"}:
            raise ValueError("Training loss must be 'mse', 'mae', or 'huber'")
        self.loss = normalized_loss

        unique_quantiles = []
        for value in self.quantiles:
            q = float(value)
            if not 0 < q < 1:
                raise ValueError("Quantiles must be between 0 and 1 (exclusive)")
            if q not in unique_quantiles:
                unique_quantiles.append(q)
        self.quantiles = sorted(unique_quantiles)
        self.use_crps = bool(self.use_crps)
        self.huber_delta = float(self.huber_delta)
        self.moe_top_k = max(1, int(self.moe_top_k))
        self.load_balance_alpha = float(self.load_balance_alpha)
        self.k_folds = max(0, int(self.k_folds))
        self.save_quantiles = bool(self.save_quantiles)


@dataclass
class ProfilingConfig:
    enable: bool = True
    top_k_features: int = 10

    def __post_init__(self) -> None:
        self.enable = bool(self.enable)
        self.top_k_features = max(1, int(self.top_k_features))


@dataclass
class Config:
    paths: PathsConfig
    random_state: int
    preprocessing: PreprocessingConfig
    training: TrainingConfig
    profiling: ProfilingConfig
    imputer: ImputerIO         
    predictor: PredictorIO      

def load_config(config_path: str | Path) -> Config:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    paths = raw.get("paths", {})
    preprocessing = raw.get("preprocessing", {}) or {}
    training = raw.get("training", {}) or {}
    profiling = raw.get("profiling", {}) or {}
    imputer = raw.get("imputer", {}) or {}
    predictor = raw.get("predictor", {}) or {}

    config = Config(
        paths=PathsConfig(
            data_mimic_iii=paths["data_mimic_iii"],
            data_mimic_iv=paths["data_mimic_iv"],
            data_mimic_eicu=paths["data_mimic_eicu"],
            out_dir=paths["out_dir"],
        ),
        random_state=int(raw.get("random_state", 0)),
        preprocessing=PreprocessingConfig(**preprocessing),
        training=TrainingConfig(**training),
        profiling=ProfilingConfig(**profiling),
        imputer=ImputerIO(**imputer),
        predictor=PredictorIO(**predictor),
    )
    return config

def resolve_dataset_path(config: Config, dataset_key: str) -> Path:
    key = (dataset_key or "").strip().lower()
    p = config.paths
    if key in ("mimic3", "mimiciii", "mimic_iii"):
        path = p.data_mimic_iii
    elif key in ("mimic4", "mimiciv", "mimic_iv"):
        path = p.data_mimic_iv
    elif key in ("eicu", "eicu_crd", "eicu_crd_v2"):
        path = p.data_mimic_eicu
    else:
        raise ValueError(f"Unknown dataset key '{dataset_key}'. Expected one of: mimic3, mimic4, eicu.")
    return Path(path).expanduser().resolve()

    
def ensure_out_dir(config: Config) -> Path:
    out_dir = Path(config.paths.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir
