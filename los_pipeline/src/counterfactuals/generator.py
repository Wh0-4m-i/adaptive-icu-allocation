from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

####################################################################################################################
# Functions
####################################################################################################################

def _aggregate_feature_changes(delta: np.ndarray, feature_names: List[str]) -> dict:
    mean_delta = delta.mean(axis=0)
    return {feature: float(mean_delta[idx]) for idx, feature in enumerate(feature_names)}

def generate_counterfactuals(
    model: torch.nn.Module,
    sequences: np.ndarray,
    feature_names: List[str],
    output_dir: Path,
    device: torch.device,
    sample_count: int = 10,
    target_shift: float = -24.0,
    steps: int = 200,
    lr: float = 0.05,
    l2_weight: float = 0.001,
) -> Path:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[CF] Output dir: {output_dir}")

    model.eval()
    if len(sequences) == 0:
        print("[CF] WARNING: sequences is empty → writing empty CSV.")
    n_pick = min(sample_count, len(sequences)) if len(sequences) > 0 else 0
    indices = np.linspace(0, max(len(sequences) - 1, 0), n_pick, dtype=int) if n_pick > 0 else []
    records = []

    for idx in indices:
        original = torch.tensor(sequences[idx], dtype=torch.float32, device=device)
        original_input = original.clone().detach()
        with torch.no_grad():
            original_output = model(original.unsqueeze(0))
            original_pred = original_output.point.detach()
        target_value = torch.clamp(original_pred + target_shift, min=0.0)

        counterfactual = original.clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([counterfactual], lr=lr)

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            output = model(counterfactual.unsqueeze(0))
            pred = output.point
            loss = (pred - target_value) ** 2 + l2_weight * torch.sum((counterfactual - original_input) ** 2)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            cf_output = model(counterfactual.unsqueeze(0))
            cf_pred = cf_output.point.detach()

        delta = (counterfactual.detach() - original_input).cpu().numpy()
        feature_changes = _aggregate_feature_changes(delta, feature_names)

        record = {
            "index": int(idx),
            "baseline_prediction": float(original_pred.item()),
            "counterfactual_prediction": float(cf_pred.item()),
            "target_value": float(target_value.item()),
        }
        record.update(feature_changes)
        records.append(record)

    df = pd.DataFrame(records)

    csv_path = output_dir / "counterfactuals.csv"
    df.to_csv(csv_path, index=False)
    print(f"[CF] CSV saved: {csv_path}")

    if not df.empty:
        missing = [c for c in feature_names if c not in df.columns]
        if missing:
            print(f"[CF] WARNING: missing columns in DF for plotting: {missing}")
        else:
            top_record = df.iloc[0]
            feature_delta = top_record[feature_names]
            plt.figure(figsize=(10, 5))
            feature_delta.plot(kind="bar")
            plt.title("Mean Feature Adjustments (Counterfactual)")
            plt.ylabel("Delta (scaled units)")
            plt.tight_layout()
            plot_path = output_dir / "counterfactual_feature_deltas.png"
            plt.savefig(plot_path)
            plt.close()
            print(f"[CF] Plot saved: {plot_path}")

    return csv_path