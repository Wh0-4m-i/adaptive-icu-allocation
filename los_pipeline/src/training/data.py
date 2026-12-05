from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(
        self,
        sequences: np.ndarray,
        targets: np.ndarray,
        static: Optional[np.ndarray] = None
    ) -> None:
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.static = torch.tensor(static, dtype=torch.float32) if static is not None else None

    def __len__(self) -> int:
        return self.sequences.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        static_sample = self.static[idx] if self.static is not None else None
        return self.sequences[idx], self.targets[idx], static_sample
