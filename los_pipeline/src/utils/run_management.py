from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict
from zoneinfo import ZoneInfo 

SUBDIRS = [
    "artifacts",
    "logs",
    "plots",
    "reports",
    "counterfactuals",
]


@dataclass(frozen=True)
class RunPaths:
    root: Path
    artifacts: Path
    logs: Path
    plots: Path
    reports: Path
    counterfactuals: Path

    def as_dict(self) -> Dict[str, Path]:
        return {
            "root": self.root,
            "artifacts": self.artifacts,
            "logs": self.logs,
            "plots": self.plots,
            "reports": self.reports,
            "counterfactuals": self.counterfactuals,
        }


def create_run_directory(out_dir: Path, dataset_key: str = "") -> RunPaths:
    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y%m%d_%H%M%S")
    safe_dataset = "".join(c if c.isalnum() or c in "_-" else "_" for c in dataset_key).strip("_").lower()
    root = out_dir / safe_dataset / timestamp if safe_dataset else out_dir / timestamp
    root.mkdir(parents=True, exist_ok=False)

    sub_paths = {}
    for name in SUBDIRS:
        path = root / name
        path.mkdir(parents=True, exist_ok=False)
        sub_paths[name] = path

    return RunPaths(
        root=root,
        artifacts=sub_paths["artifacts"],
        logs=sub_paths["logs"],
        plots=sub_paths["plots"],
        reports=sub_paths["reports"],
        counterfactuals=sub_paths["counterfactuals"],
    )
