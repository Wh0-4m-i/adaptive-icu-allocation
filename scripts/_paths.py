"""Central path configuration. Every location can be overridden with an environment variable.

PCR_HOME           repository root (default: parent of this directory)
PCR_DATA_ROOT      directory holding the PhysioNet-derived CSVs (default: <repo>/data)
PCR_RESULTS        output directory (default: <repo>/results)
PCR_LOS_ARTIFACTS_<MIMIC4|MIMIC3|EICU>
                   directory with the trained CSDI imputer / predictor artifacts for a dataset
                   (default: <repo>/results/los/<tag>/artifacts)
"""
import os
from pathlib import Path

REPO = Path(os.environ.get("PCR_HOME", Path(__file__).resolve().parents[1]))
DATA_ROOT = Path(os.environ.get("PCR_DATA_ROOT", REPO / "data"))
RESULTS = Path(os.environ.get("PCR_RESULTS", REPO / "results"))
LOS_PKG = REPO / "los_pipeline"
LOS_ARTIFACTS = {
    tag: Path(os.environ.get(f"PCR_LOS_ARTIFACTS_{tag.upper()}", RESULTS / "los" / tag / "artifacts"))
    for tag in ("mimic4", "mimic3", "eicu")
}
