from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

_PKG_DIR = Path(__file__).resolve().parent
_SRC_DIR = _PKG_DIR / "src"

if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from training.pipeline import run_unified_pipeline
from data import load_csv, prepare_timeseries
from utils.config import load_config, resolve_dataset_path

def prompt_dataset() -> str:
    options = {"mimic3", "mimic4", "eicu"}
    choice = input("Select dataset [mimic3|mimic4|eicu]: ").strip().lower()
    if choice not in options:
        print(f"Invalid choice '{choice}'. Expected one of {options}.")
        sys.exit(1)
    return choice

def _parse_quantiles(raw: str) -> List[float]:
    values: List[float] = []
    for token in raw.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if token.startswith("p"):
            token = token[1:]
        try:
            value = float(token)
        except ValueError:
            raise ValueError(f"Invalid quantile specification: {token}") from None
        if value > 1:
            value /= 100.0
        if not 0 < value < 1:
            raise ValueError("Quantiles must be between 0 and 1")
        values.append(value)
    return sorted(set(values))

def main() -> None:
    parser = argparse.ArgumentParser(description="Unified ICU LOS regression pipeline")
    parser.add_argument("--config", default="configs/los_config.yaml", help="Path to config.yaml")
    parser.add_argument("--dataset", choices=["mimic3", "mimic4", "eicu"], help="Dataset key")

    parser.add_argument("--eval_only", action="store_true", help="Run evaluation only (no training)")
    parser.add_argument("--explain_only", action="store_true", help="Run evaluation + explainability only (no training)")
    parser.add_argument("--cfx_only", action="store_true", help="Run evaluation + explainability + counterfactuals only (no training)")
    parser.add_argument("--impute_only", action="store_true", help="Run only CSDI imputer (train + save), no predictor/eval/explain/cfx")

    parser.add_argument("--quantiles", help="Override quantiles, e.g. p50,p90,p95")
    parser.add_argument("--topk_experts", type=int, help="Override number of top-k experts")

    parser.add_argument("--no-train-imputer", action="store_true", help="Disable training of the CSDI imputer")
    parser.add_argument("--no-train-predictor", action="store_true", help="Disable training of the predictor model")
    parser.add_argument("--load-imputed", metavar="ARTIFACTS_DIR",
                        help="Load cached imputed_*.npy and std_*.npy from a previous run's artifacts dir, "
                             "skipping all CSDI inference (e.g. results/mimic3/<run>/artifacts)")
    args = parser.parse_args()

    dataset_key = args.dataset or prompt_dataset()

    # Debug dataset path and timeseries shape using real config
    cfg = load_config(args.config)
    ds_path = resolve_dataset_path(cfg, dataset_key)  # returns Path
    print(f"DEBUG dataset: {dataset_key}")
    print(f"DEBUG resolved path: {ds_path}")
    
    try:
        df = load_csv(ds_path)
        batch = prepare_timeseries(df)
        print("DEBUG seq_len   =", batch.sequences.shape[1])
        print("DEBUG n_samples =", batch.sequences.shape[0])
        print("DEBUG n_features=", batch.sequences.shape[2])
    except Exception as e:
        print(f"DEBUG dataset loading failed: {e}")

    # -----------------------------
    # Decide pipeline mode (single source of truth)
    # Priority: impute_only > cfx_only > explain_only > eval_only > default
    # -----------------------------
    if args.impute_only:
        # Only train and save imputer, do not touch predictor/eval/explain/cfx
        run_eval, run_explain, run_cfx = False, False, False
        train_imputer, train_predictor = True, False

    elif args.cfx_only:
        # Evaluation + explain + counterfactuals only (no training)
        run_eval, run_explain, run_cfx = True, True, True
        train_imputer, train_predictor = False, False

    elif args.explain_only:
        # Evaluation + explain only (no training)
        run_eval, run_explain, run_cfx = True, True, False
        train_imputer, train_predictor = False, False

    elif args.eval_only:
        # Evaluation only (no training)
        run_eval, run_explain, run_cfx = True, False, False
        train_imputer, train_predictor = False, False

    else:
        # Full pipeline default
        run_eval, run_explain, run_cfx = True, True, True
        train_imputer, train_predictor = True, True
    
    # Manual overrides
    # If you want impute_only to ALWAYS train imputer, keep the guard below.
    if args.impute_only:
        train_imputer = True
        train_predictor = False
    else:
        if args.no_train_imputer:
            train_imputer = False
        if args.no_train_predictor:
            train_predictor = False

    quantiles = _parse_quantiles(args.quantiles) if args.quantiles else None
    topk = args.topk_experts
    load_imputed = args.load_imputed or None

    # --load-imputed implies no CSDI training/inference
    if load_imputed is not None:
        train_imputer = False

    summary = run_unified_pipeline(
        args.config,
        dataset_key,
        quantiles_override=quantiles,
        topk_override=topk,
        run_eval=run_eval,
        run_explain=run_explain,
        run_counterfactuals=run_cfx,
        train_imputer=train_imputer,
        train_predictor=train_predictor,
        load_imputed_from=load_imputed,
    )

    print("\nRun complete. Summary:")
    for key, value in summary.items():
        print(f"- {key}: {value}")

if __name__ == "__main__":
    main()
