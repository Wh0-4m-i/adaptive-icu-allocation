"""Run one baseline benchmark script on the shared 5-fold OOF protocol.

    python run_oof_baseline.py --bench 6 --dataset mimic4

Reads the ORIGINAL script from benchmarks/baselines/<bench>/, applies a small
set of text patches (data file, output dir, number of runs = K, split hooks), installs
the fold shim, and executes it. No model/preprocessing code is changed. The patched
source is saved next to the results for audit.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = Path(os.environ.get("PCR_BENCH_DIR", Path(__file__).resolve().parent / "baselines"))
DATA = Path(os.environ.get("PCR_DATA_ROOT", Path(__file__).resolve().parents[1] / "data"))
FOLDS = Path(os.environ.get("PCR_RESULTS", Path(__file__).resolve().parents[1] / "results")) / "trace" / "oof"

CSV = {
    "mimic4": DATA / "mimic-iv/(14) df_mimic_iv_model_regression.csv",
    "mimic3": DATA / "mimic-iii/Regression/(9) df_mimic_iii_regression_model.csv",
    "eicu": DATA / "eicu/(10) df_eicu_model_regression.csv",
}
SUFFIX = {"mimic4": "MIMIC_IV", "mimic3": "MIMIC_III", "eicu": "eICU"}


def find_script(bench: str, dataset: str) -> Path:
    d = BENCH / bench
    num = bench.split('_')[0]
    # eICU scripts are named Benchmark_<n>_eICU.py, except Benchmark 1 (Benchmark_1_MIMIC_eICU.py)
    name = f"Benchmark_{num}_{SUFFIX[dataset]}.py"
    if dataset == "eicu" and num == "1":
        name = "Benchmark_1_MIMIC_eICU.py"
    p = d / name
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def patch(src: str, bench: str, dataset: str, out: Path, k: int) -> str:
    n_sub = {}

    def sub(pattern, repl, key, flags=re.M):
        nonlocal src
        src, n = re.subn(pattern, repl, src, flags=flags)
        n_sub[key] = n

    # active (non-commented) data-path and output-dir assignments
    sub(r'^(\s*)(data_csv_path|csv_path|DATA_PATH|CSV_PATH)\s*=\s*"[^"\n]*"',
        lambda m: f'{m.group(1)}{m.group(2)} = {str(CSV[dataset])!r}', "data_path")
    sub(r'^(\s*)(result_root|base_root|OUT_BASE_DIR|ROOT_OUT)\s*=\s*"[^"\n]*"',
        lambda m: f'{m.group(1)}{m.group(2)} = {str(out)!r}', "out_dir")
    # number of runs = number of folds
    sub(r'^(\s*)(n_runs|n_repeats|N_RUNS)\s*=\s*\d+', lambda m: f'{m.group(1)}{m.group(2)} = {k}', "n_runs")

    if bench == "4":     # row-level samples: expose each row's icustay_id to the shim
        sub(r'^(\s*)(y = df\[target_col\]\.to_numpy\(dtype=np\.float32\))',
            lambda m: f'{m.group(1)}{m.group(2)}\n{m.group(1)}OOF.set_row_ids(df["icustay_id"].to_numpy())', "row_ids")
    if bench == "5_3":   # script builds its own 70/10/20 index split
        sub(r'^(def stratified_split\([^\n]*\):\n)',
            lambda m: m.group(1) + '    return OOF.split_three(ids, y)\n', "split_hook")
    return src, n_sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["1", "2", "3", "4", "5_3", "6"])
    ap.add_argument("--dataset", required=True, choices=list(CSV))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dry", action="store_true", help="patch and report only, do not run")
    a = ap.parse_args()

    import os
    if a.bench == "4" and os.environ.get("ALLOW_ROW_LEVEL_KIM") != "1":
        print("[oof-baseline] Benchmark 4 (row-level Kim) is superseded by kim_stay_level.py; skipping.")
        return
    script = find_script(a.bench, a.dataset)
    out = Path(os.environ.get("PCR_RESULTS", HERE.parent / "results")) / "benchmarks" / f"bench{a.bench}" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    src = script.read_text(encoding="utf-8")
    src = src.replace('subprocess.check_call([sys.executable, "-m", "pip", "install", "PyWavelets"])', "pass")
    patched, n_sub = patch(src, a.bench, a.dataset, out, a.k)
    (out / f"patched_{script.name}").write_text(patched, encoding="utf-8")
    print(f"[oof-baseline] {script}\n  patches applied: {n_sub}", flush=True)
    need = {"data_path": 1, "out_dir": 1, "n_runs": 1}
    if a.bench == "4":
        need["row_ids"] = 1
    if a.bench == "5_3":
        need["split_hook"] = 1
    bad = {k_: n_sub.get(k_, 0) for k_, v in need.items() if n_sub.get(k_, 0) < 1}
    if bad:
        sys.exit(f"[oof-baseline] required patch did not apply: {bad}")
    if a.dry:
        return

    sys.path.insert(0, str(HERE))
    import oof_shim
    oof = oof_shim.install(str(FOLDS / f"{a.dataset}_fold_assignment.csv"), a.k)
    import os
    os.chdir(out)
    sys.path.insert(0, str(script.parent))
    g = {"__name__": "__main__", "__file__": str(script), "OOF": oof}
    exec(compile(patched, str(out / f"patched_{script.name}"), "exec"), g)


if __name__ == "__main__":
    main()
