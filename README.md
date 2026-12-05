# Acuity-Aware Congestion-Sensitive ICU Bed Allocation and Prioritization via Adaptive Policy-Mixing Control

**PCR-COCO: acuity-aware, congestion-sensitive ICU bed allocation**

[![IEEE Access](https://img.shields.io/badge/Journal-IEEE%20Access-blue)](https://doi.org/10.1109/ACCESS.2026.3758579)
[![Code](https://img.shields.io/badge/Code-GitHub-black?logo=github)](https://github.com/Wh0-4m-i/adaptive-icu-allocation)

This repository contains the research code, experimental configurations, evaluation scripts, figures, and aggregate evidence associated with the following article:

> S. Tanutsiriteeradet, W. Kumwilaisak, and K. Sujjavorakul,  
> **“Acuity-Aware Congestion-Sensitive ICU Bed Allocation and Prioritization via Adaptive Policy-Mixing Control,”**  
> *IEEE Access*, 2026.  
> **DOI:** [10.1109/ACCESS.2026.3758579](https://doi.org/10.1109/ACCESS.2026.3758579)

**Official paper:** https://doi.org/10.1109/ACCESS.2026.3758579  
**Source code:** https://github.com/Wh0-4m-i/adaptive-icu-allocation

## Overview

PCR-COCO ranks **already-assessed, eligible patients** for the next available bed in a pooled intensive care unit (ICU). The approach:

1. Removes the length-of-stay (LOS) capacity charge for critical patients.
2. Uses a contextual bandit to mix three allocation rules as congestion changes.
3. Assigns beds using Hungarian matching.
4. Estimates LOS using a diffusion-imputed (CSDI) Transformer mixture of experts based on the first 24 hours of ICU data.

![Summary](<picture/Acuity-Aware Congestion-Sensitive ICU Bed Allocation and Prioritization via Adaptive Policy-Mixing Control.png>)

<p align="center">
  <img src="picture/architecture.png" alt="PCR-COCO framework architecture" width="70%">
</p>

## Demonstration video

[Watch or download the research demonstration video (MP4)](picture/Video.mp4).

The video is stored in this repository. GitHub's file page may not display an inline preview for this file size; use the file link to open or download it.

## Disclaimer and intended use

This repository provides the source code and supporting materials associated with the research paper *“Acuity-Aware Congestion-Sensitive ICU Bed Allocation and Prioritization via Adaptive Policy-Mixing Control.”*

The code is released primarily for academic research, reproducibility, and educational purposes. Although it was developed and used in the context of the reported research, its public release does not imply that it has undergone independent validation, formal clinical certification, or comprehensive testing for deployment in real-world healthcare environments.

Users intending to reuse, modify, or deploy this code in other environments should conduct thorough technical verification, independent validation, and domain-specific assessment before use.

**This repository is not intended to serve as a standalone clinical decision-making system or to replace the judgment of qualified healthcare professionals.** Any application in real-world clinical settings requires appropriate validation, institutional approval, and compliance with applicable regulations.

The results are from a semi-synthetic *scheduling* simulation on recorded stays (arrivals and shocks are reconstructed). They are not a measured change in patient outcomes.

## Headline results reproduced by this repository

| Quantity (MIMIC-IV replay, bed scale 0.50, 30 seeds × 5 shock schedules) | Value | Evidence |
|---|---:|---|
| Critical patients served within 4 h, PCR-COCO minus PCR-First-COCO | +3.3 percentage points (paired permutation p = 5e-5) | `evidence/mimic4_allocation/validation.log` |
| Throughput vs. best static rule | Equivalent within the 5% TOST margin | Same validation evidence |
| Critical backlog with / without acuity exemption | 161 h / 217 h (-26%) | `backlogA.log`, `sensitivity.log` |
| LOS MedAE (days), MIMIC-III / MIMIC-IV / eICU | 0.935 / 0.816 / 0.477 | `evidence/los_oof_metrics/` |
| Throughput gain of predicted over constant LOS | About +0.027 admissions/h (~1%) | `validation.log` |

Full table-by-table mapping: [docs/PAPER_MAP.md](docs/PAPER_MAP.md).

## Figures from the paper

Figure numbers follow the published article. Plot data and scripts are available in `scripts/make_pub_figures.py` and [docs/PAPER_MAP.md](docs/PAPER_MAP.md).

| Figure | Description | Preview |
|---|---|---|
| Fig. 2 | LOS predictor: CSDI imputation, Transformer-MoE, attention pooling | ![LOS predictor architecture](picture/transformer_moe_architecture.png) |
| Fig. 3 | Representative multi-shock schedule | ![Representative multi-shock schedule](picture/trace_schedule.png) |
| Fig. 4 | MIMIC-IV capacity sweep (CS-4h, throughput) | ![MIMIC-IV capacity sweep](picture/trace_bedsweep.png) |
| Fig. 5 | Acuity-LOS confound and its correction | ![Acuity-LOS confound](picture/trace_confound.png) |
| Fig. 6 | Throughput-timeliness frontier at bed scale 0.50 | ![Throughput-timeliness frontier](picture/trace_frontier.png) |
| Fig. 7 | Predicted vs. oracle LOS effect on throughput | ![Predicted vs oracle LOS](picture/trace_losvalue.png) |
| Fig. 8 | Mortality-proxy reliability curve | ![Mortality-proxy reliability curve](picture/trace_calibration.png) |
| Fig. 9 | Capacity sweeps on MIMIC-IV and MIMIC-III | ![Cross-dataset capacity sweeps](picture/trace_crossdataset.png) |
| Fig. 10 | Global SHAP attribution of the LOS model | ![Global SHAP attribution](picture/shap_feature_bar_aggregated.png) |
| Table 14 | Component ablation | ![Component ablation](picture/trace_ablation.png) |

## Repository layout

```text
pcr_coco_icu/     controller + simulator (scoring, bandit, matching, replay, trace loader)
los_pipeline/     CSDI imputer, Transformer-MoE LOS predictor, evaluation, SHAP
scripts/          experiments (run_*.py), out-of-fold LOS (kfold_oof_los*.py), job drivers
benchmarks/       LOS baselines re-run on the shared 5 folds
configs/          LOS and allocation YAML configurations
calibration/      aggregate arrival / acuity profile used by the replay
tests/            synthetic-data smoke tests
evidence/         aggregate logs of the reported runs (no patient-level rows)
docs/             DATA.md, REPRODUCE.md, PAPER_MAP.md
picture/          README figures and demonstration video
```

## Quick start

```bash
pip install -r requirements.txt
export PCR_DATA_ROOT=/path/to/your/derived/csvs
```

See [docs/DATA.md](docs/DATA.md) for the required data schemas and [docs/REPRODUCE.md](docs/REPRODUCE.md) for the full workflow:

1. Train the LOS model.
2. Generate out-of-fold predictions.
3. Run the allocation replay jobs.

## Test that the code runs (no PhysioNet data needed)

```bash
python -m unittest discover -s tests -v
```

This builds a small synthetic cohort with the real CSV schema, loads it through the same trace loader (severity / acuity, out-of-fold mortality proxy), and replays four policies for 96 hours. It checks that metrics are finite, the replay is deterministic, and the pipeline runs end to end (about 15 seconds). **This smoke test does not reproduce the paper's reported numbers.**

## What is and is not included

- **Included:** simulator, controller, LOS model code, baselines, experiment drivers, configurations, and aggregate logs.
- **Not included, by design:** MIMIC-III, MIMIC-IV, or eICU datasets; per-stay predictions; fold assignments; or trained checkpoints (PhysioNet data use agreement). Obtain authorized access through [PhysioNet](https://physionet.org/).
- **Not included:** notebooks that extract the model-ready CSVs from raw PhysioNet tables. The consumed schemas are documented in [docs/DATA.md](docs/DATA.md); users must rebuild the tables from their own authorized copy of the data.

## Known limitations

- **Imputer:** CSDI is self-supervised (no LOS / outcome labels) and trained once on a fixed split, not per fold.
- **Replay:** Arrivals are reconstructed from the hour-of-day admission pattern; recorded courses are fixed across policies; MIMIC-III and MIMIC-IV come from one hospital and are not independent replications.
- **Nondeterminism:** Run-to-run GPU nondeterminism affects LOS accuracy in the third decimal; the replay is seed-deterministic.

## Reproducibility and reporting

For reproducibility, use the configurations and scripts included in this repository and follow [docs/REPRODUCE.md](docs/REPRODUCE.md). Results may vary slightly across hardware and software environments, particularly for GPU-based model training. The synthetic smoke test verifies execution of the pipeline; it is not a substitute for reproducing the full experiments using the required authorized datasets.

If you reproduce or build on this work, please cite the published article and identify the repository version or commit used.

## Citation

```bibtex
@article{tanutsiriteeradet2026acuity,
  author  = {Tanutsiriteeradet, Sahawat and Kumwilaisak, Wuttipong and Sujjavorakul, Kittisak},
  title   = {Acuity-Aware Congestion-Sensitive ICU Bed Allocation and Prioritization via Adaptive Policy-Mixing Control},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3758579}
}
```

Code license: [MIT](LICENSE). Please see [CITATION.cff](CITATION.cff) for citation metadata.

## Research topics

ICU bed allocation · intensive care · healthcare resource allocation · congestion-sensitive optimization · adaptive policy-mixing · patient acuity · length of stay prediction · Transformer models · reproducible research
