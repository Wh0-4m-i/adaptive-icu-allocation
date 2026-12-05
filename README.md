# PCR-COCO: acuity-aware, congestion-sensitive ICU bed allocation

Code and evidence for the paper

> S. Tanutsiriteeradet, W. Kumwilaisak, K. Sujjavorakul,
> **Acuity-Aware Congestion-Sensitive ICU Bed Allocation and Prioritization via Adaptive Policy-Mixing Control**,
> IEEE Access (2026).

PCR-COCO ranks **already-assessed, eligible patients** for the next free bed in a pooled ICU. It
(1) removes the length-of-stay (LOS) capacity charge for critical patients, (2) lets a contextual bandit mix three
allocation rules as congestion changes, and (3) assigns beds by Hungarian matching. LOS comes from a
diffusion-imputed (CSDI) Transformer mixture of experts that sees the first 24 h of ICU data.

<p align="center"><img src="picture/architecture.png" alt="PCR-COCO framework" width="70%"></p>

**Demo video:** [picture/Video.mp4](picture/Video.mp4) (26 MB; GitHub opens it in the browser player).

## Disclaimer and Intended Use

This repository provides the source code and supporting materials associated with the research paper *"Acuity-Aware Congestion-Sensitive ICU Bed Allocation and Prioritization via Adaptive Policy-Mixing Control"*.

The code is released primarily for academic research, reproducibility, and educational purposes. Although it was developed and used in the context of the reported research, its public release does not imply that it has undergone independent validation, formal clinical certification, or comprehensive testing for deployment in real-world healthcare environments.

Users intending to reuse, modify, or deploy this code in other environments should conduct thorough technical verification, independent validation, and domain-specific assessment before use.

**This repository is not intended to serve as a standalone clinical decision-making system or to replace the judgment of qualified healthcare professionals.** Any application in real-world clinical settings requires appropriate validation, institutional approval, and compliance with applicable regulations.

The results are a semi-synthetic *scheduling* simulation on recorded stays (arrivals and shocks are reconstructed). They are not a measured change in patient outcomes.

## Headline results reproduced by this repository

| Quantity (MIMIC-IV replay, bed scale 0.50, 30 seeds x 5 shock schedules) | Value | Evidence |
|---|---|---|
| Critical served within 4 h, PCR-COCO minus PCR-First-COCO | +3.3 pp (paired permutation p = 5e-5) | `evidence/mimic4_allocation/validation.log` |
| Throughput vs best static rule | equivalent within the 5% TOST margin | same |
| Critical backlog with / without acuity exemption | 161 h / 217 h (-26%) | `backlogA.log`, `sensitivity.log` |
| LOS MedAE (days), MIMIC-III / MIMIC-IV / eICU | 0.935 / 0.816 / 0.477 | `evidence/los_oof_metrics/` |
| Throughput gain of predicted over constant LOS | about +0.027 admissions/h (~1%) | `validation.log` |

Full table-by-table mapping: [docs/PAPER_MAP.md](docs/PAPER_MAP.md).

## Figures from the paper

Figure numbers follow the published article. Plot data and scripts: `scripts/make_pub_figures.py`, [docs/PAPER_MAP.md](docs/PAPER_MAP.md).

| | |
|---|---|
| **Fig. 2** LOS predictor: CSDI imputation, Transformer-MoE, attention pooling<br><img src="picture/transformer_moe_architecture.png" width="100%"> | **Fig. 3** Representative multi-shock schedule<br><img src="picture/trace_schedule.png" width="100%"> |
| **Fig. 4** MIMIC-IV capacity sweep (CS-4h, throughput)<br><img src="picture/trace_bedsweep.png" width="100%"> | **Fig. 5** Acuity-LOS confound and its correction<br><img src="picture/trace_confound.png" width="100%"> |
| **Fig. 6** Throughput-timeliness frontier at bed scale 0.50<br><img src="picture/trace_frontier.png" width="100%"> | **Fig. 7** Predicted vs oracle LOS effect on throughput<br><img src="picture/trace_losvalue.png" width="100%"> |
| **Fig. 8** Mortality-proxy reliability curve<br><img src="picture/trace_calibration.png" width="100%"> | **Fig. 9** Capacity sweeps on MIMIC-IV and MIMIC-III<br><img src="picture/trace_crossdataset.png" width="100%"> |
| **Fig. 10** Global SHAP attribution of the LOS model<br><img src="picture/shap_feature_bar_aggregated.png" width="100%"> | **Component ablation** (Table 14)<br><img src="picture/trace_ablation.png" width="100%"> |

## Repository layout

```
pcr_coco_icu/     controller + simulator (scoring, bandit, matching, replay, trace loader)
los_pipeline/     CSDI imputer, Transformer-MoE LOS predictor, evaluation, SHAP
scripts/          experiments (run_*.py), out-of-fold LOS (kfold_oof_los*.py), job drivers (scripts/jobs/)
benchmarks/       LOS baselines re-run on the shared 5 folds
configs/          LOS and allocation YAML configs
calibration/      aggregate arrival / acuity profile used by the replay
tests/            synthetic-data smoke tests
evidence/         aggregate logs of the reported runs (no patient-level rows)
docs/             DATA.md, REPRODUCE.md, PAPER_MAP.md
picture/          README figures and demo video
```

## Quick start

```bash
pip install -r requirements.txt
export PCR_DATA_ROOT=/path/to/your/derived/csvs   # see docs/DATA.md
```
Then follow [docs/REPRODUCE.md](docs/REPRODUCE.md): train LOS model -> out-of-fold predictions -> replay jobs.

## Test that the code runs (no PhysioNet data needed)

```bash
python -m unittest discover -s tests -v
```
Builds a small synthetic cohort with the real CSV schema, loads it through the same trace loader
(severity / acuity, out-of-fold mortality proxy), and replays four policies for 96 h. It checks that metrics are
finite, the replay is deterministic, and the pipeline end to end works (about 15 s). It does not reproduce the paper's numbers.

## What is and is not included

* Included: simulator, controller, LOS model code, baselines, experiment drivers, configs, aggregate logs.
* **Not included, by design:** MIMIC-III / MIMIC-IV / eICU data, per-stay predictions, fold assignments, trained
  checkpoints (PhysioNet data use agreement). Obtain access at <https://physionet.org/>.
* **Not included:** the notebooks that extract the model-ready CSVs from raw PhysioNet tables. The consumed schemas
  are in [docs/DATA.md](docs/DATA.md); you must rebuild the tables from your own credentialed copy.

## Known limitations (as stated in the paper)

* **Imputer.** CSDI is self-supervised (no LOS / outcome labels) and trained once on a fixed split, not per fold.
* **Replay.** Arrivals are reconstructed from the hour-of-day admission pattern; recorded courses are fixed across
  policies; MIMIC-III and MIMIC-IV come from one hospital and are not independent replications.
* Run-to-run GPU nondeterminism affects LOS accuracy in the third decimal; the replay is seed-deterministic.

## License and citation

Code: MIT ([LICENSE](LICENSE)). Please cite the paper: IEEE Access, 2026, [doi:10.1109/ACCESS.2026.3758579](https://doi.org/10.1109/ACCESS.2026.3758579) (see [CITATION.cff](CITATION.cff)). Questions:
Wuttipong Kumwilaisak (corresponding author), wuttipong.kum@kmutt.ac.th.
