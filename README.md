# TempSentinel: blockage detection in a microchannel cold plate (CFD + ML)

Detecting, locating and sizing partial channel blockage in a single-phase liquid cold plate
(GPU + 2 HBM, 373 W) from 9 embedded temperature sensors and the pressure drop, using
physics-informed machine learning trained on Ansys Icepak CFD simulations.

## Repository layout
| Folder | Contents |
|---|---|
| `data/raw_reports/` | Icepak summary reports: dataset runs D001–D100 (94 completed) and verification runs V1–V4 |
| `data/run_plan.csv` | Planned inputs of all 100 runs (blockage zone, severity, flow, powers, train/test split) |
| `data/processed/` | `all_runs.csv`, created by `src/parse_reports.py` |
| `src/` | Report parsing, model training, experiments and figures |
| `app/`, `models/`, `tests/` | Demo app, its saved models and their check |
| `run_all.py` | Reruns everything |
| `generator/` | Scripts that generated the Icepak input files (base model not included) |
| `figures/`, `results/` | Outputs |

## Results
CV = 5-fold cross-validation on the 76 training runs; test = 18 hidden runs. Linear classifiers;
severity uses a random forest.

| Metric | Raw features: CV | Raw: test | Physics-informed: CV | Physics-informed: test (95 % CI) |
|---|---|---|---|---|
| Detection, balanced accuracy | 0.83 | 0.75 | 0.92 | **0.96** (0.88–1.00) |
| Zone accuracy (10 classes) | 0.64 | 0.50 | 0.91 | **0.94** (0.83–1.00) |
| Severity MAE | 0.078 | 0.056 | 0.062 | **0.040** (0.026–0.054) |

The intervals are bootstrap intervals. With 18 test runs they are wide: the exact binomial interval for 17/18 is 0.73–1.00.

- **Physics:** upstream and middle blockages raise the pressure drop by 3–32 %, downstream ones by less than 2 %.
  Downstream blockage must therefore be found from temperature.
- **Detection by row (CV):** upstream 18/22, middle 19/19, downstream 15/21; no false alarms in 14 clean runs.
- **Sensor noise:** at 0.25 °C, noise-augmented training raises zone accuracy from 0.67 to 0.85 (CV) and 0.75 to 0.89 (test).
- **Flow extrapolation** across 0.65 L/min: zone accuracy 0.63–0.73, against 0.17–0.33 for raw features.
- **Mesh:** medium to fine changes GPU Tmax by 0.11 °C and sensors by at most 0.37 °C, but the pressure drop by 6.5 %.
  Extrapolation puts the mesh-free clean pressure drop about 12 % above the medium mesh (GCI 17 %); see `results/analytical_checks.md`.

Limitations: only 14 clean training runs support the 7-coefficient clean-plate model (5 in the low-to-high flow
experiment, where the fit is underdetermined). The absolute pressure drop is not mesh-independent. All data are simulated.

### Figures (PNG and PDF in `figures/`)
| File | Shows |
|---|---|
| `layout` | Fin pocket with zones, sensors, inlet and outlet |
| `dp_rise_vs_severity` | Pressure-drop rise against blockage severity |
| `dp_vs_flow` | Pressure drop against flow for clean runs |
| `sensor_response_map` | Mean sensor residual for each blocked zone |
| `raw_vs_physics` | Raw features against physics-informed features |
| `confusion_test`, `confusion_cv` | Zone confusion matrices |
| `severity_parity` | Predicted against true severity |
| `sparse_sensors` | Accuracy against number of sensors |
| `noise_robustness` | Accuracy against sensor noise, with and without noise-augmented training |

### Tables (LaTeX, `results/tables/`)
`verification`, `ml_results`, `flow_extrapolation`, `detection_rate`, `analytical_checks`, `mesh_convergence`

## Demo
Pick a run or upload an Icepak summary report; the app says whether the plate is blocked, where, and how badly.
It runs offline on the saved models in `models/`:
```bash
py -3.13 -m pip install -r requirements.txt     # once
py -3.13 -m streamlit run app/demo.py           # run from the repository root
```
(macOS/Linux: use `python` in place of `py -3.13`.)

![Demo app showing hidden test run D013](figures/demo_screenshot.png)

The models are refitted and checked against `results/ml_results.json` by `src/export_models.py`;
`python tests/test_demo_predictions.py` rechecks all 18 test runs.

## Reproduce everything
Needs Python 3.12 or newer. One command creates `.venv`, installs the pinned libraries and
regenerates every result, table and figure (about 5 minutes):
```bash
git clone https://github.com/Druv08/tempsentinel-coldplate-ml.git
cd tempsentinel-coldplate-ml
python run_all.py                # Windows with several Pythons: py -3.13 run_all.py
```
Steps, in order (each can also be run alone with the `.venv` Python):

| Script | Output |
|---|---|
| `src/parse_reports.py` | `data/processed/all_runs.csv` |
| `src/train_eval.py` | `results/ml_results.json` |
| `src/verification.py` | `results/tables/verification.tex` |
| `src/extra_experiments.py` | `results/extra_experiments.json`, `results/*.csv`, remaining `results/tables/*.tex` |
| `src/analytical_checks.py` | `results/analytical_checks.md`, `results/tables/analytical_checks.tex`, `results/tables/mesh_convergence.tex`, `dp_vs_flow` figure |
| `src/fig_physics.py` | physics figures |
| `src/fig_ml.py` | ML figures |

Keep the pinned versions: scikit-learn 1.7 gives different random-forest and gradient-boosting
detection scores (the linear model is unaffected).

## Dataset
- 94 steady-state CFD runs (Icepak 2024 R1, ~2.65 M cells, laminar, water inlet 45 °C, 150 iterations).
- Varied per run (Latin hypercube): blockage zone (none or 1 of 9), deposit height 20–80 % of fin height,
  flow 0.40–0.80 L/min, GPU 194–277 W, HBM7/HBM8 30–60 W each.
- Outputs: GPU/HBM max & mean temperature, inlet/outlet pressure, outlet temperature, 9 sensor temperatures.
- Fixed hidden test set chosen before any run (18 of the 20 planned test runs completed).
- Verification: V1 (pilot/medium mesh), V2 (coarse), V3 (fine), V4 (300 iterations).

## Note
The base cold-plate geometry (ASME competition design) is not included; the generator scripts
need it to rebuild the Icepak input files. `src/analytical_checks.py` also needs a
private parameter file: set `TEMPSENTINEL_MODEL_PARAMS` to its path. Without it, `run_all.py` skips that step and keeps the
committed results.
