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
| `src/` | Report parsing, model training and evaluation |
| `generator/` | Scripts that generated the Icepak input files (base model not included) |
| `figures/`, `results/` | Outputs |

## Quick start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/parse_reports.py      # -> data/processed/all_runs.csv
python src/train_eval.py         # -> results/ml_results.json + printed tables
```

## Dataset
- 94 steady-state CFD runs (Icepak 2024 R1, ~2.65 M cells, laminar, water inlet 45 °C, 150 iterations).
- Varied per run (Latin hypercube): blockage zone (none or 1 of 9), deposit height 20–80 % of fin height,
  flow 0.40–0.80 L/min, GPU 194–277 W, HBM7/HBM8 30–60 W each.
- Outputs: GPU/HBM max & mean temperature, inlet/outlet pressure, outlet temperature, 9 sensor temperatures.
- Fixed hidden test set chosen before any run (18 of the 20 planned test runs completed).
- Verification: V1 (pilot/medium mesh), V2 (coarse), V3 (fine), V4 (300 iterations).

## Note
The base cold-plate geometry (ASME competition design) is not included; the generator scripts
need it to rebuild the Icepak input files.
