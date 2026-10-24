# Ice-bank cold storage: state of power, physics placement in RL, and a calibrated feasibility layer

Code, input data and summary results for the simulation study on (i) the gap between state of
charge (SoC) and state of power (SoP) of a plate-type ice thermal storage, (ii) where physical
knowledge should enter deep reinforcement learning (DRL) for such a tank, (iii) sensing and state
estimation of the local phase state, and (iv) an SoP-based feasibility layer with conformal calibration.

All results are from simulation; no hardware experiment is included.

## Contents

| Path | Content |
|---|---|
| `src/` | 1D enthalpy digital twin, Gymnasium environment (`environment/pcm_env.py`), controllers (rule-based, MPC, SAC agents), estimators (UKF, sensor model), statistics, unified evaluation (`evaluate.py`) |
| `phys/` | Physics studies P1–P5: reference model R1 and conductance (P1), SoC–SoP map (P2), sensors (P3), oracle–sensor decomposition (P4), feasibility layer (P5) |
| `data/eplus/` | Hourly cooling load of the DOE/PNNL HotelLarge prototype (ASHRAE 90.1-2019) from EnergyPlus 26.1 for Hanoi, Da Nang and Ho Chi Minh City, plus localised IDF files |
| `data/VNM_*_TMYx*` | TMYx weather files (climate.onebuilding.org) |
| `data/ansys/` | ANSYS Fluent 2026 R1 2D verification runs (unit cell, solidification) |
| `results/` | Summary JSON files behind every number in the paper, plus per-seed records and reference states needed by the figure scripts |
| `manuscript/assets/*/scripts/` | Scripts that draw the paper's figures and tables; `provenance/` holds the data extracted for each figure |

Not included (available from the authors on reasonable request): ~850 trained checkpoints (3.3 GB),
training logs, per-step evaluation logs, and the full development/test record sets.

## Setup

Python 3.11–3.13.

```bash
pip install -r requirements.txt
```

Run every command from the repository root so that `src/`, `phys/`, `data/` and `results/` resolve.

**Important:** the environment reads the EnergyPlus loads in `data/eplus/`. If that folder is missing
it falls back to a synthetic load without raising an error, and results will differ.

## Reproducing

- Unified evaluation (single source of every controller metric; 28 fixed evaluation days):
  `python -m src.evaluate --scenarios all`
- Training an agent: `python -m src.train --mode train_pcrl --timesteps 200000 --algorithm SAC`
  (see `src/agents/env_config.py` for the configurations used).
- Physics studies: entry points in `phys/p1_sop`, `phys/p2_map`, `phys/p3_sensors`, `phys/p4_gap`, `phys/p5_feasibility`.
- Figures and tables: `python manuscript/assets/<part>/scripts/<script>.py`; each script reads only the
  JSON files listed at its top and writes to `manuscript/assets/<part>/plots|diagrams|tables/`.

Statistics: the unit of replication is the training seed; effects are seed-paired mean differences with
percentile-bootstrap CI95; p-values are exact sign-flip tests with Holm correction within pre-declared
families (`src/stats.py`).

## Provenance note

The code in `src/` and `phys/` corresponds to commit `8f79418` (2026-10-24) of the authors' working
repository. For this release, inline comments were removed and docstrings were shortened to a one-line
summary (the working notes referred to internal documents not included here). No executable code was
changed: the abstract syntax tree of every edited file
is identical to the original once string literals are ignored, and a one-day simulation with a fixed
action sequence gives a bit-identical SHA-256 hash of all observations and rewards in both versions.
The `git_hash` fields inside result JSON files refer to commits of the working repository.

## Licence and citation

To be added by the authors before publication.
