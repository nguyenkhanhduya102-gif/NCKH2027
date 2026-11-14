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

Python 3.11–3.13 (the results were produced with Python 3.13 and the versions pinned in `requirements.txt`).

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
- Figures and tables: `python manuscript/assets/<part>/scripts/<script>.py [--lang en]`; each script reads only the
  JSON files listed at its top and writes to `manuscript/assets/<part>/plots|diagrams|tables/` (`--lang en` gives the
  English labels used in the article). The table of the six guardrails is produced by
  `manuscript/assets/vat_ly/scripts/generate_tab_p5_lan_can_vi.py` and the feasibility-layer diagram by
  `generate_fig_lop_kha_thi_so_do_vi.py`.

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

The figure and table scripts under `manuscript/assets/` were refreshed on 2026-11-14 to the versions that
produced the figures of the submitted article, cleaned in the same way (same abstract syntax tree as the
working versions once docstrings are ignored). Two deliberate differences: the quick PDF preview of the RQ2
table was removed (it needed the authors' local LaTeX set-up), and `v3_common.py` looks up `tectonic` on the
PATH. Machine-specific absolute paths stored in `results/validation_fluent/*/compare.json` and in one
provenance file were replaced by repository-relative paths; no numerical value was changed.

## Known limitations

- The protocol documents of the physics studies (`docs/phys/P*.md`) are not included. The configuration
  fingerprint of `phys/p1_sop`, `phys/p2_map`, `phys/p3_sensors` and `phys/p5_feasibility` hashes these documents,
  so the P1–P5 entry points stop with `FileNotFoundError` until the documents are supplied (available from the
  authors on request).
- The data fingerprints of P1–P3 include the absolute path of the working repository and the exact source bytes
  of that repository, so the shipped intermediate state files are rejected by the P2 loader on any other machine.
  The P2 figure (`generate_fig_p2_soc_sop_vi.py`) therefore cannot be redrawn from the shipped files; the numbers it
  reports are in `results/phys/P2/p2_test.json` and `manuscript/assets/vat_ly/provenance/fig_p2_soc_sop_vi_data.json`.
- All other figure and table scripts run from this repository alone. Captions and footnotes of some tables
  were shortened by hand in the article; the numbers are identical.

## Licence and citation

Code: MIT License. Result files and the Fluent outputs of this study: CC BY 4.0. Third-party inputs keep their
original terms (see `LICENSE`).

Please cite the associated article and the archived version of this repository (see `CITATION.cff`;
the DOI is added when the archive is created).
