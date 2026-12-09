# Magnetic Triblocks: Beyond Rings and Chains

Reproducible analysis/plotting workflow for the rigid magnetic triblock paper (spectral embedding + topology/connectivity analysis).

## Scope
- L2-L4 (analysis/plots) run from frozen pickles in `paper/data/inputs/`. L1 raw-trajectory extraction is available (slow, needs mounted raw data; raw data never copied).
- Recomputes L2/L3 analysis from scratch (ablation, connectivity recovery, 7-rep k-sweep) and plots the 7 paper artifacts.

## Inputs (frozen, not regenerated here)
- `paper/data/inputs/MAG2P_order_parameters_with_crystallinity.pickle`
- `paper/data/inputs/MAG2P_order_parameters_per_cluster-2026-1-13-18:15:54.pickle`
- `assets/panel_a_spectral_workflow_v5.svg`

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce from scratch (L2 -> plots)
```bash
python3 reproduce.py clean --config paper.yaml              # removes generated analysis/figures/tables/sweeps; keeps inputs/golden
python3 reproduce.py analyze-topology --config paper.yaml
python3 reproduce.py analyze-ablation --config paper.yaml   # k=50, full 31-combo ablation
python3 reproduce.py analyze-recovery --config paper.yaml   # topology recovery vs composition target
python3 reproduce.py sweep-k --config paper.yaml            # 7 reps x k grid (slow)
python3 reproduce.py build-tables --config paper.yaml
python3 reproduce.py plot --config paper.yaml --profile paper
# or
python3 reproduce.py clean --config paper.yaml
python3 reproduce.py all --config paper.yaml --profile paper
```

## Paper artifacts
1. `paper/figures/connectivity_state_diagram.*` (from topology state)
2. `paper/figures/state_diagram_triptych.*` (4-panel state diagram as in `state_diagram.ipynb`: connectivity + dominant orientation θ + q6/q4 crystallinity; uses notebook source pickles; λ<=20)
3. `paper/figures/main_spectral_embedding_k50.*` (from spectral embedding, k=50)
4. `paper/figures/eigenvalue_diagnosis_7reps.*`
5. `paper/figures/neighborhood_stability_7reps_k50.*`
6. `paper/figures/topology_recovery_7reps_k50_bar.*` + `paper/tables/*k50*.{csv,tex}`
7. `paper/figures/spectral_heatmap_7reps_k50.*`
8. `paper/figures/rg_only_spectral_*.*`

Parameters (k=50, seed=42, reps, k-grid, paths) are centralized in `paper.yaml`.

## Notes
- `clean` removes generated outputs under `paper/data/analysis`, `paper/data/sweeps`, `paper/figures`, `paper/tables` but keeps `paper/data/inputs` and `paper/data/golden`.
- Generated JSON/manifest paths are sanitized to repo-relative paths (`reproduce.py plot/all` and `reproduce.py sanitize`).
- Golden files in `paper/data/golden/` are parity references only (not pipeline inputs).
