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

## Extract multiple final frames

Set `l1.n_last_frames` in `paper.yaml` (default `1`) or override it with
`--n-last-frames N`. Both extractors select up to N final complete timesteps
common to `traj.gz` and `mu.gz`; runs with fewer matched frames use those
available. Each configuration frame has its own `file_id`/`timestep` key.
Frames are separate embedding samples, while state-level coordinates,
connectivity and triptych statistics give each replica equal weight. q4/q6
means and histograms are saved per frame; the means are not embedding features.
The ordered fractions use the existing q4 and q6 thresholds of 0.35.

```bash
python3 reproduce.py extract-l1 --config paper.yaml --n-last-frames 3 --max-files 1
```

Omit `--max-files 1` for the full extraction. Outputs go to `paper/data/l1/`;
the frozen files under `paper/data/inputs/` remain available. Use
`python3 reproduce.py all-from-l1 --config paper.yaml --n-last-frames 3` to
run L1 and the downstream analysis with the extracted inputs. Like `all`,
recovery requires a fresh output directory (see the clean step above).

To compare the most recent new frame per run to the frozen inputs without
altering them:

```bash
python3 analysis/compare_legacy_extraction.py \
  --new-descriptors paper/data/l1/MAG2P_order_parameters_with_crystallinity.pickle \
  --new-topology paper/data/l1/MAG2P_order_parameters_per_cluster.pickle \
  --legacy-descriptors paper/data/inputs/MAG2P_order_parameters_with_crystallinity.pickle \
  --legacy-topology "paper/data/inputs/MAG2P_order_parameters_per_cluster-2026-1-13-18:15:54.pickle" \
  --output-dir paper/data/l1/legacy_comparison
```

The comparison reports per-feature differences and state-level topology and
q/orientation summaries. Legacy pickles without timestep information cannot
establish that their frames match the newly selected frames.

## Paper artifacts
1. `paper/figures/connectivity_state_diagram.*` (from topology state)
2. `paper/figures/Figure3-combined-state-diagram.*` (4-panel state diagram as in `state_diagram.ipynb`: connectivity + dominant orientation θ + q6/q4 crystallinity; uses notebook source pickles; λ<=20)
3. `paper/figures/Figure4-spectral-embedding.*` (from spectral embedding, k=50)
4. `paper/figures/SI-eigenvalue_diagnosis.*`
5. `paper/figures/SI-neighborhood_stability_k50.*`
6. `paper/figures/topology_recovery_k50_bar.*` + `paper/tables/*k50*.{csv,tex}`
7. `paper/figures/SI-spectral_heatmap_k50.*`
8. `paper/figures/SI-rg_only_spectral_*.*`

Parameters (k=50, seed=42, reps, k-grid, paths) are centralized in `paper.yaml`.

## Notes
- `clean` removes generated outputs under `paper/data/analysis`, `paper/data/sweeps`, `paper/figures`, `paper/tables` but keeps `paper/data/inputs` and `paper/data/golden`.
- Generated JSON/manifest paths are sanitized to repo-relative paths (`reproduce.py plot/all` and `reproduce.py sanitize`).
- Golden files in `paper/data/golden/` are parity references only (not pipeline inputs).
