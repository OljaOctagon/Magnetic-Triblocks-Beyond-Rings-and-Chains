#!/usr/bin/env python3
"""Extract per-cluster topology features from MAG2P dumps (L1b)."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from trajectory_frames import last_common_frames

try:
    import numba
except Exception:  # pragma: no cover
    numba = None

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = REPO_ROOT / "paper/data/l1/MAG2P_order_parameters_per_cluster.pickle"
RUN_PATTERN = re.compile(
    r"^mag2p_shift_(?P<shift>[^_]+)_lambda_(?P<lambda>[^_]+)_phi2d_(?P<phi2d>[^_]+)_rid_(?P<rid>[^_]+)$"
)
NPARTICLES = 1000
NATOMS = 3000
NSKIP = 9
LX_BOX = 270.0
LY_BOX = 270.0
LZ_BOX = 3.0
CUTOFF = 1.8

TYPE_TO_CODE = {
    "liquid": 0, "ring": 1, "chain": 2, "strongly_clustered": 3,
    "complex_network": 4, "tree": 5, "branched": 6, "other": 7,
}


@dataclass(frozen=True)
class RunInfo:
    path: Path
    shift: float
    lambda_value: float
    phi2d: float
    rid: int


def load_cfg(path: Path) -> dict:
    try:
        import yaml
        return yaml.safe_load(open(path))
    except Exception:
        import ast
        data = {}; stack = [(0, data)]
        for raw in path.read_text().splitlines():
            line = raw.rstrip()
            if not line or line.lstrip().startswith('#'):
                continue
            indent = len(line) - len(line.lstrip(' '))
            key, _, val = line.partition(':'); key = key.strip(); val = val.strip()
            while stack and indent < stack[-1][0]:
                stack.pop()
            cur = stack[-1][1]
            if val == '':
                cur[key] = {}; stack.append((indent + 2, cur[key]))
            else:
                try: cur[key] = ast.literal_eval(val)
                except Exception: cur[key] = val
        return data


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate per-cluster MAG2P topology features (L1b).")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "paper.yaml")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--input-glob", default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--mode", choices=["last", "all", "subsample"], default=None)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--n-last-frames", type=int, default=None)
    p.add_argument("--frame-step", type=int, default=10)
    p.add_argument("--export-vmd", action="store_true")
    p.add_argument("--vmd-dir", type=Path, default=None, help="Where to write VMD outputs (never raw data dir).")
    p.add_argument("--include-frame-column", action="store_true", help="Include frame column (auto-on for all/subsample).")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--max-files", type=int)
    p.add_argument("--full-run", action="store_true")
    args = p.parse_args()
    modes = int(args.validate_only) + int(args.max_files is not None) + int(args.full_run)
    if modes != 1:
        p.error("Choose exactly one of --validate-only, --max-files, or --full-run; full processing is never implicit.")
    if args.max_files is not None and args.max_files <= 0:
        p.error("--max-files must be positive")
    if args.workers is not None and args.workers <= 0:
        p.error("--workers must be positive")
    if args.max_frames is not None and args.max_frames <= 0:
        p.error("--max-frames must be positive")
    if args.frame_step <= 0:
        p.error("--frame-step must be positive")
    return args


def resolve(args: argparse.Namespace) -> argparse.Namespace:
    cfg = load_cfg(args.config) if args.config.exists() else {}
    l1 = cfg.get("l1", {})
    args.data_root = Path(args.data_root or l1.get("raw_data_root") or "").expanduser()
    if str(args.data_root) in ("", "."):
        raise ValueError("raw data root not set; pass --data-root or set l1.raw_data_root in config")
    args.data_root = args.data_root.resolve()
    args.input_glob = args.input_glob or l1.get("run_glob", "mag2p_shift_*")
    out = args.output or (l1.get("outputs", {}) or {}).get("per_cluster_pickle") or str(DEFAULT_OUTPUT)
    args.output = Path(out)
    if not args.output.is_absolute():
        args.output = (REPO_ROOT / args.output).resolve()
    args.workers = args.workers if args.workers is not None else int(l1.get("workers", 1))
    args.mode = args.mode or l1.get("mode", "last")
    args.n_last_frames = args.n_last_frames if args.n_last_frames is not None else int(l1.get("n_last_frames", 1))
    if args.n_last_frames < 1:
        raise ValueError("--n-last-frames must be positive")
    if args.n_last_frames > 1 and args.mode != "last":
        raise ValueError("--n-last-frames requires --mode last; all/subsample use their separate frame selection.")
    if args.max_frames is None and l1.get("max_frames") is not None:
        args.max_frames = int(l1["max_frames"])
    if not args.export_vmd and bool(l1.get("export_vmd", False)):
        args.export_vmd = True
    vmd = args.vmd_dir or (l1.get("outputs", {}) or {}).get("vmd_dir") or str(REPO_ROOT / "paper/data/l1/vmd")
    args.vmd_dir = Path(vmd)
    if not args.vmd_dir.is_absolute():
        args.vmd_dir = (REPO_ROOT / args.vmd_dir).resolve()
    if args.mode != "last":
        args.include_frame_column = True
    return args


def parse_run_directory(path: Path) -> RunInfo | None:
    match = RUN_PATTERN.match(path.name)
    if not match:
        logging.warning("Skipping unparseable directory name: %s", path)
        return None
    try:
        return RunInfo(path=path, shift=float(match.group("shift")), lambda_value=float(match.group("lambda")),
                       phi2d=float(match.group("phi2d")), rid=int(match.group("rid")))
    except ValueError:
        logging.warning("Skipping directory with non-numeric parameters: %s", path)
        return None


def discover_runs(data_root: Path, input_glob: str) -> list[RunInfo]:
    if not data_root.is_dir():
        raise FileNotFoundError(f"Data root does not exist or is not a directory: {data_root}")
    runs = []
    for path in sorted(data_root.glob(input_glob)):
        if not path.is_dir():
            continue
        run = parse_run_directory(path)
        if run is not None and (run.path / "traj.gz").is_file() and (run.path / "mu.gz").is_file():
            runs.append(run)
        elif run is not None:
            logging.warning("Skipping %s; missing traj.gz or mu.gz", run.path)
    return runs


def select_runs(args: argparse.Namespace, runs: list[RunInfo]) -> list[RunInfo]:
    if args.validate_only:
        wanted = {(0.1, 10.0), (0.4, 5.0), (0.6, 5.0)}
        selected = []
        for s, l in wanted:
            matches = [r for r in runs if r.shift == s and r.lambda_value == l]
            if not matches:
                raise ValueError(f"No valid directory for shift={s} lambda={l}")
            selected.append(sorted(matches, key=lambda r: str(r.path))[0])
        return selected
    if args.max_files is not None:
        return runs[: args.max_files]
    return runs


def _safe_float(tok: str) -> float:
    try:
        return float(tok)
    except Exception:
        # handle garbage like '0..5832'
        cleaned = tok.replace('..', '.')
        return float(cleaned)


def read_lammpstrj(t: Path):
    frames = []
    frame_nr_old = -1
    if not t.is_file():
        return np.array(frames)
    try:
        with gzip.open(t, "rt") as traj_file:
            for i, line in enumerate(traj_file):
                modulo = i % (NSKIP + NATOMS)
                frame_nr = i // (NSKIP + NATOMS)
                if frame_nr != frame_nr_old:
                    frames.append([])
                if modulo >= NSKIP:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    typ = _safe_float(parts[1])
                    if not np.isfinite(typ):
                        continue
                    if int(typ) == 1:
                        x = _safe_float(parts[2]) * LX_BOX
                        y = _safe_float(parts[3]) * LY_BOX
                        z = _safe_float(parts[4]) * LZ_BOX
                        frames[-1].append([x, y, z])
                frame_nr_old = frame_nr
    except (EOFError, IndexError, ValueError, gzip.BadGzipFile, zlib.error, OverflowError) as er:
        logging.warning("Caught error in %s: %s", t, er)
    if frames and len(frames[-1]) != NPARTICLES:
        del frames[-1]
    frames = [f for f in frames if len(f) == NPARTICLES]
    if not frames:
        return np.array([], dtype=float)
    try:
        return np.array(frames, dtype=float)
    except Exception:
        good = []
        for f in frames:
            try:
                a = np.array(f, dtype=float)
                if a.shape == (NPARTICLES, 3):
                    good.append(a)
            except Exception:
                continue
        return np.array(good, dtype=float) if good else np.array([], dtype=float)


def read_moments(mu: Path):
    """Read mu.gz; keep one representative type-2 moment per frame (matches legacy behavior)."""
    frames = []
    frame_nr_old = -1
    if not mu.is_file():
        return np.array(frames)
    try:
        with gzip.open(mu, "rt") as traj_file:
            eval_row = True
            for i, line in enumerate(traj_file):
                modulo = i % (NSKIP + NATOMS)
                frame_nr = i // (NSKIP + NATOMS)
                if frame_nr != frame_nr_old:
                    frames.append([])
                    eval_row = True
                if modulo >= NSKIP:
                    parts = line.split()
                    if len(parts) < 9:
                        continue
                    typ = _safe_float(parts[2])
                    if not np.isfinite(typ):
                        continue
                    if int(typ) == 2 and eval_row:
                        frames[-1].append([_safe_float(parts[6]), _safe_float(parts[7]), _safe_float(parts[8])])
                        eval_row = False
                frame_nr_old = frame_nr
    except (EOFError, IndexError, ValueError, gzip.BadGzipFile, zlib.error, OverflowError) as er:
        logging.warning("Caught error in %s: %s", mu, er)
    if frames and len(frames[-1]) != NPARTICLES:
        del frames[-1]
    # legacy: frames contain 1 vector each; keep non-empty frames
    frames = [f for f in frames if len(f) > 0]
    if not frames:
        return np.array([], dtype=float)
    try:
        return np.array(frames, dtype=float)
    except Exception:
        return np.array([np.array(f, dtype=float) for f in frames if len(f) > 0], dtype=object)


def _distances_py(frame_i: np.ndarray) -> np.ndarray:
    dist_norm = []
    for i, ipos in enumerate(frame_i):
        for j, jpos in enumerate(frame_i):
            if j > i:
                dx = ipos[0] - jpos[0]
                dy = ipos[1] - jpos[1]
                dz = ipos[2] - jpos[2]
                dx = np.sign(dx) * min(abs(dx), LX_BOX - abs(dx))
                dy = np.sign(dy) * min(abs(dy), LY_BOX - abs(dy))
                dist_norm.append(np.sqrt(dx * dx + dy * dy + dz * dz) ** 2)
    return np.array(dist_norm)


if numba is not None:
    @numba.njit(fastmath=True, parallel=False)
    def numba_distances(frame_i):  # type: ignore[misc]
        dist_norm = []
        for i in range(frame_i.shape[0]):
            for j in range(frame_i.shape[0]):
                if j > i:
                    dx = frame_i[i, 0] - frame_i[j, 0]
                    dy = frame_i[i, 1] - frame_i[j, 1]
                    dz = frame_i[i, 2] - frame_i[j, 2]
                    dx = np.sign(dx) * min(np.abs(dx), LX_BOX - np.abs(dx))
                    dy = np.sign(dy) * min(np.abs(dy), LY_BOX - np.abs(dy))
                    dist_norm.append(np.sqrt(dx * dx + dy * dy + dz * dz) ** 2)
        return dist_norm
else:
    numba_distances = _distances_py


def calculate_neighbours_fast(sq_dist, cutoff):
    b = np.where((sq_dist < cutoff) & (sq_dist > 0.01))
    return [[int(b[0][i]), int(b[1][i])] for i in range(len(b[0]))]


def generate_graph(cutoff, dist_squareform):
    neighbour_list = calculate_neighbours_fast(dist_squareform, cutoff)
    G = nx.Graph()
    G.add_edges_from(neighbour_list)
    return G


def calculate_degree_per_cluster(G, _nparticles):
    avg_degrees = {}
    for cluster_id, component in enumerate(nx.connected_components(G)):
        subgraph = G.subgraph(component)
        avg_degrees[cluster_id] = sum(dict(subgraph.degree()).values()) / len(component)
    return avg_degrees


def calculate_size_per_cluster(G):
    return {cluster_id: len(component) for cluster_id, component in enumerate(nx.connected_components(G))}


def comprehensive_structure_classification(G, clustering_threshold=0.5):
    classification = {}
    for cluster_id, component in enumerate(nx.connected_components(G)):
        subgraph = G.subgraph(component)
        cluster_size = len(component)
        degrees = dict(subgraph.degree())
        degree_list = list(degrees.values())
        edges = subgraph.number_of_edges()
        nodes = subgraph.number_of_nodes()
        avg_degree = sum(degree_list) / len(degree_list) if degree_list else 0
        cyclomatic_complexity = edges - nodes + 1
        degree_1_count = sum(1 for d in degree_list if d == 1)
        degree_2_count = sum(1 for d in degree_list if d == 2)
        degree_3_plus_count = sum(1 for d in degree_list if d >= 3)
        clustering_coeff = nx.average_clustering(subgraph)
        is_strict_ring = (edges == nodes and degree_1_count == 0 and degree_2_count == cluster_size and degree_3_plus_count == 0)
        is_strict_chain = (degree_3_plus_count == 0 and degree_1_count >= 2 and cyclomatic_complexity == 0 and all(d in [1, 2] for d in degree_list))
        is_strongly_clustered = clustering_coeff > clustering_threshold
        is_branched = degree_3_plus_count > 0
        is_tree = cyclomatic_complexity == 0 and is_branched
        is_complex_network = cyclomatic_complexity > 0 and is_branched
        if is_strict_ring:
            structure_type = "ring"
        elif is_strict_chain:
            structure_type = "chain"
        elif is_strongly_clustered:
            structure_type = "strongly_clustered"
        elif is_complex_network:
            structure_type = "complex_network"
        elif is_tree:
            structure_type = "tree"
        elif is_branched:
            structure_type = "branched"
        else:
            structure_type = "other"
        classification[cluster_id] = {
            "cluster_size": cluster_size, "structure_type": structure_type, "is_liquid": False,
            "is_strict_ring": is_strict_ring, "is_strict_chain": is_strict_chain,
            "is_strongly_clustered": is_strongly_clustered, "is_tree": is_tree,
            "is_complex_network": is_complex_network, "is_branched": is_branched,
            "avg_degree": avg_degree, "avg_clustering_coefficient": clustering_coeff,
            "branch_points": degree_3_plus_count, "degree_0_count": 0,
            "degree_1_count": degree_1_count, "degree_2_count": degree_2_count,
            "degree_3_plus_count": degree_3_plus_count, "cyclomatic_complexity": cyclomatic_complexity,
        }
    return classification


def analyze_one_frame(xyz, *, idir: str, frame_index: int, export_vmd: bool = False):
    dist = numba_distances(xyz)
    dist_squareform = squareform(dist)
    G = generate_graph(CUTOFF, dist_squareform)
    avg_degrees = calculate_degree_per_cluster(G, NPARTICLES)
    cluster_sizes = calculate_size_per_cluster(G)
    classification = comprehensive_structure_classification(G)

    results_list = []
    for cluster_id in avg_degrees.keys():
        class_info = classification[cluster_id]
        results_list.append({
            "file_id": idir, "frame": frame_index,
            "lambda": float(idir.rstrip('/').split("_")[4]), "shift": float(idir.rstrip('/').split("_")[2]),
            "cluster_id": cluster_id, "cluster_size": cluster_sizes[cluster_id], "avg_degree": avg_degrees[cluster_id],
            **{k: class_info[k] for k in [
                "structure_type","is_liquid","is_strict_ring","is_strict_chain","is_strongly_clustered","is_tree",
                "is_complex_network","is_branched","avg_clustering_coefficient","branch_points","degree_0_count",
                "degree_1_count","degree_2_count","degree_3_plus_count","cyclomatic_complexity"]},
        })

    nodes_in_graph = sum(1 for c in nx.connected_components(G) for _ in c)
    # nodes_in_graph above counts nodes in components; but graph has no isolated nodes added except through edges.
    # reproduce original behavior: use G.number_of_nodes() on graph built from edges only.
    G_edges_only = nx.Graph()
    G_edges_only.add_edges_from(calculate_neighbours_fast(dist_squareform, CUTOFF))
    nodes_in_graph = G_edges_only.number_of_nodes()
    num_singletons = max(0, NPARTICLES - nodes_in_graph)
    next_cluster_id = (max(avg_degrees.keys()) + 1) if avg_degrees else 0
    for i in range(num_singletons):
        results_list.append({
            "file_id": idir, "frame": frame_index,
            "lambda": float(idir.rstrip('/').split("_")[4]), "shift": float(idir.rstrip('/').split("_")[2]),
            "cluster_id": next_cluster_id + i, "cluster_size": 1, "avg_degree": 0.0,
            "structure_type": "liquid", "is_liquid": True, "is_strict_ring": False, "is_strict_chain": False,
            "is_strongly_clustered": False, "is_tree": False, "is_complex_network": False, "is_branched": False,
            "avg_clustering_coefficient": 0.0, "branch_points": 0, "degree_0_count": 1, "degree_1_count": 0,
            "degree_2_count": 0, "degree_3_plus_count": 0, "cyclomatic_complexity": 0,
        })

    df_frame = pd.DataFrame(results_list)
    vmd_labels = None
    if export_vmd:
        labels = np.full(NPARTICLES, -1, dtype=np.float32)
        for cluster_id, component in enumerate(nx.connected_components(G_edges_only)):
            stype = classification.get(cluster_id, {}).get("structure_type", "other")
            code = float(TYPE_TO_CODE.get(stype, TYPE_TO_CODE["other"]))
            for node in component:
                labels[int(node)] = code
        labels[labels < 0] = float(TYPE_TO_CODE["liquid"])
        vmd_labels = labels
    return df_frame, vmd_labels


def process_run(run: RunInfo, *, mode: str, export_vmd: bool, max_frames: int | None, frame_step: int, vmd_dir: Path, include_frame_column: bool, n_last_frames: int = 1) -> pd.DataFrame | None:
    if mode == "last":
        pairs = last_common_frames(run.path / "traj.gz", run.path / "mu.gz", n_last_frames)
        idir = run.path.name + "/"
        results, vmd_label_frames = [], []
        for traj_frame, _ in pairs:
            fields = {name: index for index, name in enumerate(traj_frame.fields)}
            if not {"type", "xs", "ys", "zs"}.issubset(fields):
                raise ValueError("Trajectory frame is missing type or scaled coordinates.")
            xyz = np.asarray([[float(row[fields["xs"]]) * LX_BOX, float(row[fields["ys"]]) * LY_BOX,
                               float(row[fields["zs"]]) * LZ_BOX]
                              for row in traj_frame.rows if int(row[fields["type"]]) == 1], dtype=float)
            if xyz.shape != (NPARTICLES, 3):
                raise ValueError(f"Expected {NPARTICLES} centers at timestep {traj_frame.timestep}.")
            df_frame, labels = analyze_one_frame(xyz, idir=idir, frame_index=traj_frame.timestep, export_vmd=export_vmd)
            df_frame = df_frame.rename(columns={"frame": "timestep"})
            results.append(df_frame)
            if export_vmd:
                vmd_label_frames.append(labels)
        if export_vmd:
            run_vmd = vmd_dir / run.path.name
            run_vmd.mkdir(parents=True, exist_ok=True)
            np.savetxt(run_vmd / "cluster_type_user.dat", np.stack(vmd_label_frames, axis=0), fmt="%.0f")
            with (run_vmd / "cluster_type_legend.txt").open("w") as f:
                for key, value in TYPE_TO_CODE.items():
                    f.write(f"{int(value)}\t{key}\n")
        return pd.concat(results, ignore_index=True)
    frames = read_lammpstrj(run.path / "traj.gz")
    frames_mu = read_moments(run.path / "mu.gz")
    if not (frames.size > 0 and frames_mu.size > 0):
        logging.warning("Problem with folder %s. Results not evaluated", run.path)
        return None
    if mode == "last":
        frame_indices = [len(frames) - 1]
    elif mode == "all":
        frame_indices = list(range(len(frames)))
    elif mode == "subsample":
        frame_indices = list(range(0, len(frames), frame_step))
    else:
        raise ValueError(f"unknown mode: {mode}")
    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]

    # match old file_id style (trailing slash basename form used in frozen pickle appears as '.../'? we'll use name+'/')
    idir = run.path.name + "/"
    dfs = []
    vmd_label_frames = []
    for t in frame_indices:
        df_frame, labels = analyze_one_frame(frames[t], idir=idir, frame_index=t, export_vmd=export_vmd)
        dfs.append(df_frame)
        if export_vmd:
            vmd_label_frames.append(labels)
    df_out = pd.concat(dfs, ignore_index=True)
    if not include_frame_column and "frame" in df_out.columns:
        df_out = df_out.drop(columns=["frame"])
    if export_vmd:
        run_vmd = vmd_dir / run.path.name
        run_vmd.mkdir(parents=True, exist_ok=True)
        np.savetxt(run_vmd / "cluster_type_user.dat", np.stack(vmd_label_frames, axis=0), fmt="%.0f")
        with open(run_vmd / "cluster_type_legend.txt", "w") as f:
            for k, v in TYPE_TO_CODE.items():
                f.write(f"{int(v)}\t{k}\n")
    return df_out


def worker(payload: dict) -> pd.DataFrame | None:
    run = RunInfo(**{**payload["run"], "path": Path(payload["run"]["path"])})
    try:
        return process_run(run, mode=payload["mode"], export_vmd=payload["export_vmd"], max_frames=payload["max_frames"],
                           frame_step=payload["frame_step"], vmd_dir=Path(payload["vmd_dir"]), include_frame_column=payload["include_frame_column"], n_last_frames=payload["n_last_frames"])
    except (EOFError, OSError, ValueError, RuntimeError, zlib.error) as error:
        logging.warning("Skipping %s: %s", run.path, error)
        return None


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = resolve(args)
    runs = discover_runs(args.data_root, args.input_glob)
    selected = select_runs(args, runs)
    if not selected:
        raise ValueError("No valid run directories selected.")
    logging.info("Selected %d directories (workers=%d mode=%s export_vmd=%s)", len(selected), args.workers, args.mode, args.export_vmd)
    for r in selected[:10]:
        logging.info("Selected: %s", r.path)
    if len(selected) > 10:
        logging.info("... (%d more)", len(selected) - 10)

    payloads = [{
        "run": {"path": str(r.path), "shift": r.shift, "lambda_value": r.lambda_value, "phi2d": r.phi2d, "rid": r.rid},
        "mode": args.mode, "export_vmd": args.export_vmd, "max_frames": args.max_frames, "frame_step": args.frame_step,
        "vmd_dir": str(args.vmd_dir), "include_frame_column": args.include_frame_column, "n_last_frames": args.n_last_frames,
    } for r in selected]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.export_vmd:
        args.vmd_dir.mkdir(parents=True, exist_ok=True)
    if args.workers == 1:
        results = [worker(p) for p in payloads]
    else:
        with mp.Pool(processes=args.workers) as pool:
            results = pool.map(worker, payloads)
    frames = [df for df in results if df is not None]
    if not frames:
        raise RuntimeError("No per-cluster rows were generated successfully.")
    df = pd.concat(frames, ignore_index=True)
    df.to_pickle(args.output)
    manifest = {
        "data_root": str(args.data_root), "input_glob": args.input_glob, "mode": args.mode,
        "export_vmd": args.export_vmd, "max_frames": args.max_frames, "frame_step": args.frame_step,
        "n_last_frames": args.n_last_frames, "frame_selection": "last available complete trajectory and moment frames matched by timestep" if args.mode == "last" else args.mode,
        "selected_timesteps": {str(key): sorted(group["timestep"].astype(int).unique().tolist()) for key, group in df.groupby("file_id")} if "timestep" in df else {},
        "workers": args.workers, "n_runs": len(selected), "n_rows": int(len(df)),
        "n_files": int(df["file_id"].nunique()) if "file_id" in df.columns else None,
        "columns": df.columns.tolist(),
        "selected_directories": [str(r.path) for r in selected],
        "output": str(args.output),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logging.info("Wrote %d rows (%d files) to %s", len(df), df['file_id'].nunique(), args.output)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        logging.error("%s", error)
        sys.exit(1)
