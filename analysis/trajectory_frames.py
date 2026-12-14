"""Read and align complete trajectory and moment dump frames by timestep."""

from __future__ import annotations

import gzip
import logging
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class DumpFrame:
    timestep: int
    fields: list[str]
    rows: list[list[str]]
    bounds: np.ndarray


def iter_dump_frames(path: Path) -> Iterator[DumpFrame]:
    try:
        with gzip.open(path, "rt") as handle:
            while True:
                marker = handle.readline()
                if not marker:
                    return
                if marker.strip() != "ITEM: TIMESTEP":
                    raise ValueError(f"expected 'ITEM: TIMESTEP', found {marker.strip()!r}")
                timestep_line = handle.readline()
                if not timestep_line:
                    return
                timestep = int(timestep_line.strip())
                if handle.readline().strip() != "ITEM: NUMBER OF ATOMS":
                    raise ValueError("missing 'ITEM: NUMBER OF ATOMS' marker")
                atom_count = int(handle.readline().strip())
                if not handle.readline().startswith("ITEM: BOX BOUNDS"):
                    raise ValueError("missing 'ITEM: BOX BOUNDS' marker")
                bounds_rows = [handle.readline().split() for _ in range(3)]
                if any(len(row) < 2 for row in bounds_rows):
                    return
                bounds = np.array([[float(row[0]), float(row[1])] for row in bounds_rows])
                atom_marker = handle.readline().split()
                if len(atom_marker) < 3 or atom_marker[:2] != ["ITEM:", "ATOMS"]:
                    raise ValueError("missing 'ITEM: ATOMS' marker")
                fields = atom_marker[2:]
                rows = []
                for _ in range(atom_count):
                    line = handle.readline()
                    if not line:
                        return
                    values = line.split()
                    if len(values) != len(fields):
                        raise ValueError("atom row does not match declared dump fields")
                    rows.append(values)
                yield DumpFrame(timestep, fields, rows, bounds)
    except (EOFError, OSError, ValueError, gzip.BadGzipFile, zlib.error) as error:
        logging.warning("Stopped reading %s after malformed or corrupted data: %s", path, error)


def last_common_frames(traj_path: Path, mu_path: Path, n: int) -> list[tuple[DumpFrame, DumpFrame]]:
    """Return up to n final matching complete frames in increasing timestep order."""
    if n < 1:
        raise ValueError("Number of last frames must be positive.")
    def ordered(path):
        previous = None
        for frame in iter_dump_frames(path):
            if previous is not None and frame.timestep <= previous:
                raise ValueError(f"Timesteps must be strictly increasing in {path}.")
            previous = frame.timestep
            yield frame

    traj_iter, mu_iter = ordered(traj_path), ordered(mu_path)
    traj, mu = next(traj_iter, None), next(mu_iter, None)
    selected = deque(maxlen=n)
    while traj is not None and mu is not None:
        if traj.timestep == mu.timestep:
            selected.append((traj, mu))
            traj, mu = next(traj_iter, None), next(mu_iter, None)
        elif traj.timestep < mu.timestep:
            traj = next(traj_iter, None)
        else:
            mu = next(mu_iter, None)
    if not selected:
        raise ValueError(f"No common complete timestep between {traj_path} and {mu_path}")
    return list(selected)
