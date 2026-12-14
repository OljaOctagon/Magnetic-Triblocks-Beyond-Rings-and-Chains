#!/usr/bin/env python3
"""Create separate Rg-only spectral scatter and state-diagram figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import cmasher as cmr
import numpy as np
from matplotlib.colors import Normalize, PowerNorm, TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter

import ML_diffusion_map_testing as analysis
import make_main_figure as reference


DEFAULT_DATA_PATH = Path("paper/data/inputs/MAG2P_order_parameters_with_crystallinity.pickle")
DEFAULT_OUTPUT = Path("figures/rg_only_spectral")
FEATURE_SET = "Rg"
FEATURE_GROUPS = ["Rg"]
SCATTER_FIGURE_SIZE = (14.0, 9.0)
HEATMAP_FIGURE_SIZE = (14.0, 4.5)
TITLE_FONT_SIZE = 14
AXIS_LABEL_FONT_SIZE = 14
SCATTER_TICK_FONT_SIZE = 11
MAP_TICK_FONT_SIZE = 11
COLORBAR_TICK_FONT_SIZE = 10
COLORBAR_LABEL_FONT_SIZE = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--coordinates", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def scientific_formatter(exponent: int = -3) -> ScalarFormatter:
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((exponent, exponent))
    formatter.set_useOffset(False)
    return formatter


def format_spectral_axis(axis: plt.Axes, tick_size: float) -> None:
    axis.xaxis.set_major_formatter(scientific_formatter())
    axis.yaxis.set_major_formatter(scientific_formatter())
    axis.xaxis.get_offset_text().set_fontsize(tick_size)
    axis.yaxis.get_offset_text().set_fontsize(tick_size)


def compute_coordinates(
    data_path: Path, selected_k: int
) -> tuple[Any, dict[str, list[str]], dict[str, list[str]], dict[str, Any]]:
    df, feature_groups, crystallinity_info = analysis.load_and_validate_data(
        data_path, "none"
    )
    matrices, feature_columns = analysis.standardized_feature_matrices(
        df, feature_groups, {FEATURE_SET: FEATURE_GROUPS}
    )
    _, embeddings, _ = analysis.compute_detailed_embeddings(
        matrices, [selected_k], selected_k
    )
    coordinates = analysis.embedding_coordinate_table(
        df[analysis.metadata_columns(df)].reset_index(drop=True),
        embeddings[(FEATURE_SET, selected_k)],
        FEATURE_SET,
        selected_k,
    )
    return coordinates, feature_groups, feature_columns, crystallinity_info


def build_scatter_panel(
    figure: plt.Figure,
    spec: Any,
    coordinates: Any,
    y_column: str,
    colors: np.ndarray,
    cmap: Any,
    norm: Normalize,
    colorbar_label: str,
    title: str,
    ylabel: str,
) -> None:
    subgrid = spec.subgridspec(1, 2, width_ratios=(1, 0.045), wspace=0.13)
    axis = figure.add_subplot(subgrid[0])
    color_axis = figure.add_subplot(subgrid[1])
    x = coordinates["spectral_coordinate_1"].to_numpy(dtype=float)
    y = coordinates[y_column].to_numpy(dtype=float)
    scatter = axis.scatter(
        x,
        y,
        c=colors,
        cmap=cmap,
        norm=norm,
        s=analysis.EMBEDDING_MARKER_SIZE,
        alpha=analysis.EMBEDDING_MARKER_OPACITY,
        linewidths=0,
        rasterized=True,
    )
    x_limits = (
        float(x.min() - max(np.ptp(x) * 0.04, 1e-12)),
        float(x.max() + max(np.ptp(x) * 0.04, 1e-12)),
    )
    y_limits = (
        float(y.min() - max(np.ptp(y) * 0.04, 1e-12)),
        float(y.max() + max(np.ptp(y) * 0.04, 1e-12)),
    )
    axis.set(
        xlim=x_limits,
        ylim=y_limits,
        xlabel=r"$\psi_1$",
        ylabel=ylabel,
    )
    axis.set_title(title, fontsize=TITLE_FONT_SIZE, fontweight="normal", pad=10)
    reference.style_axis(axis, SCATTER_TICK_FONT_SIZE, 2)
    format_spectral_axis(axis, SCATTER_TICK_FONT_SIZE)

    colorbar = figure.colorbar(scatter, cax=color_axis)
    colorbar.set_label(colorbar_label, fontsize=COLORBAR_LABEL_FONT_SIZE, labelpad=3)
    if colorbar_label == r"$\lambda$":
        colorbar.set_ticks(np.arange(0, 31, 10))
    colorbar.ax.yaxis.set_ticks_position("left")
    colorbar.ax.yaxis.set_label_position("right")
    colorbar.ax.tick_params(
        labelsize=COLORBAR_TICK_FONT_SIZE,
        pad=1,
        width=reference.MATPLOTLIB_AXIS_LINEWIDTH,
    )
    return axis, color_axis


def build_state_maps(
    figure: plt.Figure,
    specs: list[Any],
    coordinates: Any,
    lambda_limits: tuple[float, float],
) -> tuple[dict[int, Any], np.ndarray, np.ndarray, float]:
    grids, state_lambdas, state_shifts = reference.spectral_state_grids(
        coordinates, lambda_limits, (1, 2, 3)
    )
    color_limit = analysis.symmetric_limits(grids[1], grids[2])[2]
    spectral_cmap = analysis.cmr.pride.copy()
    spectral_cmap.set_bad(analysis.MISSING_CELL_COLOR)
    x_edges = reference.cell_edges(state_shifts)
    y_edges = reference.cell_edges(state_lambdas)
    displayed_limit = round(color_limit, 3)
    if displayed_limit >= color_limit:
        displayed_limit = float(np.floor(color_limit * 1000.0) / 1000.0)
    if displayed_limit <= 0.0:
        displayed_limit = color_limit
    ticks = [-displayed_limit, 0.0, displayed_limit]
    images = {}
    for index, spec in zip((1, 2, 3), specs):
        subgrid = spec.subgridspec(1, 2, width_ratios=(1, 0.055), wspace=0.24)
        axis = figure.add_subplot(subgrid[0])
        color_axis = figure.add_subplot(subgrid[1])
        image = axis.pcolormesh(
            x_edges,
            y_edges,
            np.ma.masked_invalid(grids[index].to_numpy(dtype=float)),
            cmap=spectral_cmap,
            norm=TwoSlopeNorm(vmin=-color_limit, vcenter=0, vmax=color_limit),
            shading="flat",
            rasterized=True,
        )
        axis.set(
            xlim=(x_edges[0], x_edges[-1]),
            ylim=(y_edges[0], y_edges[-1]),
            xlabel="shift",
        )
        axis.set_title(
            rf"({chr(ord('a') + index - 1)}) $\langle\psi_{index}\rangle$ state diagram",
            fontsize=TITLE_FONT_SIZE,
            fontweight="normal",
            pad=10,
        )
        if index == 1:
            axis.set_ylabel(r"$\lambda$")
        else:
            axis.tick_params(labelleft=False)
        reference.style_axis(axis, MAP_TICK_FONT_SIZE)
        colorbar = figure.colorbar(image, cax=color_axis)
        colorbar.set_label(
            rf"$\langle\psi_{index}\rangle$",
            fontsize=COLORBAR_LABEL_FONT_SIZE,
            labelpad=3,
        )
        colorbar.set_ticks(ticks)
        colorbar.formatter = scientific_formatter()
        colorbar.update_ticks()
        colorbar.ax.set_ylim(*colorbar.mappable.get_clim())
        colorbar.ax.yaxis.set_ticks_position("left")
        colorbar.ax.yaxis.set_label_position("right")
        colorbar.ax.tick_params(
            labelsize=COLORBAR_TICK_FONT_SIZE,
            pad=1,
            width=reference.MATPLOTLIB_AXIS_LINEWIDTH,
        )
        offset_text = colorbar.ax.yaxis.get_offset_text()
        offset_text.set_fontsize(COLORBAR_TICK_FONT_SIZE)
        offset_text.set_x(0.5)
        offset_text.set_horizontalalignment("center")
        images[index] = image
    return images, state_lambdas, state_shifts, color_limit


def configure_plot_style() -> tuple[str, bool]:
    font_name, lato_available = reference.choose_font()
    plt.rcParams.update(
        {
            "font.family": font_name,
            "font.size": AXIS_LABEL_FONT_SIZE,
            "axes.labelsize": AXIS_LABEL_FONT_SIZE,
            "axes.titlesize": TITLE_FONT_SIZE,
            "axes.linewidth": reference.MATPLOTLIB_AXIS_LINEWIDTH,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return font_name, lato_available


def build_scatter_figure(coordinates: Any) -> tuple[plt.Figure, dict[str, Any]]:
    font_name, lato_available = configure_plot_style()
    figure = plt.figure(figsize=SCATTER_FIGURE_SIZE, facecolor="white")
    grid = figure.add_gridspec(2, 2, wspace=0.34, hspace=0.42)
    figure.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.09)

    lambdas = coordinates["lambda"].to_numpy(dtype=float)
    shifts = coordinates["shift"].to_numpy(dtype=float)
    clipped_lambdas = np.clip(
        lambdas, analysis.LAMBDA_COLOR_VMIN, analysis.LAMBDA_COLOR_VMAX
    )
    shift_norm = Normalize(vmin=float(shifts.min()), vmax=float(shifts.max()))
    lambda_norm = PowerNorm(
        gamma=analysis.LAMBDA_COLOR_GAMMA,
        vmin=analysis.LAMBDA_COLOR_VMIN,
        vmax=analysis.LAMBDA_COLOR_VMAX,
    )

    build_scatter_panel(
        figure,
        grid[0, 0],
        coordinates,
        "spectral_coordinate_2",
        shifts,
        analysis.cmr.lilac,
        shift_norm,
        "shift",
        r"(a) $\psi_1$–$\psi_2$ colored by shift",
        r"$\psi_2$",
    )
    build_scatter_panel(
        figure,
        grid[0, 1],
        coordinates,
        "spectral_coordinate_2",
        clipped_lambdas,
        cmr.lavender,
        lambda_norm,
        r"$\lambda$",
        r"(b) $\psi_1$–$\psi_2$ colored by $\lambda$",
        r"$\psi_2$",
    )
    build_scatter_panel(
        figure,
        grid[1, 0],
        coordinates,
        "spectral_coordinate_3",
        shifts,
        analysis.cmr.lilac,
        shift_norm,
        "shift",
        r"(c) $\psi_1$–$\psi_3$ colored by shift",
        r"$\psi_3$",
    )
    build_scatter_panel(
        figure,
        grid[1, 1],
        coordinates,
        "spectral_coordinate_3",
        clipped_lambdas,
        cmr.lavender,
        lambda_norm,
        r"$\lambda$",
        r"(d) $\psi_1$–$\psi_3$ colored by $\lambda$",
        r"$\psi_3$",
    )

    details = {
        "font_family": font_name,
        "lato_available": lato_available,
        "layout": "two_by_two",
        "scatter_colormaps": {"shift": "cmr.lilac", "lambda": "cmr.lavender"},
        "scatter_normalization": {
            "shift": [float(shifts.min()), float(shifts.max())],
            "lambda": [
                analysis.LAMBDA_COLOR_VMIN,
                analysis.LAMBDA_COLOR_VMAX,
                analysis.LAMBDA_COLOR_GAMMA,
            ],
        },
    }
    return figure, details


def build_heatmap_figure(
    coordinates: Any, lambda_limits: tuple[float, float]
) -> tuple[plt.Figure, dict[str, Any]]:
    font_name, lato_available = configure_plot_style()
    figure = plt.figure(figsize=HEATMAP_FIGURE_SIZE, facecolor="white")
    grid = figure.add_gridspec(1, 3, wspace=0.38)
    figure.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.18)

    _, state_lambdas, state_shifts, color_limit = build_state_maps(
        figure,
        [grid[0, 0], grid[0, 1], grid[0, 2]],
        coordinates,
        lambda_limits,
    )
    details = {
        "font_family": font_name,
        "lato_available": lato_available,
        "layout": "one_by_three",
        "state_lambdas": state_lambdas.tolist(),
        "state_shifts": state_shifts.tolist(),
        "spectral_color_limit": color_limit,
        "spectral_color_limit_source": "psi1_and_psi2_reference_scale",
        "state_map_indices": [1, 2, 3],
    }
    return figure, details


def save_figure(figure: plt.Figure, paths: dict[str, Path]) -> None:
    try:
        figure.savefig(paths["svg"])
        figure.savefig(paths["pdf"])
        figure.savefig(paths["png"], dpi=400)
    finally:
        plt.close(figure)


def main() -> None:
    args = parse_args()
    data_path = args.data_path.expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Input pickle does not exist: {data_path}")
    output = args.output.expanduser().resolve()
    metadata_path = reference.output_paths(output)["json"]
    scatter_paths = reference.output_paths(
        output.with_name(f"{output.name}_scatters")
    )
    heatmap_paths = reference.output_paths(
        output.with_name(f"{output.name}_heatmaps")
    )
    coordinates_path = (
        args.coordinates.expanduser().resolve()
        if args.coordinates is not None
        else output.parent
        / f"rg_only_embedding_coordinates_k{reference.EXPECTED_K}.csv"
    )
    output_paths = [
        *(path for name, path in scatter_paths.items() if name != "json"),
        *(path for name, path in heatmap_paths.items() if name != "json"),
        metadata_path,
        coordinates_path,
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing outputs; use --overwrite: "
            + ", ".join(map(str, existing))
        )

    coordinates, feature_groups, feature_columns, crystallinity_info = (
        compute_coordinates(data_path, reference.EXPECTED_K)
    )
    oriented, orientations = reference.orient_coordinates(coordinates)

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    coordinates_path.parent.mkdir(parents=True, exist_ok=True)
    coordinates.to_csv(coordinates_path, index=False)

    lambda_limits = (analysis.STATE_LAMBDA_MIN, analysis.STATE_LAMBDA_MAX)
    scatter_figure, scatter_details = build_scatter_figure(oriented)
    save_figure(scatter_figure, scatter_paths)
    heatmap_figure, heatmap_details = build_heatmap_figure(oriented, lambda_limits)
    save_figure(heatmap_figure, heatmap_paths)

    sidecar = {
        "input_data_file": str(data_path),
        "feature_set": FEATURE_SET,
        "selected_feature_groups": FEATURE_GROUPS,
        "selected_feature_columns": feature_columns[FEATURE_SET],
        "crystallinity_mode": "none",
        "crystallinity_features": crystallinity_info,
        "k": reference.EXPECTED_K,
        "random_seed": reference.EXPECTED_SEED,
        "coordinate_definition": (
            "First non-trivial coordinates of the detailed graph-Laplacian "
            "spectral embedding."
        ),
        "coordinate_orientation": orientations,
        "coordinates_file": str(coordinates_path),
        "analysis_style": {
            "lambda_gamma": analysis.LAMBDA_COLOR_GAMMA,
            "lambda_limits": [
                analysis.LAMBDA_COLOR_VMIN,
                analysis.LAMBDA_COLOR_VMAX,
            ],
            "scatter_colormap": "cmr.lilac",
            "spectral_colormap": "cmr.pride",
            "missing_state_color": analysis.MISSING_CELL_COLOR,
            "marker_size": analysis.EMBEDDING_MARKER_SIZE,
            "marker_opacity": analysis.EMBEDDING_MARKER_OPACITY,
        },
        "figures": {
            "scatters": scatter_details,
            "heatmaps": heatmap_details,
        },
        "output_files": {
            "scatters": {
                name: str(path.resolve())
                for name, path in scatter_paths.items()
                if name != "json"
            },
            "heatmaps": {
                name: str(path.resolve())
                for name, path in heatmap_paths.items()
                if name != "json"
            },
        },
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(sidecar, handle, indent=2, default=analysis.json_default)

    print("Created:")
    for path in output_paths:
        print(path)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
