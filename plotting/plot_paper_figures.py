#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys, subprocess, colorsys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cmasher as cmr
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# Notebook-matched style
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "normal",
    }
)

REP_ORDER = [
    "orientation__gofr",
    "orientation__Rg",
    "gofr",
    "orientation__gofr__crystallinity_coarse_histogram_features",
    "orientation__Rg__gofr__crystallinity_coarse_histogram_features",
    "global__orientation__gofr__crystallinity_coarse_histogram_features",
    "full_reference",
]
LABELS = {
    "orientation__gofr": "O+g",
    "orientation__Rg": "O+R",
    "gofr": "g(r)",
    "orientation__gofr__crystallinity_coarse_histogram_features": "O+g+C",
    "orientation__Rg__gofr__crystallinity_coarse_histogram_features": "O+R+g+C",
    "global__orientation__gofr__crystallinity_coarse_histogram_features": "G+O+g+C",
    "full_reference": "full reference",
}
LONG_LABELS = {
    "orientation__gofr": "orientation + g(r)",
    "orientation__Rg": "orientation + Rg",
    "gofr": "g(r)",
    "orientation__gofr__crystallinity_coarse_histogram_features": "orientation + g(r) + crystallinity",
    "orientation__Rg__gofr__crystallinity_coarse_histogram_features": "orientation + Rg + g(r) + crystallinity",
    "global__orientation__gofr__crystallinity_coarse_histogram_features": "global + orientation + g(r) + crystallinity",
    "full_reference": "full reference",
}
STYLES = {
    "orientation__gofr": {
        "color": "#2B6CB0",
        "lw": 1.8,
        "ls": "-",
        "marker": "o",
        "ms": 3.5,
    },
    "orientation__Rg": {
        "color": "#7B2CBF",
        "lw": 1.8,
        "ls": "-",
        "marker": "s",
        "ms": 3.5,
    },
    "gofr": {"color": "#D1495B", "lw": 1.8, "ls": "-", "marker": "D", "ms": 3.2},
    "orientation__gofr__crystallinity_coarse_histogram_features": {
        "color": "#008F7A",
        "lw": 2.2,
        "ls": "-",
        "marker": "o",
        "ms": 4.2,
    },
    "orientation__Rg__gofr__crystallinity_coarse_histogram_features": {
        "color": "#B7791F",
        "lw": 2.2,
        "ls": "-",
        "marker": "s",
        "ms": 4.2,
    },
    "global__orientation__gofr__crystallinity_coarse_histogram_features": {
        "color": "#C2410C",
        "lw": 1.8,
        "ls": "--",
        "marker": "^",
        "ms": 4.2,
    },
    "full_reference": {
        "color": "#4B5563",
        "lw": 1.2,
        "ls": "-",
        "marker": "o",
        "ms": 3.0,
        "alpha": 0.7,
    },
}
BAR_COLORS = {
    "orientation__gofr": "#2B6CB0",
    "orientation__Rg": "#7B2CBF",
    "gofr": "#D1495B",
    "orientation__gofr__crystallinity_coarse_histogram_features": "#008F7A",
    "orientation__Rg__gofr__crystallinity_coarse_histogram_features": "#B7791F",
    "global__orientation__gofr__crystallinity_coarse_histogram_features": "#C2410C",
    "full_reference": "#4B5563",
}
PSI_LABELS = {"psi_1": r"$\psi_1$", "psi_2": r"$\psi_2$", "psi_3": r"$\psi_3$"}


def load_cfg(path):
    try:
        import yaml

        return yaml.safe_load(open(path))
    except Exception:
        import ast

        data = {}
        stack = [(0, data)]
        for raw in Path(path).read_text().splitlines():
            line = raw.rstrip()
            if not line or line.lstrip().startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            while stack and indent < stack[-1][0]:
                stack.pop()
            cur = stack[-1][1]
            if val == "":
                cur[key] = {}
                stack.append((indent + 2, cur[key]))
            else:
                try:
                    cur[key] = ast.literal_eval(val)
                except Exception:
                    cur[key] = val
        return data


ROOT = Path(__file__).resolve().parents[1]


def ensure(p):
    Path(p).mkdir(parents=True, exist_ok=True)
    return Path(p)


def savefig(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def plot_main_figure(cfg):
    out = ensure(ROOT / cfg["outputs"]["figures_dir"])
    std_root = ROOT / cfg["outputs"]["analysis_dir"] / "standard_k50_cryst_none"
    std_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "analysis/ML_diffusion_map_testing.py",
        "--k",
        str(cfg["k_main"]),
        "--data-path",
        cfg["inputs"]["crystallinity_pickle"],
        "--crystallinity-mode",
        "none",
        "--study",
        "standard",
        "--output-root",
        str(std_root),
    ]
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    cmd = [
        sys.executable,
        "analysis/make_main_figure_3components.py",
        "--results-dir",
        str(std_root),
        "--output",
        str(out / "Figure4-spectral-embedding"),
        "--panel-a-svg",
        str(ROOT / cfg["inputs"]["panel_a_svg"]),
        "--topology-data-path",
        str(ROOT / cfg["inputs"]["topology_pickle"]),
        "--k",
        str(cfg["k_main"]),
        "--seed",
        str(cfg["seed"]),
        "--overwrite",
    ]
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def plot_rg(cfg):
    out = ensure(ROOT / cfg["outputs"]["figures_dir"])
    cmd = [
        sys.executable,
        "analysis/make_rg_only_spectral.py",
        "--data-path",
        cfg["inputs"]["crystallinity_pickle"],
        "--output",
        str(out / "SI-rg_only_spectral"),
        "--overwrite",
    ]
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def plot_connectivity_diagram(cfg):
    sys.path.insert(0, str(ROOT / "analysis"))
    from topology_state_map import (
        build_topology_state_map,
        TOPOLOGY_LABELS,
        TOPOLOGY_COLORS,
        TOPOLOGY_CATEGORIES,
    )

    topo_path = ROOT / cfg["inputs"]["topology_pickle"]
    df = pd.read_pickle(topo_path).fillna(0)
    lambdas = np.sort(df["lambda"].unique())
    shifts = np.sort(df["shift"].unique())
    state = build_topology_state_map(topo_path, lambdas, shifts)
    out = ensure(ROOT / cfg["outputs"]["figures_dir"])
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.imshow(state.rgba, origin="lower", aspect="auto")
    ax.set(
        title="Observed topology state diagram",
        xlabel="shift",
        ylabel="lambda",
        xticks=np.arange(len(shifts)),
        xticklabels=[f"{value:g}" for value in shifts],
        yticks=np.arange(len(lambdas)),
        yticklabels=[f"{value:g}" for value in lambdas],
    )
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    from matplotlib.patches import Patch

    legend = [
        Patch(facecolor=TOPOLOGY_COLORS[name], label=TOPOLOGY_LABELS[name])
        for name in TOPOLOGY_CATEGORIES
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.28, 1), frameon=False)
    fig.subplots_adjust(right=0.72)
    savefig(fig, out, "connectivity_state_diagram")


def plot_topology_recovery_bar(cfg):
    sweep = (
        ROOT
        / cfg["outputs"]["sweep_dir"]
        / "k_sweep_7reps"
        / "data"
        / "k_sweep_summary.csv"
    )
    if not sweep.exists():
        print("skip topology recovery bar: missing", sweep)
        return
    recovery = pd.read_csv(sweep)
    comparison = recovery.loc[
        (recovery["model"] == "knn") & (recovery["k_graph"] == int(cfg["k_main"]))
    ].copy()
    comparison = comparison.set_index("feature_set").loc[REP_ORDER].reset_index()
    out = ensure(ROOT / cfg["outputs"]["figures_dir"])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(
        comparison["label"],
        comparison["mean_composition_error"],
        color=[BAR_COLORS[name] for name in comparison["feature_set"]],
    )
    ax.invert_yaxis()
    ax.set(
        xlabel="Mean out-of-fold topology-composition error",
        title=f"Topology recovery at k = {cfg['k_main']}",
    )
    for bar, value in zip(bars, comparison["mean_composition_error"]):
        ax.text(
            value + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
        )
    ax.set_xlim(0, comparison["mean_composition_error"].max() * 1.2)
    savefig(fig, out, "topology_recovery_k50_bar")


def plot_eigenvalues(cfg):
    p = (
        ROOT
        / cfg["outputs"]["sweep_dir"]
        / "k_sweep_7reps"
        / "data"
        / "k_sweep_eigenvalues.csv"
    )
    if not p.exists():
        print("skip eigenvalues: missing", p)
        return
    eigenvalues = pd.read_csv(p)
    spectrum_k_values = cfg["k_sweep"].get(
        "eigenvalue_k_values", [5, 10, 20, 32, 50, 200]
    )
    out = ensure(ROOT / cfg["outputs"]["figures_dir"])
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharey=True)
    for ax, k_value in zip(axes.ravel(), spectrum_k_values):
        for feature_set in REP_ORDER:
            data = eigenvalues.loc[
                (eigenvalues["feature_set"] == feature_set)
                & (eigenvalues["k_graph"] == k_value)
                & (eigenvalues["eigenvalue_index"] < 12)
            ]
            ax.plot(
                data["eigenvalue_index"],
                data["eigenvalue"],
                label=LABELS[feature_set],
                **STYLES[feature_set],
            )
        ax.set(title=f"k = {k_value}", xlabel="ordered eigenvalue index")
        ax.set_yscale("symlog", linthresh=1e-10)
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("normalized-Laplacian eigenvalue")
    axes[1, 0].set_ylabel("normalized-Laplacian eigenvalue")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=4,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.suptitle("Eigenvalue diagnosis across neighbourhood sizes", y=1.02)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    savefig(fig, out, "SI-eigenvalue_diagnosis")


def plot_stability(cfg):
    sweep = (
        ROOT
        / cfg["outputs"]["sweep_dir"]
        / "k_sweep_7reps"
        / "data"
        / "k_sweep_summary.csv"
    )
    if not sweep.exists():
        print("skip stability: missing", sweep)
        return
    stability_knn = pd.read_csv(sweep)
    stability_knn = stability_knn.loc[stability_knn["model"] == "knn"].copy()
    out = ensure(ROOT / cfg["outputs"]["figures_dir"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for feature_set in REP_ORDER:
        data = stability_knn.loc[
            stability_knn["feature_set"] == feature_set
        ].sort_values("k_graph")
        style = STYLES[feature_set]
        label = LABELS[feature_set]
        axes[0].plot(data["k_graph"], data["fraction_in_largest"], label=label, **style)
        axes[1].plot(
            data["k_graph"], data["mean_composition_error"], label=label, **style
        )
        fragmented = data.loc[data["n_components"] > 1]
        axes[1].scatter(
            fragmented["k_graph"],
            fragmented["mean_composition_error"],
            s=26,
            facecolors="white",
            edgecolors=style["color"],
            linewidths=1.1,
            zorder=5,
        )
    axes[0].axhline(0.99, color="#666666", ls="--", lw=1, label="99% threshold")
    for axis in axes:
        axis.axvline(32, color="#333333", ls=":", lw=1.5)
        axis.axvline(50, color="#333333", ls="--", lw=1.2)
        axis.set_xlabel("k")
        axis.set_xlim(0, 210)
        axis.grid(alpha=0.25)
    axes[0].set(
        title="Graph connectivity",
        ylabel="Fraction in largest component",
        ylim=(0.88, 1.01),
    )
    axes[1].set_yscale("log")
    axes[1].set(
        title="Topology recovery error", ylabel="Mean OOF topology-composition error"
    )
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Neighbourhood-size stability across tested representations", y=1.02)
    fig.tight_layout(rect=(0, 0.12, 1, 0.96))
    savefig(fig, out, "SI-neighborhood_stability_k50")


def plot_heatmap_7reps(cfg):
    p = (
        ROOT
        / cfg["outputs"]["sweep_dir"]
        / "k_sweep_7reps"
        / "data"
        / "k_sweep_state_coordinates_k50.csv"
    )
    if not p.exists():
        print("skip heatmap: missing", p)
        return
    state_coordinates_k50 = pd.read_csv(p)
    lambdas = sorted(state_coordinates_k50["lambda"].unique())
    shifts = sorted(state_coordinates_k50["shift"].unique())
    out = ensure(ROOT / cfg["outputs"]["figures_dir"])

    def k50_coordinate_grid(frame, column):
        return (
            frame.pivot(index="lambda", columns="shift", values=column)
            .reindex(index=lambdas, columns=shifts)
            .to_numpy(dtype=float)
        )

    fig, axes = plt.subplots(
        len(REP_ORDER), 3, figsize=(15, 18), sharex=True, sharey=True
    )
    row_images = []
    cmap = cmr.pride
    for row, feature_set in enumerate(REP_ORDER):
        data = state_coordinates_k50.loc[
            state_coordinates_k50["feature_set"] == feature_set
        ]
        limit = np.quantile(np.abs(data[["psi_1", "psi_2", "psi_3"]].to_numpy()), 0.99)
        for column, coordinate in enumerate(["psi_1", "psi_2", "psi_3"]):
            image = axes[row, column].imshow(
                k50_coordinate_grid(data, coordinate),
                origin="lower",
                aspect="auto",
                cmap=cmap,
                vmin=-limit,
                vmax=limit,
            )
            if row == 0:
                axes[row, column].set_title(PSI_LABELS[coordinate])
            if column == 0:
                axes[row, column].set_ylabel(f"{LABELS[feature_set]}\nlambda")
            if row == len(REP_ORDER) - 1:
                axes[row, column].set_xlabel("shift")
            axes[row, column].set_xticks(np.arange(len(shifts)))
            axes[row, column].set_xticklabels(
                [f"{value:g}" for value in shifts], rotation=90, fontsize=6
            )
            axes[row, column].set_yticks(np.arange(len(lambdas)))
            axes[row, column].set_yticklabels(
                [f"{value:g}" for value in lambdas], fontsize=6
            )
        row_images.append(image)
    fig.suptitle("State-averaged spectral coordinates at k = 50", y=1.005)
    fig.tight_layout(rect=(0, 0, 0.86, 0.985))
    for row, image in enumerate(row_images):
        position = axes[row, 2].get_position()
        color_axis = fig.add_axes([0.885, position.y0, 0.012, position.height])
        fig.colorbar(image, cax=color_axis, label="coordinate value")
    savefig(fig, out, "SI-spectral_heatmap_k50")


def plot_topology_prediction_maps(cfg):
    p = (
        ROOT
        / cfg["outputs"]["sweep_dir"]
        / "k_sweep_7reps"
        / "data"
        / "k_sweep_predictions.csv"
    )
    if not p.exists():
        print("skip prediction maps: missing", p)
        return
    predictions = pd.read_csv(p)
    best = predictions.loc[
        (predictions["feature_set"] == "orientation__gofr")
        & (predictions["model"] == "knn")
        & (predictions["k_graph"] == int(cfg["k_main"]))
    ].copy()
    if best.empty:
        print("skip prediction maps: no matching rows")
        return
    lambdas = np.sort(best["lambda"].unique())
    shifts = np.sort(best["shift"].unique())
    categories = ["chain", "liquid", "complex_network", "ring", "strongly_clustered"]
    cat_labels = {
        "chain": "chains",
        "liquid": "liquids",
        "complex_network": "networks",
        "ring": "rings",
        "strongly_clustered": "clusters",
    }
    # use topology colors from module if available
    try:
        sys.path.insert(0, str(ROOT / "analysis"))
        from topology_state_map import TOPOLOGY_COLORS

        cat_colors = [TOPOLOGY_COLORS[c] for c in categories]
    except Exception:
        cat_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    def state_grid(frame, column):
        return (
            frame.pivot(index="lambda", columns="shift", values=column)
            .reindex(index=lambdas, columns=shifts)
            .to_numpy(dtype=float)
        )

    out = ensure(ROOT / cfg["outputs"]["figures_dir"])
    fig, axes = plt.subplots(
        2, len(categories), figsize=(18, 6), sharex=True, sharey=True
    )
    for column, (category, category_label, color) in enumerate(
        zip(categories, [cat_labels[c] for c in categories], cat_colors)
    ):
        for row, prefix in enumerate(["observed_", "predicted_"]):
            image = axes[row, column].imshow(
                state_grid(best, prefix + category),
                origin="lower",
                aspect="auto",
                cmap=LinearSegmentedColormap.from_list(category, ["#FFFFFF", color]),
                vmin=0,
                vmax=1,
            )
            axes[row, column].set_title(category_label)
            axes[row, column].set_xticks(np.arange(len(shifts)))
            axes[row, column].set_xticklabels(
                [f"{value:g}" for value in shifts], rotation=90, fontsize=6
            )
            axes[row, column].set_yticks(np.arange(len(lambdas)))
            axes[row, column].set_yticklabels(
                [f"{value:g}" for value in lambdas], fontsize=6
            )
            if column == 0:
                axes[row, column].set_ylabel("lambda")
            if row == 1:
                axes[row, column].set_xlabel("shift")
            fig.colorbar(image, ax=axes[row, column], fraction=0.046, pad=0.04)
    axes[0, 0].text(
        -0.34,
        0.5,
        "observed",
        rotation=90,
        transform=axes[0, 0].transAxes,
        va="center",
        ha="center",
        weight="normal",
    )
    axes[1, 0].text(
        -0.34,
        0.5,
        "5-NN prediction",
        rotation=90,
        transform=axes[1, 0].transAxes,
        va="center",
        ha="center",
        weight="normal",
    )
    fig.suptitle(
        f"Observed and out-of-fold predicted topology compositions: orientation + g(r), k = {int(cfg['k_main'])}",
        y=1.02,
    )
    plt.tight_layout()
    savefig(fig, out, "SI-topology_prediction_maps_k50")

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    image = ax.imshow(
        state_grid(best, "composition_error"),
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=1,
    )
    ax.set(
        title=f"Out-of-fold topology-composition error: orientation + g(r), k = {int(cfg['k_main'])}",
        xlabel="shift",
        ylabel="lambda",
        xticks=np.arange(len(shifts)),
        xticklabels=[f"{value:g}" for value in shifts],
        yticks=np.arange(len(lambdas)),
        yticklabels=[f"{value:g}" for value in lambdas],
    )
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(image, ax=ax, label="composition error")
    plt.tight_layout()
    savefig(fig, out, "SI-topology_prediction_error_k50")


def _find_peaks_fallback(y, min_height=None):
    y = np.asarray(y, dtype=float)
    idx = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    if min_height is not None:
        idx = idx[y[idx] >= min_height]
    return idx


def add_orientation_peaks(
    df,
    shift_col="shift",
    lambda_col="lambda",
    prominence=0.02,
    min_height=None,
    max_peaks_to_show=8,
    merge_60_120=True,
    merge_tol_rad=0.12,
):
    out = df.copy()
    non_hist = {shift_col, lambda_col}
    hist_cols = [c for c in out.columns if c not in non_hist]
    angles = np.array([float(c) for c in hist_cols], dtype=float)
    order = np.argsort(angles)
    angles = angles[order]
    hist_cols = [hist_cols[i] for i in order]
    H = out[hist_cols].to_numpy(dtype=float)
    try:
        from scipy.signal import find_peaks

        use_scipy = True
    except Exception:
        use_scipy = False
    th60 = np.pi / 3
    th120 = 2 * np.pi / 3

    def merge_peaks(p_theta, p_height):
        if not merge_60_120:
            return p_theta, p_height
        p_theta = np.asarray(p_theta, float)
        p_height = np.asarray(p_height, float)
        mask60 = np.abs(p_theta - th60) <= merge_tol_rad
        mask120 = np.abs(p_theta - th120) <= merge_tol_rad
        mask_merge = mask60 | mask120
        if not np.any(mask_merge):
            return p_theta.tolist(), p_height.tolist()
        merged_h = float(np.sum(p_height[mask_merge]))
        keep_theta = p_theta[~mask_merge].tolist()
        keep_h = p_height[~mask_merge].tolist()
        keep_theta.append(float(th60))
        keep_h.append(merged_h)
        return keep_theta, keep_h

    (
        peaks_theta_all,
        peaks_height_all,
        dom_theta,
        dom_height,
        sec_theta,
        sec_height,
        hover_text,
    ) = [], [], [], [], [], [], []
    for row_y in H:
        y = np.asarray(row_y, dtype=float)
        peaks = (
            find_peaks(y, prominence=prominence, height=min_height)[0]
            if use_scipy
            else _find_peaks_fallback(y, min_height=min_height)
        )
        if len(peaks) == 0:
            peaks_theta_all.append([])
            peaks_height_all.append([])
            dom_theta.append(np.nan)
            dom_height.append(np.nan)
            sec_theta.append(np.nan)
            sec_height.append(np.nan)
            hover_text.append("No peaks found")
            continue
        p_theta, p_height = merge_peaks(angles[peaks].tolist(), y[peaks].tolist())
        pairs = sorted(zip(p_theta, p_height), key=lambda t: t[1], reverse=True)
        d_theta, d_height = pairs[0]
        s_theta, s_height = pairs[1] if len(pairs) > 1 else (np.nan, np.nan)
        peaks_sorted = pairs[:max_peaks_to_show]
        ht_lines = [
            f"dominant θ={d_theta:.3f}, h={d_height:.4g}",
            (
                f"2nd θ={s_theta:.3f}, h={s_height:.4g}"
                if np.isfinite(s_theta)
                else "2nd: (none)"
            ),
            "all peaks:",
        ]
        ht_lines += [f"  θ={t:.3f}, h={h:.4g}" for t, h in peaks_sorted]
        if len(pairs) > max_peaks_to_show:
            ht_lines.append(f"  … (+{len(pairs) - max_peaks_to_show} more)")
        peaks_theta_all.append([float(t) for t, _ in pairs])
        peaks_height_all.append([float(h) for _, h in pairs])
        dom_theta.append(float(d_theta))
        dom_height.append(float(d_height))
        sec_theta.append(float(s_theta) if np.isfinite(s_theta) else np.nan)
        sec_height.append(float(s_height) if np.isfinite(s_height) else np.nan)
        hover_text.append("<br>".join(ht_lines))
    out["peaks_theta"] = peaks_theta_all
    out["peaks_height"] = peaks_height_all
    out["dom_theta"] = dom_theta
    out["dom_height"] = dom_height
    out["sec_theta"] = sec_theta
    out["sec_height"] = sec_height
    out["hover_text"] = hover_text
    return out


def cmasher_to_plotly_colorscale(cmap, n=256):
    xs = np.linspace(0, 1, n)
    colors = []
    for x in xs:
        r, g, b, a = cmap(x)
        colors.append(
            [float(x), f"rgba({int(r * 255)},{int(g * 255)},{int(b * 255)},{a:.3f})"]
        )
    return colors


def _build_triptych_inputs(cfg):
    """
    Match state_diagram.ipynb exactly:
    - df1 topology from per-cluster pickle
    - df2 orientation from order-parameter pickle (columns 9:33 after notebook drops), peaks via add_orientation_peaks
    - df3 p_q6 from orientation pickle (mean per state)
    - df4 p_q4 from separate q4 pickle (mean per state)
    """
    lambda_max = float(((cfg.get("state_diagram") or {}).get("lambda_max", 20)))
    inputs = cfg["inputs"]

    # df1 topology
    topo = pd.read_pickle(ROOT / inputs["topology_pickle"]).fillna(0)
    topo = topo.loc[topo["lambda"] <= lambda_max].copy()

    # df2 orientation (exact notebook column selection)
    orient_path = ROOT / inputs.get(
        "orientation_pickle", inputs["crystallinity_pickle"]
    )
    df_orientation = pd.read_pickle(orient_path)
    named_orientation = [f"orientation_{index:02d}" for index in range(24)]
    if all(column in df_orientation for column in named_orientation):
        required = {"file_id", "lambda", "shift", "p_q4", "p_q6", *named_orientation}
        missing = required.difference(df_orientation.columns)
        if missing:
            raise ValueError(f"Frame-level triptych data is missing columns: {sorted(missing)}")
        frame_data = df_orientation.loc[df_orientation["lambda"] <= lambda_max].copy()
        if "timestep" in frame_data and frame_data.duplicated(["file_id", "timestep"]).any():
            raise ValueError("Triptych input has duplicate run/timestep pairs.")
        per_run = frame_data.groupby(["lambda", "shift", "file_id"], as_index=False)[[*named_orientation, "p_q4", "p_q6"]].mean()
        per_state = per_run.groupby(["shift", "lambda"], as_index=False)[named_orientation].sum()
        centers = (np.arange(24) + 0.5) * np.pi / 24
        per_state = per_state.rename(columns=dict(zip(named_orientation, centers)))
        per_state[0.0] = 0.0
        per_state[np.pi] = 0.0
        df2 = add_orientation_peaks(per_state, prominence=0.02, min_height=0.2, merge_60_120=True, merge_tol_rad=0.12)
        return topo, df2, per_run[["shift", "lambda", "p_q6"]], per_run[["shift", "lambda", "p_q4"]], lambda_max
    for c in df_orientation.columns:
        if df_orientation[c].dtype == object:
            df_orientation[c] = pd.to_numeric(df_orientation[c], errors="coerce")
    df_orientation = df_orientation.fillna(0)
    df_orientation = df_orientation.drop(
        columns=[
            "std_bonds_1_8",
            "std_bonds_1_5",
            "std_size",
            "std_radius_of_gyration",
            "std_second_neighbours",
            "mean_Psi_6",
            "mean_Psi_4",
            "mean_q4",
            "mean_q6",
            "p_q6",
            "p_q4",
        ],
        errors="ignore",
    )
    df_orientation = df_orientation.loc[:, (df_orientation != 0).any(axis=0)].copy()
    start, end = 33, 62
    if len(df_orientation.columns) > end:
        df_orientation = df_orientation.drop(df_orientation.columns[start:end], axis=1)
    dg_orientation = df_orientation[["lambda", "shift"]].copy()
    dg_orientation[0] = 0
    orientation_columns = df_orientation.columns[9:33]
    dg_orientation[orientation_columns] = df_orientation[orientation_columns]
    dg_orientation[3.14] = 0
    dh = dg_orientation.groupby(["shift", "lambda"]).sum().reset_index()
    df_cut = dh.loc[dh["lambda"] <= lambda_max].copy()
    df2 = add_orientation_peaks(
        df_cut, prominence=0.02, min_height=0.2, merge_60_120=True, merge_tol_rad=0.12
    )

    # df3 q6 (from orientation pickle, same as notebook)
    o_full = pd.read_pickle(orient_path)[["shift", "lambda", "p_q6"]]
    for c in o_full.columns:
        o_full[c] = pd.to_numeric(o_full[c], errors="coerce")
    o_full = o_full.fillna(0)
    df3 = o_full.loc[o_full["lambda"] <= lambda_max, ["shift", "lambda", "p_q6"]].copy()

    # df4 q4 (separate pickle, as notebook)
    q4_path = ROOT / inputs.get("q4_pickle", inputs["crystallinity_pickle"])
    q4_full = pd.read_pickle(q4_path)[["shift", "lambda", "p_q4"]]
    for c in q4_full.columns:
        q4_full[c] = pd.to_numeric(q4_full[c], errors="coerce")
    q4_full = q4_full.fillna(0)
    df4 = q4_full.loc[
        q4_full["lambda"] <= lambda_max, ["shift", "lambda", "p_q4"]
    ].copy()

    return topo, df2, df3, df4, lambda_max


def plot_state_diagram_triptych(cfg):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df1, df2, df3, df4, LAMBDA_MAX = _build_triptych_inputs(cfg)
    TICK_FONT = 16
    TITLE_FONT = 18
    STRUCTS = ["chain", "liquid", "complex_network", "ring", "strongly_clustered"]
    BEND = 0.35
    BASE_HEX = {
        "chain": "#000000",
        "liquid": "#86878A",
        "complex_network": "#1CA879",
        "ring": "#591FDF",
        "strongly_clustered": "#EEBF25",
    }
    STRUCT_LABELS = {
        "chain": "chain",
        "liquid": "liquid",
        "complex_network": "complex network",
        "ring": "ring",
        "strongly_clustered": "strongly clustered",
    }

    def hex_to_rgb255(hex_color):
        h = hex_color.lstrip("#")[:6]
        return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=float)

    BASE = {name: hex_to_rgb255(color) for name, color in BASE_HEX.items()}

    def rgb_str(rgb):
        rgb = np.clip(np.round(rgb), 0, 255).astype(int)
        return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"

    def pair_key(a, b):
        return "|".join(sorted([a, b]))

    def pair_mid_color(a, b):
        key = pair_key(a, b).encode("utf-8")
        hue = (int(hashlib.md5(key).hexdigest()[:8], 16) % 360) / 360.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.97)
        return np.array([r, g, b]) * 255.0

    def bent_mix(Ca, Cb, midpoint, t, bend=BEND):
        straight_midpoint = 0.5 * (Ca + Cb)
        control_point = (1 - bend) * straight_midpoint + bend * midpoint
        return (1 - t) ** 2 * Ca + 2 * (1 - t) * t * control_point + t**2 * Cb

    def make_topological_traces(df1, shift_col="shift", lambda_col="lambda"):
        df_filt = df1.loc[df1[lambda_col] <= LAMBDA_MAX].copy()
        sys.path.insert(0, str(ROOT / "analysis"))
        from topology_state_map import replica_weighted_cluster_sizes
        df_filt["_weighted_size"] = replica_weighted_cluster_sizes(df_filt)
        counts = (
            df_filt.groupby([lambda_col, shift_col, "structure_type"])["_weighted_size"]
            .sum()
            .unstack("structure_type", fill_value=0)
        )
        for structure in STRUCTS:
            if structure not in counts.columns:
                counts[structure] = 0
        counts = counts[STRUCTS]
        totals = counts.sum(axis=1)
        percentages = counts.div(totals, axis=0).fillna(0.0)
        P = percentages.to_numpy()
        top2_idx = np.argsort(-P, axis=1)[:, :2]
        top2_values = np.take_along_axis(P, top2_idx, axis=1)
        structure_array = np.array(STRUCTS, dtype=object)
        s1 = structure_array[top2_idx[:, 0]]
        s2 = structure_array[top2_idx[:, 1]]
        p1 = top2_values[:, 0]
        p2 = top2_values[:, 1]
        top2_mass = np.maximum(p1 + p2, 1e-12)
        top2 = pd.DataFrame(
            {
                lambda_col: percentages.index.get_level_values(lambda_col),
                shift_col: percentages.index.get_level_values(shift_col),
                "s1": s1,
                "s2": s2,
                "p1": p1,
                "p2": p2,
                "top2_mass": top2_mass,
                "total_cluster_size": totals.to_numpy(),
            }
        ).reset_index(drop=True)
        lambda_values = np.sort(top2[lambda_col].unique())
        shift_values = np.sort(top2[shift_col].unique())
        height_n = len(lambda_values)
        width_n = len(shift_values)

        def pivot_grid(value_column):
            return (
                top2.pivot(index=lambda_col, columns=shift_col, values=value_column)
                .reindex(index=lambda_values, columns=shift_values)
                .to_numpy()
            )

        s1_grid = pivot_grid("s1")
        s2_grid = pivot_grid("s2")
        p1_grid = pivot_grid("p1")
        p2_grid = pivot_grid("p2")
        mass_grid = pivot_grid("top2_mass")
        total_grid = pivot_grid("total_cluster_size")
        t_grid = np.divide(
            p2_grid,
            mass_grid,
            out=np.zeros_like(p2_grid, dtype=float),
            where=mass_grid != 0,
        )
        color_grid = np.empty((height_n, width_n), dtype=object)
        for i in range(height_n):
            for j in range(width_n):
                a = s1_grid[i, j]
                b = s2_grid[i, j]
                if not isinstance(a, str) or not isinstance(b, str):
                    color_grid[i, j] = "rgb(255,255,255)"
                    continue
                rgb = bent_mix(
                    BASE[a],
                    BASE[b],
                    pair_mid_color(a, b),
                    float(t_grid[i, j]),
                    bend=BEND,
                )
                color_grid[i, j] = rgb_str(rgb)
        n_cells = height_n * width_n
        ids = np.arange(n_cells).reshape(height_n, width_n)
        denominator = n_cells - 1 if n_cells > 1 else 1
        z = ids / denominator
        colorscale = []
        flat_colors = color_grid.reshape(-1)
        for k in range(n_cells):
            v0 = k / denominator
            v1 = (k + 1) / denominator if (n_cells > 1 and k < n_cells - 1) else 1.0
            color = flat_colors[k]
            colorscale.append((v0, color))
            colorscale.append((v1, color))
        customdata = np.stack(
            [
                s1_grid.astype(object),
                s2_grid.astype(object),
                p1_grid,
                p2_grid,
                mass_grid,
                total_grid,
            ],
            axis=-1,
        )
        topology_heatmap = go.Heatmap(
            x=shift_values,
            y=lambda_values,
            z=z,
            zmin=0,
            zmax=1,
            colorscale=colorscale,
            showscale=False,
            customdata=customdata,
            hovertemplate=(
                "shift=%{x}<br>λ=%{y}<br><b>top 2</b>: %{customdata[0]} (%{customdata[2]:.1%}) vs %{customdata[1]} (%{customdata[3]:.1%})<br>top-2 mass=%{customdata[4]:.1%}<extra></extra>"
            ),
            name="topology",
        )
        legend_traces = [
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    symbol="square",
                    size=12,
                    color=BASE_HEX[structure],
                    line=dict(
                        color="white" if structure == "chain" else BASE_HEX[structure],
                        width=0.5,
                    ),
                ),
                name=STRUCT_LABELS[structure],
                hoverinfo="skip",
                showlegend=True,
            )
            for structure in STRUCTS
        ]
        return topology_heatmap, legend_traces

    def make_orientation_trace(
        df2,
        shift_col="shift",
        lambda_col="lambda",
        z_col="dom_theta",
        hover_col="hover_text",
        cmap_name="cmr.swamp",
    ):
        d = df2.loc[df2[lambda_col] <= LAMBDA_MAX].copy()
        if "dom_height" in d.columns:
            d = d.sort_values("dom_height", ascending=False).drop_duplicates(
                [lambda_col, shift_col]
            )
        else:
            d = d.drop_duplicates([lambda_col, shift_col])
        shift_values = np.sort(d[shift_col].unique())
        lambda_values = np.sort(d[lambda_col].unique())
        z = np.full((len(lambda_values), len(shift_values)), np.nan, dtype=float)
        custom = np.empty((len(lambda_values), len(shift_values)), dtype=object)
        idx_x = {value: i for i, value in enumerate(shift_values)}
        idx_y = {value: i for i, value in enumerate(lambda_values)}
        for _, row in d.iterrows():
            i = idx_y[row[lambda_col]]
            j = idx_x[row[shift_col]]
            z[i, j] = float(row[z_col])
            custom[i, j] = row.get(hover_col, "")
        cmap = cmr.get_sub_cmap(
            getattr(cmr, cmap_name.replace("cmr.", ""), cmap_name), 0.05, 0.95
        )
        colorscale = cmasher_to_plotly_colorscale(cmap, 256)
        return go.Heatmap(
            x=shift_values,
            y=lambda_values,
            z=z,
            zmin=0,
            zmax=np.pi,
            colorscale=colorscale,
            customdata=custom,
            hovertemplate=(
                "shift=%{x}<br>λ=%{y}<br>dominant θ=%{z:.4f}<br>%{customdata}<extra></extra>"
            ),
            colorbar=dict(
                tickvals=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi],
                ticktext=["0", "π/4", "π/2", "3π/4", "π"],
                thickness=18,
            ),
            name="orientation",
        )

    def make_scalar_mean_trace(
        df3,
        value_col,
        trace_name,
        shift_col="shift",
        lambda_col="lambda",
        cmap_name="cmr.cosmic",
        vmin=0.0,
        vmax=0.4,
        show_colorbar=True,
    ):
        d = df3.loc[df3[lambda_col] <= LAMBDA_MAX].copy()
        d = d.groupby([lambda_col, shift_col], as_index=False)[value_col].mean()
        shift_values = np.sort(d[shift_col].unique())
        lambda_values = np.sort(d[lambda_col].unique())
        z = np.full((len(lambda_values), len(shift_values)), np.nan, dtype=float)
        idx_x = {value: i for i, value in enumerate(shift_values)}
        idx_y = {value: i for i, value in enumerate(lambda_values)}
        for _, row in d.iterrows():
            z[idx_y[row[lambda_col]], idx_x[row[shift_col]]] = float(row[value_col])
        cmap = cmr.get_sub_cmap(
            getattr(cmr, cmap_name.replace("cmr.", ""), cmap_name), 0.05, 0.95
        )
        colorscale = cmasher_to_plotly_colorscale(cmap, 256)
        return go.Heatmap(
            name=trace_name,
            x=shift_values,
            y=lambda_values,
            z=z,
            zmin=vmin,
            zmax=vmax,
            colorscale=colorscale,
            showscale=show_colorbar,
            hovertemplate=(
                "shift=%{x}<br>λ=%{y}<br>" + f"{value_col}" + "=%{z:.4f}<extra></extra>"
            ),
            colorbar=dict(title="ordered fraction", thickness=18),
        )

    orientation_cmap = (cfg.get("state_diagram") or {}).get(
        "orientation_cmap", "cmr.swamp"
    )
    cryst_cmap = (cfg.get("state_diagram") or {}).get(
        "crystallinity_cmap", "cmr.cosmic"
    )
    cryst_vmin = float(
        ((cfg.get("state_diagram") or {}).get("crystallinity_vmin", 0.0))
    )
    cryst_vmax = float(
        ((cfg.get("state_diagram") or {}).get("crystallinity_vmax", 0.4))
    )
    width = int(((cfg.get("state_diagram") or {}).get("width", 1650)))
    height = int(((cfg.get("state_diagram") or {}).get("height", 480)))

    topology_heatmap, topology_legend = make_topological_traces(df1)
    orientation_heatmap = make_orientation_trace(df2, cmap_name=orientation_cmap)
    # 3-panel triptych (matches reference combined_state_diagram.pdf): connectivity + orientation + q6 crystallinity
    # (The notebook also has a 4-panel variant with q6 above q4; enable via state_diagram.include_q4: true)
    include_q4 = bool((cfg.get("state_diagram") or {}).get("include_q4", False))
    q6_heatmap = make_scalar_mean_trace(
        df3,
        value_col="p_q6",
        trace_name="q6 crystallinity",
        cmap_name=cryst_cmap,
        vmin=cryst_vmin,
        vmax=cryst_vmax,
        show_colorbar=True,
    )
    q4_heatmap = make_scalar_mean_trace(
        df4,
        value_col="p_q4",
        trace_name="q4 crystallinity",
        cmap_name=cryst_cmap,
        vmin=cryst_vmin,
        vmax=cryst_vmax,
        show_colorbar=False,
    )

    if include_q4:
        fig = make_subplots(
            rows=2,
            cols=3,
            specs=[[{"rowspan": 2}, {"rowspan": 2}, {}], [None, None, {}]],
            column_widths=[1.0, 1.0, 1.0],
            row_heights=[0.5, 0.5],
            horizontal_spacing=0.075,
            vertical_spacing=0.13,
            subplot_titles=(
                "Connectivity types (top-2 blended)",
                "Orientation (dominant neighbour dipole orientation θ)",
                "Crystallinity: q<sub>6</sub>-ordered fraction",
                "Crystallinity: q<sub>4</sub>-ordered fraction",
            ),
        )
        fig.add_trace(topology_heatmap, row=1, col=1)
        fig.add_trace(orientation_heatmap, row=1, col=2)
        fig.add_trace(q6_heatmap, row=1, col=3)
        fig.add_trace(q4_heatmap, row=2, col=3)
        for trace in topology_legend:
            fig.add_trace(trace, row=1, col=1)
        fig.update_xaxes(
            title_text="shift",
            tickfont=dict(size=TICK_FONT),
            title_font=dict(size=TITLE_FONT),
            row=1,
            col=1,
        )
        fig.update_xaxes(
            title_text="shift",
            tickfont=dict(size=TICK_FONT),
            title_font=dict(size=TITLE_FONT),
            row=1,
            col=2,
        )
        fig.update_yaxes(
            title_text="λ",
            tickfont=dict(size=TICK_FONT),
            title_font=dict(size=TITLE_FONT),
            row=1,
            col=1,
        )
        fig.update_yaxes(
            title_text="λ",
            tickfont=dict(size=TICK_FONT),
            title_font=dict(size=TITLE_FONT),
            row=1,
            col=2,
        )
        fig.update_xaxes(
            title_text="",
            showticklabels=True,
            tickfont=dict(size=TICK_FONT),
            row=1,
            col=3,
        )
        fig.update_yaxes(
            title_text="λ",
            tickfont=dict(size=TICK_FONT),
            title_font=dict(size=TITLE_FONT),
            row=1,
            col=3,
        )
        fig.update_xaxes(
            title_text="shift",
            tickfont=dict(size=TICK_FONT),
            title_font=dict(size=TITLE_FONT),
            row=2,
            col=3,
        )
        fig.update_yaxes(
            title_text="λ",
            tickfont=dict(size=TICK_FONT),
            title_font=dict(size=TITLE_FONT),
            row=2,
            col=3,
        )
        fig.update_annotations(font=dict(size=TITLE_FONT))
        x2_right = fig.layout.xaxis2.domain[1]
        x3_right = fig.layout.xaxis3.domain[1]
        fig.update_traces(
            selector=dict(type="heatmap", name="orientation"),
            colorbar=dict(
                x=x2_right,
                xanchor="left",
                y=0.5,
                yanchor="middle",
                len=0.90,
                thickness=18,
                tickvals=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi],
                ticktext=["0", "π/4", "π/2", "3π/4", "π"],
            ),
        )
        fig.update_traces(
            selector=dict(type="heatmap", name="q6 crystallinity"),
            colorbar=dict(
                title=dict(text="ordered fraction", side="right"),
                x=x3_right,
                xanchor="left",
                y=0.5,
                yanchor="middle",
                len=0.90,
                thickness=18,
                tickvals=np.linspace(cryst_vmin, cryst_vmax, 5),
            ),
        )
        fig.update_layout(
            template="plotly_white",
            width=width,
            height=height,
            margin=dict(l=70, r=70, t=50, b=50),
            legend=dict(
                title=dict(text="Connectivity", font=dict(color="white", size=16)),
                yanchor="top",
                y=0.95,
                xanchor="left",
                x=0.005,
                font=dict(size=15, color="white"),
                bgcolor="#101820",
                bordercolor="#101820",
                borderwidth=0,
                tracegroupgap=2,
            ),
        )
    else:
        fig = make_subplots(
            rows=1,
            cols=3,
            column_widths=[1.0, 1.0, 1.0],
            horizontal_spacing=0.08,
            subplot_titles=(
                "Connectivity types (top-2 blended)",
                "Orientation (dominant neighbour dipole orientation θ)",
                "Crystallinity (mean fraction of particles in q6 clusters)",
            ),
        )
        fig.add_trace(topology_heatmap, row=1, col=1)
        fig.add_trace(orientation_heatmap, row=1, col=2)
        fig.add_trace(q6_heatmap, row=1, col=3)
        for trace in topology_legend:
            fig.add_trace(trace, row=1, col=1)
        for col in (1, 2, 3):
            fig.update_xaxes(
                title_text="shift",
                tickfont=dict(size=TICK_FONT),
                title_font=dict(size=TITLE_FONT),
                row=1,
                col=col,
            )
            fig.update_yaxes(
                title_text="λ",
                tickfont=dict(size=TICK_FONT),
                title_font=dict(size=TITLE_FONT),
                row=1,
                col=col,
            )
        fig.update_annotations(font=dict(size=TITLE_FONT))
        x2_right = fig.layout.xaxis2.domain[1]
        x3_right = fig.layout.xaxis3.domain[1]
        fig.update_traces(
            selector=dict(type="heatmap", name="orientation"),
            colorbar=dict(
                x=x2_right,
                xanchor="left",
                y=0.5,
                yanchor="middle",
                len=0.90,
                thickness=18,
                tickvals=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi],
                ticktext=["0", "π/4", "π/2", "3π/4", "π"],
            ),
        )
        fig.update_traces(
            selector=dict(type="heatmap", name="q6 crystallinity"),
            colorbar=dict(
                title=dict(text="ordered fraction", side="right"),
                x=x3_right,
                xanchor="left",
                y=0.5,
                yanchor="middle",
                len=0.90,
                thickness=18,
                tickvals=np.linspace(cryst_vmin, cryst_vmax, 5),
            ),
        )
        fig.update_layout(
            template="plotly_white",
            width=width,
            height=height,
            margin=dict(l=70, r=90, t=50, b=50),
            legend=dict(
                title=dict(text="Connectivity", font=dict(color="white", size=16)),
                yanchor="top",
                y=0.95,
                xanchor="left",
                x=0.005,
                font=dict(size=15, color="white"),
                bgcolor="#101820",
                bordercolor="#101820",
                borderwidth=0,
                tracegroupgap=2,
            ),
        )
    out = ensure(ROOT / cfg["outputs"]["figures_dir"])
    name = (cfg.get("state_diagram") or {}).get("output_name", "Figure3-combined-state-diagram")
    fig.write_image(str(out / f"{name}.pdf"), width=width, height=height, scale=1)
    fig.write_image(str(out / f"{name}.png"), width=width, height=height, scale=2)
    print("wrote", out / f"{name}.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="paper.yaml")
    ap.add_argument("--profile", default="paper")
    args = ap.parse_args()
    cfg = load_cfg(ROOT / args.config)
    plot_connectivity_diagram(cfg)
    plot_state_diagram_triptych(cfg)
    plot_main_figure(cfg)
    plot_eigenvalues(cfg)
    plot_stability(cfg)
    plot_topology_recovery_bar(cfg)
    plot_heatmap_7reps(cfg)
    plot_topology_prediction_maps(cfg)
    plot_rg(cfg)
    print("plots done")


if __name__ == "__main__":
    main()
