#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cmasher as cmr
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# Notebook-matched style
plt.rcParams.update({
    'figure.dpi': 120,
    'savefig.dpi': 200,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight': 'normal',
})

REP_ORDER = [
    'orientation__gofr',
    'orientation__Rg',
    'gofr',
    'orientation__gofr__crystallinity_coarse_histogram_features',
    'orientation__Rg__gofr__crystallinity_coarse_histogram_features',
    'global__orientation__gofr__crystallinity_coarse_histogram_features',
    'full_reference',
]
LABELS = {
    'orientation__gofr': 'O+g',
    'orientation__Rg': 'O+R',
    'gofr': 'g(r)',
    'orientation__gofr__crystallinity_coarse_histogram_features': 'O+g+C',
    'orientation__Rg__gofr__crystallinity_coarse_histogram_features': 'O+R+g+C',
    'global__orientation__gofr__crystallinity_coarse_histogram_features': 'G+O+g+C',
    'full_reference': 'full reference',
}
LONG_LABELS = {
    'orientation__gofr': 'orientation + g(r)',
    'orientation__Rg': 'orientation + Rg',
    'gofr': 'g(r)',
    'orientation__gofr__crystallinity_coarse_histogram_features': 'orientation + g(r) + crystallinity',
    'orientation__Rg__gofr__crystallinity_coarse_histogram_features': 'orientation + Rg + g(r) + crystallinity',
    'global__orientation__gofr__crystallinity_coarse_histogram_features': 'global + orientation + g(r) + crystallinity',
    'full_reference': 'full reference',
}
STYLES = {
    'orientation__gofr': {'color': '#2B6CB0', 'lw': 1.8, 'ls': '-', 'marker': 'o', 'ms': 3.5},
    'orientation__Rg': {'color': '#7B2CBF', 'lw': 1.8, 'ls': '-', 'marker': 's', 'ms': 3.5},
    'gofr': {'color': '#D1495B', 'lw': 1.8, 'ls': '-', 'marker': 'D', 'ms': 3.2},
    'orientation__gofr__crystallinity_coarse_histogram_features': {'color': '#008F7A', 'lw': 2.2, 'ls': '-', 'marker': 'o', 'ms': 4.2},
    'orientation__Rg__gofr__crystallinity_coarse_histogram_features': {'color': '#B7791F', 'lw': 2.2, 'ls': '-', 'marker': 's', 'ms': 4.2},
    'global__orientation__gofr__crystallinity_coarse_histogram_features': {'color': '#C2410C', 'lw': 1.8, 'ls': '--', 'marker': '^', 'ms': 4.2},
    'full_reference': {'color': '#4B5563', 'lw': 1.2, 'ls': '-', 'marker': 'o', 'ms': 3.0, 'alpha': 0.7},
}
BAR_COLORS = {
    'orientation__gofr': '#2B6CB0',
    'orientation__Rg': '#7B2CBF',
    'gofr': '#D1495B',
    'orientation__gofr__crystallinity_coarse_histogram_features': '#008F7A',
    'orientation__Rg__gofr__crystallinity_coarse_histogram_features': '#B7791F',
    'global__orientation__gofr__crystallinity_coarse_histogram_features': '#C2410C',
    'full_reference': '#4B5563',
}
PSI_LABELS = {'psi_1': r'$\psi_1$', 'psi_2': r'$\psi_2$', 'psi_3': r'$\psi_3$'}


def load_cfg(path):
    try:
        import yaml
        return yaml.safe_load(open(path))
    except Exception:
        import ast
        data={}; stack=[(0,data)]
        for raw in Path(path).read_text().splitlines():
            line=raw.rstrip()
            if not line or line.lstrip().startswith('#'): continue
            indent=len(line)-len(line.lstrip(' ')); key,_,val=line.partition(':'); key=key.strip(); val=val.strip()
            while stack and indent < stack[-1][0]: stack.pop()
            cur=stack[-1][1]
            if val=='': cur[key]={}; stack.append((indent+2,cur[key]))
            else:
                try: cur[key]=ast.literal_eval(val)
                except Exception: cur[key]=val
        return data

ROOT=Path(__file__).resolve().parents[1]

def ensure(p): Path(p).mkdir(parents=True, exist_ok=True); return Path(p)

def savefig(fig, out, name):
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(out/f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out/f'{name}.pdf')

def plot_main_figure(cfg):
    out=ensure(ROOT/cfg['outputs']['figures_dir'])
    std_root = ROOT/cfg['outputs']['analysis_dir']/'standard_k50_cryst_none'
    std_root.mkdir(parents=True, exist_ok=True)
    cmd=[sys.executable,'analysis/ML_diffusion_map_testing.py','--k',str(cfg['k_main']),'--data-path',cfg['inputs']['crystallinity_pickle'],'--crystallinity-mode','none','--study','standard','--output-root',str(std_root)]
    print('+',' '.join(cmd)); subprocess.run(cmd,cwd=ROOT,check=True)
    cmd=[sys.executable,'analysis/make_main_figure_3components.py','--results-dir',str(std_root),'--output',str(out/'main_spectral_embedding_k50'),'--panel-a-svg',str(ROOT/cfg['inputs']['panel_a_svg']),'--topology-data-path',str(ROOT/cfg['inputs']['topology_pickle']),'--k',str(cfg['k_main']),'--seed',str(cfg['seed']),'--overwrite']
    print('+',' '.join(cmd)); subprocess.run(cmd,cwd=ROOT,check=True)

def plot_rg(cfg):
    out=ensure(ROOT/cfg['outputs']['figures_dir'])
    cmd=[sys.executable,'analysis/make_rg_only_spectral.py','--data-path',cfg['inputs']['crystallinity_pickle'],'--output',str(out/'rg_only_spectral'),'--overwrite']
    print('+',' '.join(cmd)); subprocess.run(cmd,cwd=ROOT,check=True)

def plot_connectivity_diagram(cfg):
    sys.path.insert(0,str(ROOT/'analysis'))
    from topology_state_map import build_topology_state_map, TOPOLOGY_LABELS, TOPOLOGY_COLORS, TOPOLOGY_CATEGORIES
    topo_path=ROOT/cfg['inputs']['topology_pickle']
    df=pd.read_pickle(topo_path).fillna(0)
    lambdas=np.sort(df['lambda'].unique()); shifts=np.sort(df['shift'].unique())
    state=build_topology_state_map(topo_path,lambdas,shifts)
    out=ensure(ROOT/cfg['outputs']['figures_dir'])
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.imshow(state.rgba, origin='lower', aspect='auto')
    ax.set(
        title='Observed topology state diagram', xlabel='shift', ylabel='lambda',
        xticks=np.arange(len(shifts)), xticklabels=[f'{value:g}' for value in shifts],
        yticks=np.arange(len(lambdas)), yticklabels=[f'{value:g}' for value in lambdas],
    )
    ax.tick_params(axis='x', labelrotation=90, labelsize=7)
    ax.tick_params(axis='y', labelsize=7)
    from matplotlib.patches import Patch
    legend=[Patch(facecolor=TOPOLOGY_COLORS[name], label=TOPOLOGY_LABELS[name]) for name in TOPOLOGY_CATEGORIES]
    ax.legend(handles=legend, loc='upper left', bbox_to_anchor=(1.28, 1), frameon=False)
    fig.subplots_adjust(right=0.72)
    savefig(fig, out, 'connectivity_state_diagram')

def plot_topology_recovery_bar(cfg):
    sweep=ROOT/cfg['outputs']['sweep_dir']/'k_sweep_7reps'/'data'/'k_sweep_summary.csv'
    if not sweep.exists(): print('skip topology recovery bar: missing', sweep); return
    recovery=pd.read_csv(sweep)
    comparison = recovery.loc[(recovery['model']=='knn') & (recovery['k_graph']==int(cfg['k_main']))].copy()
    comparison = comparison.set_index('feature_set').loc[REP_ORDER].reset_index()
    out=ensure(ROOT/cfg['outputs']['figures_dir'])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(comparison['label'], comparison['mean_composition_error'],
                   color=[BAR_COLORS[name] for name in comparison['feature_set']])
    ax.invert_yaxis()
    ax.set(xlabel='Mean out-of-fold topology-composition error (lower is better)',
           title=f'Topology recovery at k = {cfg["k_main"]}')
    for bar, value in zip(bars, comparison['mean_composition_error']):
        ax.text(value + 0.003, bar.get_y() + bar.get_height() / 2, f'{value:.3f}', va='center')
    ax.set_xlim(0, comparison['mean_composition_error'].max() * 1.2)
    savefig(fig, out, 'topology_recovery_7reps_k50_bar')

def plot_eigenvalues(cfg):
    p=ROOT/cfg['outputs']['sweep_dir']/'k_sweep_7reps'/'data'/'k_sweep_eigenvalues.csv'
    if not p.exists(): print('skip eigenvalues: missing', p); return
    eigenvalues=pd.read_csv(p)
    spectrum_k_values = cfg['k_sweep'].get('eigenvalue_k_values',[5,10,20,32,50,200])
    out=ensure(ROOT/cfg['outputs']['figures_dir'])
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharey=True)
    for ax, k_value in zip(axes.ravel(), spectrum_k_values):
        for feature_set in REP_ORDER:
            data = eigenvalues.loc[
                (eigenvalues['feature_set'] == feature_set)
                & (eigenvalues['k_graph'] == k_value)
                & (eigenvalues['eigenvalue_index'] < 12)
            ]
            ax.plot(data['eigenvalue_index'], data['eigenvalue'], label=LABELS[feature_set], **STYLES[feature_set])
        ax.set(title=f'k = {k_value}', xlabel='ordered eigenvalue index')
        ax.set_yscale('symlog', linthresh=1e-10)
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel('normalized-Laplacian eigenvalue')
    axes[1, 0].set_ylabel('normalized-Laplacian eigenvalue')
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='lower center', ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Eigenvalue diagnosis across neighbourhood sizes', y=1.02)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    savefig(fig, out, 'eigenvalue_diagnosis_7reps')

def plot_stability(cfg):
    sweep=ROOT/cfg['outputs']['sweep_dir']/'k_sweep_7reps'/'data'/'k_sweep_summary.csv'
    if not sweep.exists(): print('skip stability: missing', sweep); return
    stability_knn=pd.read_csv(sweep)
    stability_knn=stability_knn.loc[stability_knn['model']=='knn'].copy()
    out=ensure(ROOT/cfg['outputs']['figures_dir'])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for feature_set in REP_ORDER:
        data = stability_knn.loc[stability_knn['feature_set'] == feature_set].sort_values('k_graph')
        style = STYLES[feature_set]; label = LABELS[feature_set]
        axes[0].plot(data['k_graph'], data['fraction_in_largest'], label=label, **style)
        axes[1].plot(data['k_graph'], data['mean_composition_error'], label=label, **style)
        fragmented = data.loc[data['n_components'] > 1]
        axes[1].scatter(fragmented['k_graph'], fragmented['mean_composition_error'], s=26,
                        facecolors='white', edgecolors=style['color'], linewidths=1.1, zorder=5)
    axes[0].axhline(0.99, color='#666666', ls='--', lw=1, label='99% threshold')
    for axis in axes:
        axis.axvline(32, color='#333333', ls=':', lw=1.5)
        axis.axvline(50, color='#333333', ls='--', lw=1.2)
        axis.set_xlabel('k'); axis.set_xlim(0, 210); axis.grid(alpha=0.25)
    axes[0].set(title='Graph connectivity', ylabel='Fraction in largest component', ylim=(0.88, 1.01))
    axes[1].set_yscale('log'); axes[1].set(title='Topology recovery error', ylabel='Mean OOF topology-composition error')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=9, frameon=False)
    fig.suptitle('Neighbourhood-size stability across tested representations', y=1.02)
    fig.tight_layout(rect=(0, 0.12, 1, 0.96))
    savefig(fig, out, 'neighborhood_stability_7reps_k50')

def plot_heatmap_7reps(cfg):
    p=ROOT/cfg['outputs']['sweep_dir']/'k_sweep_7reps'/'data'/'k_sweep_state_coordinates_k50.csv'
    if not p.exists(): print('skip heatmap: missing', p); return
    state_coordinates_k50=pd.read_csv(p)
    lambdas=sorted(state_coordinates_k50['lambda'].unique()); shifts=sorted(state_coordinates_k50['shift'].unique())
    out=ensure(ROOT/cfg['outputs']['figures_dir'])

    def k50_coordinate_grid(frame, column):
        return (frame.pivot(index='lambda', columns='shift', values=column)
                .reindex(index=lambdas, columns=shifts).to_numpy(dtype=float))

    fig, axes = plt.subplots(len(REP_ORDER), 3, figsize=(15, 18), sharex=True, sharey=True)
    row_images = []
    cmap = cmr.pride
    for row, feature_set in enumerate(REP_ORDER):
        data = state_coordinates_k50.loc[state_coordinates_k50['feature_set'] == feature_set]
        limit = np.quantile(np.abs(data[['psi_1', 'psi_2', 'psi_3']].to_numpy()), 0.99)
        for column, coordinate in enumerate(['psi_1', 'psi_2', 'psi_3']):
            image = axes[row, column].imshow(
                k50_coordinate_grid(data, coordinate), origin='lower', aspect='auto',
                cmap=cmap, vmin=-limit, vmax=limit,
            )
            if row == 0:
                axes[row, column].set_title(PSI_LABELS[coordinate])
            if column == 0:
                axes[row, column].set_ylabel(f'{LABELS[feature_set]}\nlambda')
            if row == len(REP_ORDER) - 1:
                axes[row, column].set_xlabel('shift')
            axes[row, column].set_xticks(np.arange(len(shifts)))
            axes[row, column].set_xticklabels([f'{value:g}' for value in shifts], rotation=90, fontsize=6)
            axes[row, column].set_yticks(np.arange(len(lambdas)))
            axes[row, column].set_yticklabels([f'{value:g}' for value in lambdas], fontsize=6)
        row_images.append(image)
    fig.suptitle('State-averaged spectral coordinates at k = 50', y=1.005)
    fig.tight_layout(rect=(0, 0, 0.86, 0.985))
    for row, image in enumerate(row_images):
        position = axes[row, 2].get_position()
        color_axis = fig.add_axes([0.885, position.y0, 0.012, position.height])
        fig.colorbar(image, cax=color_axis, label='coordinate value')
    savefig(fig, out, 'spectral_heatmap_7reps_k50')

def plot_topology_prediction_maps(cfg):
    p=ROOT/cfg['outputs']['sweep_dir']/'k_sweep_7reps'/'data'/'k_sweep_predictions.csv'
    if not p.exists(): print('skip prediction maps: missing', p); return
    predictions=pd.read_csv(p)
    best = predictions.loc[(predictions['feature_set']=='orientation__gofr') & (predictions['model']=='knn') & (predictions['k_graph']==int(cfg['k_main']))].copy()
    if best.empty:
        print('skip prediction maps: no matching rows'); return
    lambdas=np.sort(best['lambda'].unique()); shifts=np.sort(best['shift'].unique())
    categories=['chain','liquid','complex_network','ring','strongly_clustered']
    cat_labels={'chain':'chains','liquid':'liquids','complex_network':'networks','ring':'rings','strongly_clustered':'clusters'}
    # use topology colors from module if available
    try:
        sys.path.insert(0,str(ROOT/'analysis'))
        from topology_state_map import TOPOLOGY_COLORS
        cat_colors=[TOPOLOGY_COLORS[c] for c in categories]
    except Exception:
        cat_colors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']
    def state_grid(frame, column):
        return (frame.pivot(index='lambda', columns='shift', values=column)
                .reindex(index=lambdas, columns=shifts).to_numpy(dtype=float))
    out=ensure(ROOT/cfg['outputs']['figures_dir'])
    fig, axes = plt.subplots(2, len(categories), figsize=(18, 6), sharex=True, sharey=True)
    for column, (category, category_label, color) in enumerate(zip(categories, [cat_labels[c] for c in categories], cat_colors)):
        for row, prefix in enumerate(['observed_', 'predicted_']):
            image = axes[row, column].imshow(
                state_grid(best, prefix + category), origin='lower', aspect='auto',
                cmap=LinearSegmentedColormap.from_list(category, ['#FFFFFF', color]),
                vmin=0, vmax=1,
            )
            axes[row, column].set_title(category_label)
            axes[row, column].set_xticks(np.arange(len(shifts)))
            axes[row, column].set_xticklabels([f'{value:g}' for value in shifts], rotation=90, fontsize=6)
            axes[row, column].set_yticks(np.arange(len(lambdas)))
            axes[row, column].set_yticklabels([f'{value:g}' for value in lambdas], fontsize=6)
            if column == 0:
                axes[row, column].set_ylabel('lambda')
            if row == 1:
                axes[row, column].set_xlabel('shift')
            fig.colorbar(image, ax=axes[row, column], fraction=0.046, pad=0.04)
    axes[0, 0].text(-0.34, 0.5, 'observed', rotation=90, transform=axes[0, 0].transAxes,
                    va='center', ha='center', weight='normal')
    axes[1, 0].text(-0.34, 0.5, '5-NN prediction', rotation=90, transform=axes[1, 0].transAxes,
                    va='center', ha='center', weight='normal')
    fig.suptitle(f'Observed and out-of-fold predicted topology compositions: orientation + g(r), k = {int(cfg["k_main"])}', y=1.02)
    plt.tight_layout()
    savefig(fig, out, 'topology_prediction_maps_k50')

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    image = ax.imshow(state_grid(best, 'composition_error'), origin='lower', aspect='auto', cmap='magma', vmin=0, vmax=1)
    ax.set(title=f'Out-of-fold topology-composition error: orientation + g(r), k = {int(cfg["k_main"])}',
           xlabel='shift', ylabel='lambda',
           xticks=np.arange(len(shifts)), xticklabels=[f'{value:g}' for value in shifts],
           yticks=np.arange(len(lambdas)), yticklabels=[f'{value:g}' for value in lambdas])
    ax.tick_params(axis='x', labelrotation=90, labelsize=7)
    ax.tick_params(axis='y', labelsize=7)
    fig.colorbar(image, ax=ax, label='composition error')
    plt.tight_layout()
    savefig(fig, out, 'topology_prediction_error_k50')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config', default='paper.yaml'); ap.add_argument('--profile', default='paper')
    args=ap.parse_args(); cfg=load_cfg(ROOT/args.config)
    plot_connectivity_diagram(cfg)
    plot_main_figure(cfg)
    plot_eigenvalues(cfg)
    plot_stability(cfg)
    plot_topology_recovery_bar(cfg)
    plot_heatmap_7reps(cfg)
    plot_topology_prediction_maps(cfg)
    plot_rg(cfg)
    print('plots done')

if __name__=='__main__':
    main()
