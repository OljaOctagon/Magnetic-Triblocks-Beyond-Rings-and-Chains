#!/usr/bin/env python3
"""Compare latest newly extracted frames with preserved legacy inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from topology_state_map import TOPOLOGY_CATEGORIES, replica_weighted_cluster_sizes


def key(values: pd.Series) -> pd.Series:
    return values.astype(str).str.rstrip('/').str.rsplit('/', n=1).str[-1]


def latest_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result['_run'] = key(result['file_id'])
    if 'timestep' in result:
        result = result.sort_values('timestep').drop_duplicates('_run', keep='last')
    if result['_run'].duplicated().any():
        raise ValueError('Legacy descriptor run identifiers are not unique.')
    return result


def composition(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data['_run'] = key(data['file_id'])
    if 'timestep' in data:
        last = data.groupby('_run')['timestep'].transform('max')
        data = data.loc[data['timestep'].eq(last)].copy()
    data['_size'] = replica_weighted_cluster_sizes(data)
    counts = data.groupby(['lambda', 'shift', 'structure_type'])['_size'].sum().unstack(fill_value=0)
    counts = counts.reindex(columns=TOPOLOGY_CATEGORIES, fill_value=0)
    return counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-descriptors', type=Path, required=True)
    parser.add_argument('--new-topology', type=Path, required=True)
    parser.add_argument('--legacy-descriptors', type=Path, required=True)
    parser.add_argument('--legacy-topology', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    new = latest_descriptors(pd.read_pickle(args.new_descriptors))
    old = latest_descriptors(pd.read_pickle(args.legacy_descriptors))
    aligned = old.merge(new, on='_run', suffixes=('_legacy', '_new'), validate='one_to_one')
    if aligned.empty:
        raise ValueError('No matching legacy and new run identifiers.')
    for column in ('lambda', 'shift'):
        if not np.allclose(pd.to_numeric(aligned[column + '_legacy']), pd.to_numeric(aligned[column + '_new'])):
            raise ValueError(f'Matched runs have inconsistent {column} values.')
    shared = [c for c in old.columns.intersection(new.columns) if c not in {'_run', 'file_id', 'timestep', 'lambda', 'shift'} and pd.api.types.is_numeric_dtype(new[c])]
    rows = []
    for column in shared:
        delta = (pd.to_numeric(aligned[column + '_new'], errors='coerce') - pd.to_numeric(aligned[column + '_legacy'], errors='coerce')).abs()
        if not delta.notna().any():
            continue
        rows.append({'feature': column, 'matched_values': int(delta.notna().sum()), 'mean_absolute_difference': float(delta.mean()), 'max_absolute_difference': float(delta.max())})
    matched_runs = set(aligned['_run'])
    old_clusters = pd.read_pickle(args.legacy_topology)
    new_clusters = pd.read_pickle(args.new_topology)
    old_clusters = old_clusters.loc[key(old_clusters['file_id']).isin(matched_runs)]
    new_clusters = new_clusters.loc[key(new_clusters['file_id']).isin(matched_runs)]
    old_topo = composition(old_clusters)
    new_topo = composition(new_clusters)
    topo = old_topo.join(new_topo, how='inner', lsuffix='_legacy', rsuffix='_new')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / 'descriptor_differences.csv', index=False)
    topo.to_csv(args.output_dir / 'topology_state_comparison.csv')
    state_columns = [c for c in ('p_q4', 'p_q6', 'mean_q4', 'mean_q6', *[f'orientation_{i:02d}' for i in range(24)]) if c in shared]
    state_rows = []
    for column in state_columns:
        for label in ('legacy', 'new'):
            aligned[column + '_' + label] = pd.to_numeric(aligned[column + '_' + label], errors='coerce')
        grouped = aligned.groupby(['lambda_new', 'shift_new'])[[column + '_legacy', column + '_new']].mean()
        for (lam, shift), values in grouped.iterrows():
            state_rows.append({'lambda': lam, 'shift': shift, 'feature': column, 'legacy_mean': values.iloc[0], 'new_mean': values.iloc[1]})
    pd.DataFrame(state_rows).to_csv(args.output_dir / 'state_feature_comparison.csv', index=False)
    report = {'matched_runs': len(aligned), 'legacy_runs': len(old), 'new_runs': len(new), 'matched_topology_states': len(topo), 'new_frame_selection': 'latest selected timestep per run', 'timestep_comparability': 'Legacy inputs without timesteps cannot establish exact frame alignment; differences may also reflect changed methods or parameters.'}
    (args.output_dir / 'comparison_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
