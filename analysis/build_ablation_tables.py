#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np

GROUP_ABBR = {'global':'G','orientation':'O','Rg':'R','gofr':'g(r)','crystallinity_coarse_histogram_features':'C'}
ORDER = ['global','orientation','Rg','gofr','crystallinity_coarse_histogram_features']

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

def abbr(feature_set, groups_map):
    groups = groups_map.get(feature_set)
    if groups is None:
        # derive from name
        groups = feature_set.split('__') if feature_set else []
    return '+'.join(GROUP_ABBR.get(g,g) for g in ORDER if g in groups)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config', default='paper.yaml'); args=ap.parse_args()
    cfg=load_cfg(args.config); root=Path(__file__).resolve().parents[1]
    abl_root = root/cfg['outputs']['analysis_dir']/'ablation_k50'/'ablation'
    rec_root = abl_root/'connectivity_recovery_all'/'data'
    out = root/cfg['outputs']['tables_dir']; out.mkdir(parents=True, exist_ok=True)

    abl = pd.read_csv(abl_root/'data'/'full_group_ablation_summary.csv')
    rec = pd.read_csv(rec_root/'connectivity_recovery_summary.csv')
    manifest = json.loads((abl_root/'data'/'full_group_ablation_manifest.json').read_text())
    rec_manifest = json.loads((rec_root/'connectivity_recovery_manifest.json').read_text())
    # feature groups mapping
    groups_map = {}
    for name, groups in rec_manifest.get('feature_sets',{}).items():
        groups_map[name]=groups
    # also from ablation manifest? use name parsing
    for fs in abl['feature_set'].unique():
        if fs not in groups_map:
            groups_map[fs]=fs.split('__')

    # topology recovery table (knn primary, also ridge included in full)
    rec_knn = rec[rec['model']=='knn'].copy()
    rec_ridge = rec[rec['model']=='ridge'].copy()
    def make_rec_table(df, model_name):
        t=df.copy()
        t['combination']=t['feature_set'].map(lambda x: abbr(x, groups_map))
        t=t.rename(columns={'mean_composition_error':'mean_composition_error','median_composition_error':'median_composition_error','p90_composition_error':'p90_composition_error'})
        cols=['combination','feature_set','mean_composition_error','median_composition_error','p90_composition_error','macro_r2','variance_weighted_r2','macro_normalized_mae']
        cols=[c for c in cols if c in t.columns]
        return t[cols].sort_values('mean_composition_error')
    rec_knn_table=make_rec_table(rec_knn,'knn')
    rec_ridge_table=make_rec_table(rec_ridge,'ridge')
    rec_knn_table.to_csv(out/'topology_recovery_table_k50.csv', index=False)

    # physical consistency table
    phys=abl.copy()
    phys['combination']=phys['feature_set'].map(lambda x: abbr(x, groups_map))
    pcols=['combination','feature_set','mean_bonds_1_8_spearman','mean_bonds_1_8_normalized_mae','mean_size_spearman','mean_size_normalized_mae','n_components','fraction_in_largest','rank_valid']
    pcols=[c for c in pcols if c in phys.columns]
    sort_cols=[c for c in ['mean_bonds_1_8_spearman','mean_size_spearman'] if c in phys.columns]
    phys[pcols].sort_values(sort_cols, ascending=[False]*len(sort_cols)).to_csv(out/'physical_consistency_table_k50.csv', index=False)

    # full combined
    full=phys.merge(rec_knn_table.add_prefix('knn_'), left_on='feature_set', right_on='knn_feature_set', how='left')
    full=full.merge(rec_ridge_table.add_prefix('ridge_'), left_on='feature_set', right_on='ridge_feature_set', how='left')
    full.to_csv(out/'full_ablation_topology_physical_k50.csv', index=False)

    # TeX (simple)
    lines=[r'\begin{table}[ht]', r'\centering', r'\small',
           r'\caption{Full ablation at $k=50$ (coarse crystallinity histograms). Topology recovery uses 5-NN and ridge on $\psi_1$--$\psi_3$; physical consistency uses bond/mean-size neighborhood consistency.}',
           r'\begin{tabular}{lrrrrrr}', r'\hline',
           r'Combination & 5NN comp. err. & Ridge comp. err. & Bond Spearman & Bond nMAE & Size Spearman & Size nMAE \\', r'\hline']
    # merge for display
    disp=phys.merge(rec_knn[['feature_set','mean_composition_error']].rename(columns={'mean_composition_error':'knn_err'}), on='feature_set', how='left')
    disp=disp.merge(rec_ridge[['feature_set','mean_composition_error']].rename(columns={'mean_composition_error':'ridge_err'}), on='feature_set', how='left')
    disp=disp.sort_values('knn_err')
    for _,r in disp.iterrows():
        lines.append(f"{r['combination']} & {r.get('knn_err',np.nan):.4f} & {r.get('ridge_err',np.nan):.4f} & {r.get('mean_bonds_spearman',np.nan):.4f} & {r.get('mean_bonds_normalized_mae',np.nan):.4f} & {r.get('mean_size_spearman',np.nan):.4f} & {r.get('mean_size_normalized_mae',np.nan):.4f} \\")
    lines += [r'\hline', r'\end{tabular}', r'\end{table}']
    (out/'full_ablation_tables_k50.tex').write_text('\n'.join(lines)+'\n')
    print(out)

if __name__=='__main__':
    main()
