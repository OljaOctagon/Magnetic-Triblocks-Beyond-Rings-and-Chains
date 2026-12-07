#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

# Patch-like runner: reuse spectral_neighbourhood_robustness_study internals by importing module and overriding globals.
import spectral_neighbourhood_robustness_study as S
from ML_diffusion_map_testing import build_ablation_graph, feature_columns_for_groups, load_and_validate_data, SEED, standardized_feature_matrices
from connectivity_recovery_study import (topology_composition, load_and_align_sources, run_models, state_coordinates,
    validate_state_replicas, grouped_splits)
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import SpectralEmbedding
from scipy.sparse.csgraph import connected_components
from scipy.stats import wilcoxon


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


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config', default='paper.yaml')
    args=ap.parse_args()
    cfg=load_cfg(args.config)
    root=Path(__file__).resolve().parents[1]
    data_path=(root/cfg['inputs']['crystallinity_pickle']).resolve()
    topo_path=(root/cfg['inputs']['topology_pickle']).resolve()
    out=(root/cfg['outputs']['sweep_dir']/'k_sweep_7reps'/'data')
    out.mkdir(parents=True, exist_ok=True)

    reps=cfg['k_sweep']['representations_7']
    ks=tuple(int(k) for k in cfg['k_sweep']['k_values'])
    eig_ks=tuple(int(k) for k in cfg['k_sweep'].get('eigenvalue_k_values', ks))
    seed=int(cfg['seed'])
    np.random.seed(seed)
    rng=np.random.default_rng(seed)

    # override module config
    S.FEATURE_SETS = {r['name']: r['groups'] for r in reps}
    S.FEATURE_LABELS = {r['name']: r['label'] for r in reps}
    S.ANALYSIS_K_VALUES = ks
    S.SPECTRUM_K_VALUES = eig_ks
    S.SEED = seed
    # style fallback
    colors=['#4C78A8','#F58518','#54A24B','#B279A2','#E45756','#72B7B2','#FF9DA6']
    markers=['o','s','^','D','v','P','X']
    S.FEATURE_STYLES = {r['name']:(colors[i%len(colors)], markers[i%len(markers)]) for i,r in enumerate(reps)}

    descriptors, feature_groups, _ = load_and_validate_data(data_path, cfg['ablation']['crystallinity_mode'])
    descriptors2, _, topo, _ = load_and_align_sources(data_path, topo_path)
    target = topology_composition(topo).sort_values(['lambda','shift']).reset_index(drop=True)
    validate_state_replicas(descriptors2, target)
    splits = grouped_splits(target)

    feature_matrices, feature_columns = standardized_feature_matrices(descriptors, feature_groups, S.FEATURE_SETS)

    graph_diagnostics=[]; eigenvalue_rows=[]; summary_rows=[]; pred_frames=[]; coord_rows=[]
    for feature_set, groups in S.FEATURE_SETS.items():
        label=S.FEATURE_LABELS[feature_set]
        circular=next((r.get('circular_context',False) for r in reps if r['name']==feature_set), False)
        matrix=feature_matrices[feature_set]
        for k_graph in ks:
            _, graph = build_ablation_graph(matrix, int(k_graph))
            n_components, labels = connected_components(graph, directed=False)
            comp_sizes=np.bincount(labels)
            largest=int(comp_sizes.max()) if len(comp_sizes) else len(labels)
            frac=largest/len(labels)
            graph_diagnostics.append({'feature_set':feature_set,'feature_set_label':label,'k_graph':int(k_graph),'n_components':int(n_components),'largest_component':largest,'fraction_in_largest':float(frac),'n_nodes':int(len(labels))})

            # eigenvalues
            try:
                values, vectors, diag, rows = S.spectral_diagnostics(graph, feature_set, int(k_graph))
                for i,v in enumerate(values):
                    er={'feature_set':feature_set,'label':label,'k_graph':int(k_graph),**{k2:v2 for k2,v2 in diag.items() if k2!='feature_set' and k2!='k_graph'},'eigenvalue_index':int(i),'eigenvalue':float(v)}
                    eigenvalue_rows.append(er)
            except Exception as e:
                eigenvalue_rows.append({'feature_set':feature_set,'label':label,'k_graph':int(k_graph),'error':str(e),'n_components':int(n_components),'fraction_in_largest':float(frac)})

            if n_components != 1:
                for model in ['ridge','knn']:
                    summary_rows.append({'feature_set':feature_set,'label':label,'k_graph':int(k_graph),'model':model,'n_input_columns':len(feature_columns[feature_set]),'n_states':len(target),'n_splits':8,'connectivity_target_circular':circular,'connectivity_target_provenance_overlap':('Rg' in groups) or ('global' in groups),'mean_composition_error':np.nan,'n_components':int(n_components),'fraction_in_largest':float(frac),'circular_context':circular,'status':'fragmented'})
                continue

            embedding = SpectralEmbedding(n_components=3, affinity='precomputed', random_state=seed).fit_transform(graph)
            coords = state_coordinates(descriptors2, embedding, target)
            state_table = target.merge(coords, on=['lambda','shift'], how='inner', validate='one_to_one').sort_values(['lambda','shift']).reset_index(drop=True)
            state_table.attrs['n_input_columns'] = len(feature_columns[feature_set])
            if int(k_graph)==50:
                for _,r in state_table.iterrows():
                    rec={'feature_set':feature_set,'feature_set_label':label,'k_graph':50,'lambda':float(r['lambda']),'shift':float(r['shift'])}
                    for c in range(embedding.shape[1]): rec[f'psi_{c+1}']=float(r[f'psi_{c+1}'])
                    coord_rows.append(rec)
            provenance_overlap = ('Rg' in groups) or ('global' in groups)
            rows, categories, frames, predictions = run_models(state_table, splits, feature_set, circular=circular, provenance_overlap=provenance_overlap)
            for r in rows:
                r.update({'label':label,'k_graph':int(k_graph),'n_components':int(n_components),'fraction_in_largest':float(frac),'circular_context':circular})
                summary_rows.append(r)
            for dfp in frames:
                dfp=dfp.copy(); dfp['label']=label; dfp['k_graph']=int(k_graph); pred_frames.append(dfp)

    pd.DataFrame(graph_diagnostics).to_csv(out/'k_sweep_graph_diagnostics.csv', index=False)
    pd.DataFrame(eigenvalue_rows).to_csv(out/'k_sweep_eigenvalues.csv', index=False)
    summary=pd.DataFrame(summary_rows)
    if not summary.empty and 'mean_composition_error' in summary.columns:
        summary['composition_error_rank']=summary.groupby(['k_graph','model'])['mean_composition_error'].rank(ascending=True, method='min')
    summary.to_csv(out/'k_sweep_summary.csv', index=False)
    pred_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    if not pred_df.empty: pred_df.to_csv(out/'k_sweep_predictions.csv', index=False)
    pd.DataFrame(coord_rows).to_csv(out/'k_sweep_state_coordinates_k50.csv', index=False)

    # paired comparisons
    pair_rows=[]
    if not pred_df.empty:
        cat_cols=[c for c in ['chain','liquid','complex_network','ring','strongly_clustered'] if f'pred_{c}' in pred_df.columns]
        for rep in reps:
            name=rep['name']; label=rep['label']
            for model in ['knn','ridge']:
                base = pred_df[(pred_df.feature_set==name)&(pred_df.k_graph==50)&(pred_df.model==model)].copy()
                if base.empty: continue
                base['comp_error']=np.mean([np.abs(base[f'pred_{c}']-base[f'true_{c}']) for c in cat_cols], axis=0)
                for k in ks:
                    if int(k)==50: continue
                    cur = pred_df[(pred_df.feature_set==name)&(pred_df.k_graph==int(k))&(pred_df.model==model)].copy()
                    if cur.empty: continue
                    cur['comp_error']=np.mean([np.abs(cur[f'pred_{c}']-cur[f'true_{c}']) for c in cat_cols], axis=0)
                    merged=base[['lambda','shift','comp_error']].merge(cur[['lambda','shift','comp_error']], on=['lambda','shift'], suffixes=('_50','_k'))
                    if merged.empty: continue
                    delta = merged['comp_error_k'] - merged['comp_error_50']
                    boot=[float(delta.sample(n=len(delta), replace=True, random_state=int(rng.integers(0,2**31-1))).mean()) for _ in range(int(cfg['k_sweep'].get('bootstrap_resamples',2000)))]
                    ci_low, ci_high = np.quantile(boot,[0.025,0.975])
                    try:
                        wp = float(wilcoxon(merged['comp_error_k'], merged['comp_error_50'], zero_method='wilcox', alternative='two-sided').pvalue)
                    except Exception:
                        wp=np.nan
                    pair_rows.append({'comparison':f'k{int(k)}_vs_k50','feature_set_a':name,'feature_set_b':name,'label_a':label,'label_b':label,'model':model,'k_a':int(k),'k_b':50,'mean_a':float(merged['comp_error_k'].mean()),'mean_b':float(merged['comp_error_50'].mean()),'mean_difference':float(delta.mean()),'median_difference':float(delta.median()),'ci_low':float(ci_low),'ci_high':float(ci_high),'wilcoxon_p':wp,'fraction_a_better':float((delta<0).mean())})
    pd.DataFrame(pair_rows).to_csv(out/'k_sweep_paired_comparisons.csv', index=False)

    metadata={'k_values':list(ks),'eigenvalue_k_values':list(eig_ks),'feature_sets':{r['name']:{'label':r['label'],'groups':r['groups'],'circular_context':r.get('circular_context',False)} for r in reps},'n_states':int(len(target)),'n_samples':int(len(descriptors)),'random_seed':seed,'models':['ridge','knn'],'n_splits':int(cfg['k_sweep'].get('n_splits',8)),'bootstrap_resamples':int(cfg['k_sweep'].get('bootstrap_resamples',2000))}
    (out/'k_sweep_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(out)

if __name__=='__main__':
    main()
