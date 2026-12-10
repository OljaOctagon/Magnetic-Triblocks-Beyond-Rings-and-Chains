#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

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

def check(name, cond, detail=""):
    status='OK' if cond else 'DIFF'
    print(f'[{status}] {name}' + (f' - {detail}' if detail else ''))
    return bool(cond)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config', default='paper.yaml'); args=ap.parse_args()
    cfg=load_cfg(ROOT/args.config)
    ok=True
    # required outputs
    req=[
        ROOT/'paper/figures/Figure3-combined-state-diagram.pdf',
        ROOT/'paper/figures/Figure4-spectral-embedding.pdf',
        ROOT/'paper/figures/connectivity_state_diagram.pdf',
        ROOT/'paper/figures/SI-eigenvalue_diagnosis.pdf',
        ROOT/'paper/figures/SI-neighborhood_stability_k50.pdf',
        ROOT/'paper/figures/topology_recovery_k50_bar.pdf',
        ROOT/'paper/figures/SI-spectral_heatmap_k50.pdf',
        ROOT/'paper/figures/SI-rg_only_spectral_scatters.pdf',
        ROOT/'paper/figures/SI-rg_only_spectral_heatmaps.pdf',
        ROOT/'paper/figures/SI-topology_prediction_error_k50.pdf',
        ROOT/'paper/figures/SI-topology_prediction_maps_k50.pdf',
        ROOT/'paper/tables/topology_recovery_table_k50.csv',
        ROOT/'paper/tables/physical_consistency_table_k50.csv',
    ]
    for p in req:
        ok &= check(f'exists {p.relative_to(ROOT)}', p.exists())
    # sweep parity (best-effort)
    gold=ROOT/'paper/data/golden/k_sweep/k_sweep_summary.csv'
    new=ROOT/cfg['outputs']['sweep_dir']/'k_sweep_7reps'/'data'/'k_sweep_summary.csv'
    if gold.exists() and new.exists():
        g=pd.read_csv(gold); n=pd.read_csv(new)
        ok &= check('sweep summary rows', len(g)==len(n), f'gold={len(g)} new={len(n)}')
        for col in ['mean_composition_error']:
            if col in g.columns and col in n.columns:
                m=g.merge(n,on=[c for c in ['feature_set','model','k_graph'] if c in g.columns and c in n.columns],suffixes=('_g','_n'))
                if not m.empty:
                    d=(m[col+'_g']-m[col+'_n']).abs()
                    ok &= check(f'sweep {col} max abs diff', float(d.max())<1e-6, f'max={float(d.max()):.3g} n={len(m)}')
    abl=ROOT/'paper/data/analysis/ablation_k50/ablation/data/full_group_ablation_summary.csv'
    gabl=ROOT/'paper/data/golden/ablation_k50/full_group_ablation_summary.csv'
    if abl.exists() and gabl.exists():
        a=pd.read_csv(abl); b=pd.read_csv(gabl)
        ok &= check('ablation summary rows', len(a)==len(b), f'gold={len(b)} new={len(a)}')
    print('VERIFY_PASS' if ok else 'VERIFY_DONE_WITH_DIFFS')

if __name__=='__main__':
    main()
