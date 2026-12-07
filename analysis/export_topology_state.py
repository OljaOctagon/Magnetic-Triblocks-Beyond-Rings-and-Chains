#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from topology_state_map import build_topology_state_map, TOPOLOGY_CATEGORIES, BEND, MISSING_TOPOLOGY_COLOR
from connectivity_recovery_study import topology_composition, load_and_align_sources, TARGET_LAMBDA_MAX

def load_cfg(path):
    # minimal yaml reader for simple config
    try:
        import yaml
        return yaml.safe_load(open(path))
    except Exception:
        pass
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
    topo_path=(root/cfg['inputs']['topology_pickle']).resolve()
    data_path=(root/cfg['inputs']['crystallinity_pickle']).resolve()
    out=root/cfg['outputs']['analysis_dir']/'topology_state'
    out.mkdir(parents=True, exist_ok=True)
    topology=pd.read_pickle(topo_path).fillna(0)
    lambdas=np.sort(topology['lambda'].unique())
    shifts=np.sort(topology['shift'].unique())
    state_map=build_topology_state_map(topo_path,lambdas,shifts)
    rows=[]
    for i,l in enumerate(lambdas):
        for j,s in enumerate(shifts):
            rows.append({
                'lambda':float(l),'shift':float(s),
                'top_primary': state_map.top_primary[i,j],
                'top_secondary': state_map.top_secondary[i,j],
                'primary_fraction': float(state_map.primary_fraction[i,j]),
                'secondary_fraction': float(state_map.secondary_fraction[i,j]),
                'top_two_mass': float(state_map.top_two_mass[i,j]),
                'total_cluster_size': float(state_map.total_cluster_size[i,j]),
                'rgba_r': float(state_map.rgba[i,j,0]), 'rgba_g': float(state_map.rgba[i,j,1]), 'rgba_b': float(state_map.rgba[i,j,2]), 'rgba_a': float(state_map.rgba[i,j,3]),
            })
    pd.DataFrame(rows).to_csv(out/'observed_state_grid.csv', index=False)

    # composition target for recovery (lambda <= 20)
    descriptors, feature_groups, topo, alignment = load_and_align_sources(data_path, topo_path)
    target = topology_composition(topo)
    target.to_csv(out/'composition_target_lambda_le20.csv', index=False)
    manifest={
        'topology_pickle': str(topo_path),
        'crystallinity_pickle': str(data_path),
        'categories': list(TOPOLOGY_CATEGORIES),
        'excluded_category': 'tree',
        'bend': BEND,
        'missing_color': MISSING_TOPOLOGY_COLOR,
        'lambda_max_recovery_target': TARGET_LAMBDA_MAX,
        'n_grid_rows': len(rows),
        'n_target_states': len(target),
    }
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(out)

if __name__=='__main__':
    main()
