#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
PYTHON = sys.executable


def load_config(path: Path) -> dict:
    try:
        import yaml
    except Exception:
        # minimal YAML fallback for this repo's simple config
        import ast
        data = {}
        current = data
        stack = [(0, data)]
        for raw in path.read_text().splitlines():
            line = raw.rstrip()
            if not line or line.lstrip().startswith('#'):
                continue
            indent = len(line) - len(line.lstrip(' '))
            key, _, val = line.partition(':')
            key = key.strip()
            val = val.strip()
            while stack and indent < stack[-1][0]:
                stack.pop()
            current = stack[-1][1]
            if val == '':
                current[key] = {}
                stack.append((indent + 2, current[key]))
            else:
                try:
                    current[key] = ast.literal_eval(val)
                except Exception:
                    current[key] = val
        return data
    with open(path) as f:
        return yaml.safe_load(f)


def run(cmd, cwd=ROOT):
    print('+', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _l1_root(args, cfg):
    l1 = cfg.get('l1', {}) or {}
    raw = getattr(args, 'data_root', None) or l1.get('raw_data_root')
    if not raw:
        raise SystemExit('raw data root not set: pass --data-root or set l1.raw_data_root in paper.yaml')
    return str(Path(raw).expanduser())


def extract_l1_general(cfg, args):
    l1 = cfg.get('l1', {}) or {}
    out = l1.get('outputs', {}).get('general_pickle', 'paper/data/l1/MAG2P_order_parameters_with_crystallinity.pickle')
    cmd = [PYTHON, 'analysis/extract_general_features.py', '--config', args.config, '--data-root', _l1_root(args, cfg), '--output', out,
           '--workers', str(getattr(args, 'workers', None) or l1.get('workers', 1))]
    if getattr(args, 'n_last_frames', None) is not None:
        cmd += ['--n-last-frames', str(args.n_last_frames)]
    if getattr(args, 'max_files', None) is not None:
        cmd += ['--max-files', str(args.max_files)]
    elif getattr(args, 'validate_only', False):
        cmd += ['--validate-only']
    else:
        cmd += ['--full-run']
    run(cmd)


def extract_l1_clusters(cfg, args):
    l1 = cfg.get('l1', {}) or {}
    out = l1.get('outputs', {}).get('per_cluster_pickle', 'paper/data/l1/MAG2P_order_parameters_per_cluster.pickle')
    vmd_dir = l1.get('outputs', {}).get('vmd_dir', 'paper/data/l1/vmd')
    cmd = [PYTHON, 'analysis/extract_per_cluster_features.py', '--config', args.config, '--data-root', _l1_root(args, cfg), '--output', out,
           '--workers', str(getattr(args, 'workers', None) or l1.get('workers', 1)),
           '--mode', str(getattr(args, 'mode', None) or l1.get('mode', 'last')),
           '--vmd-dir', str(getattr(args, 'vmd_dir', None) or vmd_dir)]
    if getattr(args, 'n_last_frames', None) is not None:
        cmd += ['--n-last-frames', str(args.n_last_frames)]
    mf = getattr(args, 'max_frames', None) if getattr(args, 'max_frames', None) is not None else l1.get('max_frames')
    if mf is not None:
        cmd += ['--max-frames', str(mf)]
    if getattr(args, 'export_vmd', False) or l1.get('export_vmd', False):
        cmd += ['--export-vmd']
    if getattr(args, 'include_frame_column', False):
        cmd += ['--include-frame-column']
    if getattr(args, 'max_files', None) is not None:
        cmd += ['--max-files', str(args.max_files)]
    elif getattr(args, 'validate_only', False):
        cmd += ['--validate-only']
    else:
        cmd += ['--full-run']
    run(cmd)


def extract_l1(cfg, args):
    extract_l1_general(cfg, args)
    extract_l1_clusters(cfg, args)


def promote_l1_to_inputs(cfg):
    import shutil
    l1 = cfg.get('l1', {}) or {}
    mapping = [
        (ROOT / l1.get('outputs', {}).get('general_pickle', 'paper/data/l1/MAG2P_order_parameters_with_crystallinity.pickle'), ROOT / cfg['inputs']['crystallinity_pickle']),
        (ROOT / l1.get('outputs', {}).get('per_cluster_pickle', 'paper/data/l1/MAG2P_order_parameters_per_cluster.pickle'), ROOT / cfg['inputs']['topology_pickle']),
    ]
    existing = [dst for _, dst in mapping if dst.exists()]
    if existing:
        raise FileExistsError('Refusing to overwrite existing input pickles; use all-from-l1 without --promote-l1 to preserve them: ' + ', '.join(map(str, existing)))
    for src, dst in mapping:
        if not src.exists():
            raise FileNotFoundError(f'L1 output missing, cannot promote: {src}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f'promoted {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}')


def analyze_topology(cfg):
    run([PYTHON, 'analysis/export_topology_state.py', '--config', 'paper.yaml'])


def analyze_ablation(cfg):
    out = ROOT / cfg['outputs']['analysis_dir'] / 'ablation_k50'
    out.mkdir(parents=True, exist_ok=True)
    run([PYTHON, 'analysis/ML_diffusion_map_testing.py',
         '--k', str(cfg['k_main']),
         '--data-path', cfg['inputs']['crystallinity_pickle'],
         '--crystallinity-mode', cfg['ablation']['crystallinity_mode'],
         '--study', 'full-group-ablation',
         '--ablation-scope', cfg['ablation']['scope'],
         '--output-root', str(out)])


def analyze_recovery(cfg):
    cmd = [PYTHON, 'analysis/connectivity_recovery_study.py',
         '--ablation-root', str(ROOT / cfg['outputs']['analysis_dir'] / 'ablation_k50' / 'ablation'),
         '--data-path', cfg['inputs']['crystallinity_pickle'],
         '--topology-path', cfg['inputs']['topology_pickle'],
         '--scope', cfg['recovery']['scope'],
         '--output-name', cfg['recovery']['output_name']]
    expected = cfg.get('recovery',{}).get('expected_replicas')
    if expected is not None:
        cmd += ['--expected-replicas', str(expected)]
    run(cmd)


def sweep_k(cfg):
    run([PYTHON, 'analysis/run_k_sweep.py', '--config', 'paper.yaml'])


def build_tables(cfg):
    run([PYTHON, 'analysis/build_ablation_tables.py', '--config', 'paper.yaml'])


def plot(cfg, profile='paper'):
    run([PYTHON, 'plotting/plot_paper_figures.py', '--config', 'paper.yaml', '--profile', profile])
    sanitize(cfg)


def sanitize(cfg):
    run([PYTHON, 'analysis/sanitize_paths.py', '--config', 'paper.yaml'])


def clean(cfg):
    import shutil
    targets = [
        ROOT / cfg['outputs']['analysis_dir'],
        ROOT / cfg['outputs']['figures_dir'],
        ROOT / cfg['outputs']['tables_dir'],
        ROOT / cfg['outputs']['sweep_dir'],
    ]
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
            print(f'removed {t.relative_to(ROOT)}')
    # recreate skeleton dirs; keep inputs/golden
    for d in [cfg['outputs']['analysis_dir'], cfg['outputs']['figures_dir'], cfg['outputs']['tables_dir'], cfg['outputs']['sweep_dir']]:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    (ROOT / 'paper' / 'data' / 'golden').mkdir(parents=True, exist_ok=True)
    (ROOT / 'paper' / 'data' / 'inputs').mkdir(parents=True, exist_ok=True)
    print('clean done (inputs/golden kept)')


def cmd_all(cfg, profile='paper'):
    analyze_topology(cfg)
    analyze_ablation(cfg)
    analyze_recovery(cfg)
    sweep_k(cfg)
    build_tables(cfg)
    plot(cfg, profile)
    sanitize(cfg)


def cmd_all_from_l1(cfg, args):
    extract_l1(cfg, args)
    if getattr(args, 'promote_l1', False):
        promote_l1_to_inputs(cfg)
        import copy
        promoted_cfg = copy.deepcopy(cfg)
        promoted_cfg['inputs']['orientation_pickle'] = promoted_cfg['inputs']['crystallinity_pickle']
        promoted_cfg['inputs']['q4_pickle'] = promoted_cfg['inputs']['crystallinity_pickle']
        # Config-driven child scripts must receive the promoted input overlay too.
        analyze_topology_cfg(promoted_cfg)
        analyze_ablation_cfg(promoted_cfg)
        analyze_recovery_cfg(promoted_cfg)
        sweep_k_cfg(promoted_cfg)
        build_tables(promoted_cfg)
        plot_cfg(promoted_cfg, args.profile)
        sanitize(promoted_cfg)
    else:
        # run L2+ against L1 outputs directly by using a temp config overlay? simplest: promote to a temp inputs path not supported;
        # so we run with explicit paths by setting config in-memory.
        import copy
        cfg2 = copy.deepcopy(cfg)
        l1 = cfg2.get('l1', {}) or {}
        cfg2['inputs']['crystallinity_pickle'] = l1.get('outputs', {}).get('general_pickle', cfg2['inputs']['crystallinity_pickle'])
        cfg2['inputs']['topology_pickle'] = l1.get('outputs', {}).get('per_cluster_pickle', cfg2['inputs']['topology_pickle'])
        cfg2['inputs']['orientation_pickle'] = cfg2['inputs']['crystallinity_pickle']
        cfg2['inputs']['q4_pickle'] = cfg2['inputs']['crystallinity_pickle']
        # write temp config
        tmp = ROOT / 'paper' / 'data' / 'l1' / '_paper_l1.yaml'
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(cfg2))  # not yaml but our loader accepts via ast? no; write simple yaml
        # fallback: just call steps with overridden env by monkeypatching config file path not easy.
        # safest: promote only when requested; else run commands with explicit overrides where supported.
        analyze_topology_cfg(cfg2)
        analyze_ablation_cfg(cfg2)
        analyze_recovery_cfg(cfg2)
        sweep_k_cfg(cfg2)
        build_tables(cfg2)
        plot_cfg(cfg2, args.profile)
        sanitize(cfg2)


def analyze_topology_cfg(cfg):
    # export_topology_state reads config file path; for in-memory override write temp yaml-like json is risky.
    # Instead call script with explicit args where possible.
    out = ROOT / cfg['outputs']['analysis_dir'] / 'topology_state'
    out.mkdir(parents=True, exist_ok=True)
    # reuse existing script via temp config
    tmp = ROOT / cfg['outputs']['analysis_dir'] / '_cfg_tmp.yaml'
    tmp.parent.mkdir(parents=True, exist_ok=True)
    _write_yaml_like(tmp, cfg)
    run([PYTHON, 'analysis/export_topology_state.py', '--config', str(tmp.relative_to(ROOT))])


def analyze_ablation_cfg(cfg):
    out = ROOT / cfg['outputs']['analysis_dir'] / 'ablation_k50'
    out.mkdir(parents=True, exist_ok=True)
    run([PYTHON, 'analysis/ML_diffusion_map_testing.py',
         '--k', str(cfg['k_main']),
         '--data-path', str(ROOT / cfg['inputs']['crystallinity_pickle']) if not os.path.isabs(cfg['inputs']['crystallinity_pickle']) else cfg['inputs']['crystallinity_pickle'],
         '--crystallinity-mode', cfg['ablation']['crystallinity_mode'],
         '--study', 'full-group-ablation',
         '--ablation-scope', cfg['ablation']['scope'],
         '--output-root', str(out)])


def analyze_recovery_cfg(cfg):
    cmd = [PYTHON, 'analysis/connectivity_recovery_study.py',
         '--ablation-root', str(ROOT / cfg['outputs']['analysis_dir'] / 'ablation_k50' / 'ablation'),
         '--data-path', str(ROOT / cfg['inputs']['crystallinity_pickle']) if not os.path.isabs(cfg['inputs']['crystallinity_pickle']) else cfg['inputs']['crystallinity_pickle'],
         '--topology-path', str(ROOT / cfg['inputs']['topology_pickle']) if not os.path.isabs(cfg['inputs']['topology_pickle']) else cfg['inputs']['topology_pickle'],
         '--scope', cfg['recovery']['scope'],
         '--output-name', cfg['recovery']['output_name']]
    expected = cfg.get('recovery',{}).get('expected_replicas')
    if expected is not None:
        cmd += ['--expected-replicas', str(expected)]
    run(cmd)


def sweep_k_cfg(cfg):
    tmp = ROOT / cfg['outputs']['sweep_dir'] / '_cfg_tmp.yaml'
    tmp.parent.mkdir(parents=True, exist_ok=True)
    _write_yaml_like(tmp, cfg)
    run([PYTHON, 'analysis/run_k_sweep.py', '--config', str(tmp.relative_to(ROOT))])


def plot_cfg(cfg, profile='paper'):
    tmp = ROOT / cfg['outputs']['analysis_dir'] / '_cfg_tmp.yaml'
    tmp.parent.mkdir(parents=True, exist_ok=True)
    _write_yaml_like(tmp, cfg)
    run([PYTHON, 'plotting/plot_paper_figures.py', '--config', str(tmp.relative_to(ROOT)), '--profile', profile])
    sanitize(cfg)


def _write_yaml_like(path: Path, data):
    # minimal YAML emitter for this config shape
    def emit(obj, indent=0):
        sp = '  ' * indent
        if isinstance(obj, dict):
            lines=[]
            for k,v in obj.items():
                if isinstance(v, (dict,list)):
                    lines.append(f"{sp}{k}:")
                    lines.extend(emit(v, indent+1))
                else:
                    lines.append(f"{sp}{k}: {json.dumps(v) if isinstance(v,str) else v}")
            return lines
        if isinstance(obj, list):
            lines=[]
            for v in obj:
                if isinstance(v,(dict,list)):
                    lines.append(f"{sp}-")
                    lines.extend(emit(v, indent+1))
                else:
                    lines.append(f"{sp}- {json.dumps(v) if isinstance(v,str) else v}")
            return lines
        return [f"{sp}{json.dumps(obj) if isinstance(obj,str) else obj}"]
    path.write_text('\n'.join(emit(data)) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['analyze-topology','analyze-ablation','analyze-recovery','sweep-k','build-tables','plot','all','all-from-l1','extract-l1','extract-l1-general','extract-l1-clusters','verify','sanitize','clean'])
    p.add_argument('--config', default='paper.yaml')
    p.add_argument('--profile', default='paper')
    p.add_argument('--data-root', default=None)
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--max-files', type=int, default=None)
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--full-run', action='store_true')
    p.add_argument('--promote-l1', action='store_true', help='Copy L1 outputs into paper/data/inputs/ before L2+')
    p.add_argument('--mode', default=None)
    p.add_argument('--max-frames', type=int, default=None)
    p.add_argument('--n-last-frames', type=int, default=None)
    p.add_argument('--export-vmd', action='store_true')
    p.add_argument('--include-frame-column', action='store_true')
    p.add_argument('--vmd-dir', default=None)
    args = p.parse_args()
    cfg = load_config(ROOT / args.config)
    if args.command == 'analyze-topology': analyze_topology(cfg)
    elif args.command == 'analyze-ablation': analyze_ablation(cfg)
    elif args.command == 'analyze-recovery': analyze_recovery(cfg)
    elif args.command == 'sweep-k': sweep_k(cfg)
    elif args.command == 'build-tables': build_tables(cfg)
    elif args.command == 'plot': plot(cfg, args.profile)
    elif args.command == 'all': cmd_all(cfg, args.profile)
    elif args.command == 'extract-l1-general': extract_l1_general(cfg, args)
    elif args.command == 'extract-l1-clusters': extract_l1_clusters(cfg, args)
    elif args.command == 'extract-l1': extract_l1(cfg, args)
    elif args.command == 'all-from-l1': cmd_all_from_l1(cfg, args)
    elif args.command == 'verify': run([PYTHON, 'analysis/verify_outputs.py', '--config', args.config])
    elif args.command == 'sanitize': sanitize(cfg)
    elif args.command == 'clean': clean(cfg)

if __name__ == '__main__':
    main()
