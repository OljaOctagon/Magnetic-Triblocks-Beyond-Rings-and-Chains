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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['analyze-topology','analyze-ablation','analyze-recovery','sweep-k','build-tables','plot','all','verify','sanitize','clean'])
    p.add_argument('--config', default='paper.yaml')
    p.add_argument('--profile', default='paper')
    args = p.parse_args()
    cfg = load_config(ROOT / args.config)
    if args.command == 'analyze-topology': analyze_topology(cfg)
    elif args.command == 'analyze-ablation': analyze_ablation(cfg)
    elif args.command == 'analyze-recovery': analyze_recovery(cfg)
    elif args.command == 'sweep-k': sweep_k(cfg)
    elif args.command == 'build-tables': build_tables(cfg)
    elif args.command == 'plot': plot(cfg, args.profile)
    elif args.command == 'all': cmd_all(cfg, args.profile)
    elif args.command == 'verify': run([PYTHON, 'analysis/verify_outputs.py', '--config', args.config])
    elif args.command == 'sanitize': sanitize(cfg)
    elif args.command == 'clean': clean(cfg)

if __name__ == '__main__':
    main()
