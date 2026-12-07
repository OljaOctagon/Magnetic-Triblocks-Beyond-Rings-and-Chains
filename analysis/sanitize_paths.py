#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path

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

def sanitize_obj(obj, root: Path):
    root_s=str(root)
    if isinstance(obj, dict):
        return {k: sanitize_obj(v, root) for k,v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_obj(v, root) for v in obj]
    if isinstance(obj, str):
        s=obj
        if s.startswith(root_s + '/'):
            s=s[len(root_s)+1:]
        elif s==root_s:
            s='.'
        # also normalize accidental double prefixes
        return s
    return obj

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config', default='paper.yaml'); args=ap.parse_args()
    _=load_cfg(ROOT/args.config)
    import json
    changed=0
    for p in ROOT.rglob('*.json'):
        try:
            data=json.loads(p.read_text())
        except Exception:
            continue
        new=sanitize_obj(data, ROOT)
        old_txt=p.read_text()
        new_txt=json.dumps(new, indent=2, ensure_ascii=False) + '\n'
        if new_txt!=old_txt:
            p.write_text(new_txt)
            print(f'sanitized {p.relative_to(ROOT)}')
            changed+=1
    print(f'changed={changed}')

if __name__=='__main__':
    main()
