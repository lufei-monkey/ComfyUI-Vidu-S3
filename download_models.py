"""Explicit selective download; does not download full 821GB Vidu repository."""
import argparse
from pathlib import Path
from common import VARIANTS,model_specs
from huggingface_hub import snapshot_download
p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--variant',choices=VARIANTS,default='editing-mini-int8'); a=p.parse_args()
patterns={}
for _,repo,pattern in model_specs(a.variant):
    patterns.setdefault(repo,[]).append(pattern)
    if '*' in pattern:
        parent=pattern.rsplit('/',1)[0]+'/' if '/' in pattern else ''
        patterns[repo].extend([parent+'*.json'])
patterns['google/t5gemma-9b-9b-prefixlm-it']+=['*.model','*.txt','tokenizer*','*.jinja']
for repo,include in patterns.items():
    print(repo,include,flush=True)
    snapshot_download(repo_id=repo,local_dir=str(Path(a.root)/repo),allow_patterns=include)
