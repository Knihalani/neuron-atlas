"""Writes tests/reference.json and tests/fixtures from PyTorch, for the tiny models in tests/helpers.ts.

Usage: npx tsx scripts/export-fixtures.ts <folder> && python scripts/make-reference.py <folder>
Needs torch, transformers and safetensors.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

folder = Path(sys.argv[1])
out = {}
for path in sorted(p for p in folder.iterdir() if p.is_dir()):
    settings = json.loads((path / 'config.json').read_text())
    if settings['model_type'] == 'gpt_neo':
        settings['attention_types'] = [[['global'], 2]]
        (path / 'config.json').write_text(json.dumps(settings))
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation='eager').eval()
    seen = []
    for name, module in model.named_modules():
        if name.rsplit('.', 1)[-1] in ('dense_4h_to_h', 'down_proj', 'fc2') or name.endswith('mlp.c_proj'):
            module.register_forward_pre_hook(lambda _, args: seen.append(args[0].reshape(-1, args[0].shape[-1])[-1].tolist()))
    with torch.no_grad():
        model(torch.tensor([[3, 7, 1, 12, 5]]))
    out[path.name] = [round(value, 7) for layer in seen for value in layer]
    if path.name == 'opt':
        state = {name: value.clone() for name, value in model.state_dict().items() if name != 'lm_head.weight'}
        Path('tests/fixtures').mkdir(exist_ok=True)
        torch.save(state, 'tests/fixtures/new.bin')
        torch.save(state, 'tests/fixtures/old.bin', _use_new_zipfile_serialization=False)
Path('tests/reference.json').write_text(json.dumps(out))
print({name: len(values) for name, values in out.items()})
