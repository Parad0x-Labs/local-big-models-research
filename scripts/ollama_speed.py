#!/usr/bin/env python3
"""Measure installed Ollama models through the local Ollama API.
Usage: [OLLAMA_SPEED_NUM_CTX=8192] python3 ollama_speed.py <model> [model ...]
Per model: 3 runs x 2 reference prompts, num_predict 600, temperature 0, thinking off where supported; tok/s from
eval_count / eval_duration; /api/ps size and size_vram (GPU vs CPU split) while loaded. Results: ollama-speed.json."""
import json, time, urllib.request, sys, os
API = 'http://localhost:11434'
PROMPTS = {'radio': 'A detailed field guide to amateur radio for beginners: licensing, choosing a first transceiver, antennas for small yards, propagation and the solar cycle, operating etiquette, logging, and building a simple dipole step by step.',
           'hydro': 'Field manual for a small hydroelectric scheme. Walk through site survey and head measurement, flow duration curves, penstock sizing and friction losses, turbine choice between Pelton, Turgo and crossflow, generator and load controller, grid or battery connection, fish passage and permitting, and an annual maintenance checklist.'}
MODELS = sys.argv[1:] or ['qwen3.5:35b-a3b', 'qwen3:30b-a3b']
NUM_CTX = int(os.getenv('OLLAMA_SPEED_NUM_CTX', '0'))   # 0 = Ollama's own default
TAG = os.getenv('OLLAMA_SPEED_TAG', '')
def call(path, body=None, timeout=int(os.getenv('OLLAMA_SPEED_TIMEOUT', '1800'))):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
out = {'ollama_version': call('/api/version')['version'], 'runs': {}}
for m in MODELS:
    rows = []
    for rep in range(3):
        for name, p in PROMPTS.items():
            body = {'model': m, 'prompt': p, 'stream': False, 'think': False, 'options': dict({'num_predict': 600, 'temperature': 0, 'seed': 1}, **({'num_ctx': NUM_CTX} if NUM_CTX else {}))}
            try:
                r = call('/api/generate', body)
            except Exception as e:
                body.pop('think'); r = call('/api/generate', body)
            ps = call('/api/ps')['models']
            mm = [x for x in ps if x.get('name', '').startswith(m.split(':')[0])]
            row = {'rep': rep, 'prompt': name, 'eval_count': r.get('eval_count'), 'eval_tok_s': round(r['eval_count'] / (r['eval_duration'] / 1e9), 2),
                   'prompt_eval_tok_s': round(r.get('prompt_eval_count', 0) / max(r.get('prompt_eval_duration', 1) / 1e9, 1e-9), 1),
                   'load_s': round(r.get('load_duration', 0) / 1e9, 2),
                   'size_GiB': round(mm[0]['size'] / 2 ** 30, 2) if mm else None, 'size_vram_GiB': round(mm[0]['size_vram'] / 2 ** 30, 2) if mm else None, 'context_length': mm[0].get('context_length') if mm else None}
            rows.append(row); print(m, row, flush=True)
    out['runs'][m] = rows
    call('/api/generate', {'model': m, 'keep_alive': 0})   # unload before the next model / next test
    out.setdefault('summary', {})[m] = {'median_eval_tok_s': sorted(r['eval_tok_s'] for r in rows)[len(rows) // 2],
                                        'size_GiB': rows[-1]['size_GiB'], 'size_vram_GiB': rows[-1]['size_vram_GiB']}
json.dump(out, open(f'ollama-speed{TAG}.json', 'w'), indent=1)
print(json.dumps(out['summary'], indent=1))
