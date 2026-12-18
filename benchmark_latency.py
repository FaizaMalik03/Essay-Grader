"""Inference latency and memory: BERT vs Longformer on one GPU.

Uses the pretrained checkpoints with a regression head, because inference cost depends on the
architecture and the input length and not on the trained weights.
Setup used in the paper: Tesla T4, fp32, batch size 1, 100 random essays, 5 warm-up passes.
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

META = json.load(open('scoring_service/artifacts/meta_longformer.json'))
CKPT = {'bert': 'bert-base-uncased',
        'longformer': META.get('checkpoint', 'allenai/longformer-base-4096')}
MAXLEN = {'bert': 512, 'longformer': 1024}
TEXTS = (pd.read_csv('data/ASAP_2_Final_github_train.csv')
         .full_text.sample(100, random_state=0).tolist())
DEV = 'cuda'

for name in ['bert', 'longformer']:
    tok = AutoTokenizer.from_pretrained(CKPT[name])
    model = AutoModelForSequenceClassification.from_pretrained(CKPT[name], num_labels=1).to(DEV).eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for t in TEXTS[:5]:  # warm-up
        with torch.no_grad():
            model(**tok(t, truncation=True, max_length=MAXLEN[name], return_tensors='pt').to(DEV))
    times, n_tokens = [], []
    for t in TEXTS:
        enc = tok(t, truncation=True, max_length=MAXLEN[name], return_tensors='pt').to(DEV)
        n_tokens.append(enc['input_ids'].shape[1])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(**enc)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'{name:10s} mean {np.mean(times):7.1f} ms | median {np.median(times):7.1f} | '
          f'p95 {np.percentile(times, 95):7.1f} | peak GPU {torch.cuda.max_memory_allocated() / 1e6:6.0f} MB | '
          f'{params:5.0f}M params | mean tokens {np.mean(n_tokens):.0f}')
    del model
    torch.cuda.empty_cache()
