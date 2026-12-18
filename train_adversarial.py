"""
Adversarial debiasing for the ASAP 2.0 essay scorer.

A demographic adversary is attached to the pooled encoder output through a
gradient reversal layer. The scoring head trains normally; the encoder receives
the *negated* adversary gradient and is pushed toward a representation from
which the protected attribute cannot be recovered.

The success criterion is PROBE AUC moving toward 0.500, not bias range. Bias
range on this corpus sits inside the run-to-run variance of transformer
fine-tuning, so it cannot serve as an outcome measure. See the notebook cell
"Bias Mitigation - Adversarial Debiasing" for the argument.

This script therefore saves the pooled encoder output ("emb") alongside the
predictions. Without it the probe cannot be re-run on the debiased
representation and the experiment has no outcome measure at all.

Run on a GPU (Colab T4 is sufficient).

    python train_adversarial.py --model longformer --attr none  --seed 42
    python train_adversarial.py --model longformer --attr ell   --seed 42 --lambda-adv 1.0
    python train_adversarial.py --model longformer --attr joint --seed 42 --lambda-adv 1.0

--attr none is the CONTROL: identical recipe, adversary disabled. Every claim
is made against it, never against the headline fine-tune from
train_transformers.py, which used a different recipe.
"""

import argparse, json, os, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

# The split seed is FIXED and separate from the training seed. Varying it would
# change the test set and make runs incomparable.
SPLIT_SEED = 42

DEMOG_COLS = ['race_ethnicity', 'gender', 'economically_disadvantaged',
              'student_disability_status', 'ell_status']

MODELS = {
    'bert':       {'ckpt': 'bert-base-uncased',           'max_len': 512},
    'longformer': {'ckpt': 'allenai/longformer-base-4096', 'max_len': 1024},
}


# ─────────────────────────────────────────────────────────────────────
# Gradient reversal
# ─────────────────────────────────────────────────────────────────────
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd):
    return _GradReverse.apply(x, lambd)


# ─────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────
class AdversarialScorer(nn.Module):
    """Encoder -> (scoring head, adversary head behind gradient reversal)."""

    def __init__(self, ckpt, n_adv_classes, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(ckpt)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.scorer = nn.Linear(h, 1)
        # A single linear adversary is too weak: it can only remove linearly
        # decodable signal, and the probe in the notebook is itself linear, so a
        # linear adversary would produce a probe drop that says nothing about
        # the representation. Two layers give the adversary a fair chance.
        self.adversary = nn.Sequential(
            nn.Linear(h, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_adv_classes),
        ) if n_adv_classes > 1 else None

    def forward(self, input_ids, attention_mask, lambd=0.0):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean-pool over real tokens. CLS pooling on Longformer attends through
        # the global-attention token only and is a poorer summary here.
        mask = attention_mask.unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        score = self.scorer(self.drop(emb)).squeeze(-1)
        adv_logits = None
        if self.adversary is not None:
            adv_logits = self.adversary(grad_reverse(emb, lambd))
        return score, adv_logits, emb


# ─────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────
class EssayDS(Dataset):
    def __init__(self, texts, scores, adv_labels, tok, max_len):
        self.texts, self.scores = list(texts), np.asarray(scores, dtype=np.float32)
        self.adv = np.asarray(adv_labels, dtype=np.int64)
        self.tok, self.max_len = tok, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                       padding='max_length', return_tensors='pt')
        return {'input_ids': enc['input_ids'][0],
                'attention_mask': enc['attention_mask'][0],
                'score': torch.tensor(self.scores[i]),
                'adv': torch.tensor(self.adv[i])}


def build_adv_labels(demo, attr):
    """Return integer labels and a description. -1 marks rows the adversary ignores."""
    if attr == 'none':
        return np.zeros(len(demo), dtype=np.int64), 1, 'control (adversary disabled)'

    if attr == 'joint':
        # Joint strata over the two attributes the probe recovers most strongly.
        # Using all five would produce hundreds of sparse cells and an adversary
        # that cannot learn any of them.
        key = (demo['ell_status'].astype(str) + '|' +
               demo['student_disability_status'].astype(str))
    else:
        col = {'ell': 'ell_status', 'race': 'race_ethnicity', 'gender': 'gender',
               'econ': 'economically_disadvantaged',
               'disability': 'student_disability_status'}[attr]
        key = demo[col].astype(str)

    # 'Unknown' is a prompt artefact in this corpus, not a demographic group.
    # Training an adversary to predict it would teach the encoder to forget
    # which prompt the essay answers, which is score-relevant information.
    key = key.where(~key.str.contains('Unknown', na=False), other=np.nan)
    cats = sorted(key.dropna().unique())
    mapping = {c: i for i, c in enumerate(cats)}
    labels = key.map(mapping).fillna(-1).astype(np.int64).to_numpy()
    return labels, len(cats), f'{attr}: {len(cats)} classes, ' \
                              f'{(labels < 0).sum()} rows excluded (Unknown)'


# ─────────────────────────────────────────────────────────────────────
def qwk(y_true, y_pred):
    p = np.clip(np.rint(y_pred), 1, 6).astype(int)
    return cohen_kappa_score(np.asarray(y_true, dtype=int), p, weights='quadratic')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='longformer', choices=list(MODELS))
    ap.add_argument('--attr', default='none',
                    choices=['none', 'ell', 'race', 'gender', 'econ',
                             'disability', 'joint'])
    ap.add_argument('--csv', default='ASAP2_full.csv')
    ap.add_argument('--out', default='artifacts')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--lambda-adv', type=float, default=1.0,
                    help='adversary strength at full ramp')
    ap.add_argument('--warmup-adv-epochs', type=float, default=0.5,
                    help='train the adversary with lambda=0 first, so it is a real '
                         'adversary before the encoder starts fighting it')
    ap.add_argument('--seed', type=int, default=42, help='TRAINING seed only')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = MODELS[args.model]
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.csv)

    # ---- split: identical to the notebook, fixed SPLIT_SEED ----
    idx = np.arange(len(df))
    idx_train, idx_temp = train_test_split(
        idx, test_size=0.30, random_state=SPLIT_SEED, stratify=df.score)
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=SPLIT_SEED,
        stratify=df.score.iloc[idx_temp])

    demo = df[DEMOG_COLS]
    adv_all, n_cls, adv_desc = build_adv_labels(demo, args.attr)
    print(f'Adversary: {adv_desc}')

    tok = AutoTokenizer.from_pretrained(cfg['ckpt'])
    text = df.clean_text if 'clean_text' in df.columns else df.full_text
    y = df.score.to_numpy()

    ds = {k: EssayDS(text.iloc[i], y[i], adv_all[i], tok, cfg['max_len'])
          for k, i in [('train', idx_train), ('val', idx_val), ('test', idx_test)]}
    dl = {k: DataLoader(v, batch_size=args.batch_size, shuffle=(k == 'train'),
                        num_workers=2, pin_memory=True) for k, v in ds.items()}

    model = AdversarialScorer(cfg['ckpt'], n_cls).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(dl['train']) / args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == 'cuda'))

    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    warm_steps = args.warmup_adv_epochs * len(dl['train'])
    gstep = 0
    history = []

    for ep in range(args.epochs):
        model.train()
        adv_correct = adv_total = 0
        for step, b in enumerate(dl['train']):
            ids = b['input_ids'].to(dev); am = b['attention_mask'].to(dev)
            sc = b['score'].to(dev); av = b['adv'].to(dev)

            # Ramp lambda from 0. Enabling reversal on an untrained adversary
            # sends noise into the encoder and is the usual reason this method
            # "does not work".
            if gstep < warm_steps or args.attr == 'none':
                lambd = 0.0
            else:
                p = (gstep - warm_steps) / max(steps * args.grad_accum - warm_steps, 1)
                lambd = args.lambda_adv * (2 / (1 + math.exp(-10 * p)) - 1)

            with torch.cuda.amp.autocast(enabled=(dev == 'cuda')):
                pred, adv_logits, _ = model(ids, am, lambd)
                loss = mse(pred, sc)
                if adv_logits is not None and (av >= 0).any():
                    loss = loss + ce(adv_logits, av)

            scaler.scale(loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()

            if adv_logits is not None:
                m = av >= 0
                if m.any():
                    adv_correct += (adv_logits[m].argmax(-1) == av[m]).sum().item()
                    adv_total += int(m.sum())
            gstep += 1

        # ---- eval ----
        model.eval()
        preds, embs = [], []
        with torch.no_grad():
            for b in dl['val']:
                with torch.cuda.amp.autocast(enabled=(dev == 'cuda')):
                    p, _, _ = model(b['input_ids'].to(dev), b['attention_mask'].to(dev))
                preds.append(p.float().cpu().numpy())
        vq = qwk(y[idx_val], np.concatenate(preds))
        adv_acc = adv_correct / adv_total if adv_total else float('nan')
        print(f'epoch {ep+1}: val QWK {vq:.4f} | lambda {lambd:.3f} | '
              f'adversary train acc {adv_acc:.3f}')
        history.append({'epoch': ep + 1, 'val_qwk': vq, 'lambda': lambd,
                        'adv_train_acc': adv_acc})

    # ---- test: predictions AND embeddings, both needed downstream ----
    model.eval()
    preds, embs = [], []
    with torch.no_grad():
        for b in dl['test']:
            with torch.cuda.amp.autocast(enabled=(dev == 'cuda')):
                p, _, e = model(b['input_ids'].to(dev), b['attention_mask'].to(dev))
            preds.append(p.float().cpu().numpy())
            embs.append(e.float().cpu().numpy())
    pred_test = np.concatenate(preds)
    emb_test = np.concatenate(embs)
    tq = qwk(y[idx_test], pred_test)

    # Validation predictions too, so calibrate.py never has to touch the test split.
    preds_v = []
    with torch.no_grad():
        for b in dl['val']:
            with torch.cuda.amp.autocast(enabled=(dev == 'cuda')):
                p, _, _ = model(b['input_ids'].to(dev), b['attention_mask'].to(dev))
            preds_v.append(p.float().cpu().numpy())
    pred_val = np.concatenate(preds_v)

    tag = f'{args.model}_adv_{args.attr}'
    if args.seed != 42:
        tag += f'_s{args.seed}'

    np.savez(os.path.join(args.out, f'preds_{tag}.npz'),
             pred=pred_test, emb=emb_test, idx_test=idx_test)
    np.savez(os.path.join(args.out, f'preds_{tag}_val.npz'),
             pred=pred_val, idx_val=idx_val)
    json.dump({'model': args.model, 'attr': args.attr, 'seed': args.seed,
               'split_seed': SPLIT_SEED, 'lambda_adv': args.lambda_adv,
               'adversary_classes': n_cls, 'adversary_desc': adv_desc,
               'max_length': cfg['max_len'], 'epochs': args.epochs,
               'test_qwk': float(tq), 'history': history},
              open(os.path.join(args.out, f'meta_{tag}.json'), 'w'), indent=2)

    print(f'\ntest QWK {tq:.4f}  ->  {args.out}/preds_{tag}.npz')
    if args.attr != 'none' and history[-1]['adv_train_acc'] < 0.55:
        print('WARNING: the adversary never learned to predict the attribute. '
              'A probe drop from this run means nothing. Raise --lambda-adv or '
              '--warmup-adv-epochs and re-run before drawing any conclusion.')


if __name__ == '__main__':
    main()
