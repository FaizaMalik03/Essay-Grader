"""
train_bert_factorial.py - Do fairness and privacy interventions interact?

The question
------------
Sample reweighting and differential privacy are normally evaluated separately
and assumed to compose additively. They may not, because their mechanisms act
on the same quantity in opposite directions.

  Reweighting raises the loss contribution of under-represented groups, so
  their gradients count for more.

  DP-SGD clips every per-example gradient to a fixed L2 norm before adding
  noise. Examples the model fits poorly produce large gradients and are clipped
  hardest, and those examples concentrate in minority subgroups (Bagdasaryan
  et al., 2019).

So one mechanism amplifies minority gradients and the other truncates them. A
weighted example whose gradient exceeds the clipping threshold has its weight
partially discarded: clipping caps influence regardless of how important the
loss says that example is.

Three outcomes are possible, and all are informative. The interventions may
CANCEL (reweighting restores what clipping removes), COMPOUND (reweighting
amplifies noisy minority gradients and both get worse), or show NO INTERACTION
(the additive assumption holds).

The design
----------
A 2x2 factorial, everything else held identical:

    A  --scheme none  --eps none     no intervention
    B  --scheme joint --eps none     reweighting only
    C  --scheme none  --eps 1        privacy only
    D  --scheme joint --eps 1        both

The interaction term is (D - C) - (B - A), computed on QWK and on
group-conditional bias range. Zero means the effects are additive.

Learning rates differ by arm and this is deliberate: DP-SGD clips gradients to
unit norm before adding noise, which reduces the effective step size while also
stabilising optimisation. At the DP rate an unclipped model diverges; at the
non-private rate the DP runs underfit. A shared rate would confound the effect
of privacy with a poorly chosen optimisation setting for one arm.

Usage (Colab T4, roughly 30-40 min per run):

    python train_bert_factorial.py --scheme none  --eps none --lr 2e-4
    python train_bert_factorial.py --scheme joint --eps none --lr 2e-4
    python train_bert_factorial.py --scheme none  --eps 1    --lr 2e-3
    python train_bert_factorial.py --scheme joint --eps 1    --lr 2e-3
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

SPLIT_SEED = 42
CHECKPOINT = "bert-base-uncased"
DEMOG = ["race_ethnicity", "gender", "economically_disadvantaged",
         "student_disability_status", "ell_status"]


def make_weights(data, cap=10.0):
    """Inverse-frequency weights, identical to the classical experiment."""
    key = (data.astype(str).agg("|".join, axis=1)
           if isinstance(data, pd.DataFrame) else data.astype(str))
    counts = key.value_counts()
    w = key.map(lambda k: len(key) / (len(counts) * counts[k])).to_numpy()
    w = np.clip(w, None, cap)
    return w / w.mean(), len(counts)


class EssayDataset(Dataset):
    def __init__(self, texts, scores, weights, tok, max_length):
        self.enc = tok(list(texts), truncation=True, padding="max_length",
                       max_length=max_length, return_tensors="pt")
        self.labels = torch.tensor(np.asarray(scores), dtype=torch.float32)
        self.weights = torch.tensor(np.asarray(weights), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        item["weight"] = self.weights[i]
        return item


def qwk(y_true, y_pred, lo=1, hi=6):
    p = np.clip(np.round(y_pred), lo, hi).astype(int)
    t = np.clip(np.round(y_true), lo, hi).astype(int)
    return cohen_kappa_score(t, p, weights="quadratic")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()
                 if k not in ("labels", "weight")}
        out.append(model(**batch).logits.squeeze(-1).float().cpu().numpy())
    model.train()
    return np.concatenate([np.atleast_1d(o) for o in out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["none", "ell", "joint"], required=True)
    ap.add_argument("--eps", default="none")
    ap.add_argument("--csv", default="data/ASAP_2_Final_github_train.csv")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_physical_batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None,
                    help="defaults to 2e-3 with DP, 2e-4 without")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="scoring_service/artifacts")
    args = ap.parse_args()

    private = args.eps.lower() != "none"
    if args.lr is None:
        args.lr = 2e-3 if private else 2e-4

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("ERROR: no GPU. Runtime > Change runtime type > T4 GPU.")
    torch.manual_seed(args.seed)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    df = pd.read_csv(args.csv, usecols=["score", "full_text"] + DEMOG)
    df = df[df.full_text.astype(str).str.len() > 50].reset_index(drop=True)
    for c in DEMOG:
        df[c] = df[c].fillna("Unknown")

    idx = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30,
                                       random_state=SPLIT_SEED, stratify=df.score)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50,
                                      random_state=SPLIT_SEED,
                                      stratify=df.score.iloc[idx_tmp])
    y_test = df.score.iloc[idx_te].to_numpy()

    demo_tr = df[DEMOG].iloc[idx_tr].reset_index(drop=True)
    if args.scheme == "none":
        w_train, n_strata = np.ones(len(idx_tr)), 0
    elif args.scheme == "ell":
        w_train, n_strata = make_weights(demo_tr["ell_status"])
    else:
        w_train, n_strata = make_weights(demo_tr[DEMOG])

    print(f"Cell: scheme={args.scheme}  eps={args.eps}  lr={args.lr}")
    print(f"  reweighting: {n_strata} strata | "
          f"weights {w_train.min():.2f}-{w_train.max():.2f}")

    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    base = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT, num_labels=1, problem_type="regression")
    model = get_peft_model(base, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
        target_modules=["query", "value"], modules_to_save=["classifier"],
        task_type="SEQ_CLS")).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable parameters: {trainable:,}")

    ds_tr = EssayDataset(df.full_text.iloc[idx_tr], df.score.iloc[idx_tr],
                         w_train, tok, args.max_length)
    ds_te = EssayDataset(df.full_text.iloc[idx_te], y_test,
                         np.ones(len(idx_te)), tok, args.max_length)
    train_loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(ds_te, batch_size=args.batch_size * 2, shuffle=False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)

    delta = 1 / (2 * len(idx_tr))
    privacy_engine = None
    if private:
        from opacus import PrivacyEngine
        from opacus.validators import ModuleValidator
        if ModuleValidator.validate(model, strict=False):
            model = ModuleValidator.fix(model).to(device)
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=args.lr)
        privacy_engine = PrivacyEngine(accountant="rdp")
        model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
            module=model, optimizer=optimizer, data_loader=train_loader,
            target_epsilon=float(args.eps), target_delta=delta,
            epochs=args.epochs, max_grad_norm=args.clip)
        print(f"  DP-SGD | delta={delta:.2e} | "
              f"noise={optimizer.noise_multiplier:.4f} | clip={args.clip}")

    def run_epoch(loader, ep):
        total, n = 0.0, 0
        for step, batch in enumerate(loader):
            weights = batch.pop("weight").to(device)
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            preds = model(**batch).logits.squeeze(-1)
            # Per-example weighting inside the loss. Under DP-SGD the weight is
            # applied BEFORE clipping, so an upweighted example whose gradient
            # exceeds the threshold has part of its weight discarded - which is
            # precisely the interaction this experiment measures.
            loss = (weights * (preds - labels) ** 2).mean()
            loss.backward()
            optimizer.step()
            total += loss.item(); n += 1
            if step % 200 == 0:
                print(f"    epoch {ep} step {step:4d}  loss {loss.item():.4f}",
                      flush=True)
        return total / max(n, 1)

    model.train()
    for ep in range(1, args.epochs + 1):
        if private:
            from opacus.utils.batch_memory_manager import BatchMemoryManager
            with BatchMemoryManager(data_loader=train_loader,
                                    max_physical_batch_size=args.max_physical_batch,
                                    optimizer=optimizer) as loader:
                avg = run_epoch(loader, ep)
        else:
            avg = run_epoch(train_loader, ep)
        msg = f"  epoch {ep} mean loss {avg:.4f}"
        if private:
            msg += f" | eps so far {privacy_engine.get_epsilon(delta):.3f}"
        print(msg, flush=True)

    pred = predict(model, test_loader, device)
    score = qwk(y_test, pred)
    rmse = float(np.sqrt(((pred - y_test) ** 2).mean()))
    eps_final = privacy_engine.get_epsilon(delta) if private else None

    print()
    print("=" * 58)
    print(f"scheme={args.scheme}  eps={eps_final if private else 'inf'}")
    print(f"test QWK  : {score:.4f}")
    print(f"test RMSE : {rmse:.4f}")
    print("=" * 58)

    tag = f"{args.scheme}_{'eps' + args.eps if private else 'nodp'}"
    np.savez(out / f"preds_bert_fx_{tag}.npz",
             pred=pred, y_true=y_test, idx_test=idx_te)
    (out / f"meta_bert_fx_{tag}.json").write_text(json.dumps({
        "scheme": args.scheme, "n_strata": int(n_strata),
        "private": private,
        "target_epsilon": None if not private else float(args.eps),
        "achieved_epsilon": None if not private else float(eps_final),
        "delta": delta, "lr": args.lr, "max_grad_norm": args.clip,
        "trainable_params": int(trainable), "epochs": args.epochs,
        "split_seed": SPLIT_SEED, "training_seed": args.seed,
        "test_qwk": float(score), "test_rmse": rmse,
    }, indent=2))
    print(f"Saved: preds_bert_fx_{tag}.npz")


if __name__ == "__main__":
    main()
