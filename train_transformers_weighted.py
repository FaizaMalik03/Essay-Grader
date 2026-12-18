"""
train_transformers_weighted.py - Reweighted transformer fine-tuning.

Why this exists
---------------
Sample reweighting was originally evaluated on Gradient Boosting only, because
scikit-learn accepts `sample_weight` directly in `.fit()` while HuggingFace's
Trainer computes the loss internally. That made the mitigation chapter test an
intervention on a model that is not the one deployed.

This script closes that gap. It subclasses Trainer to apply per-example weights
inside the MSE loss, so the same reweighting schemes used on Gradient Boosting
can be applied to BERT and compared like for like.

Run on a GPU (Colab T4, ~40 min per run):

    python train_transformers_weighted.py --model bert --scheme none
    python train_transformers_weighted.py --model bert --scheme ell
    python train_transformers_weighted.py --model bert --scheme joint

`--scheme none` reproduces the unweighted baseline under identical conditions,
which matters: comparing a weighted run against your original run would confound
reweighting with any incidental difference between the two training jobs.

Outputs:
    artifacts/preds_<model>_rw_<scheme>.npz
    artifacts/meta_<model>_rw_<scheme>.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

MODELS = {"bert": "bert-base-uncased", "deberta": "microsoft/deberta-v3-base"}
DEMOG = ["race_ethnicity", "gender", "economically_disadvantaged",
         "student_disability_status", "ell_status"]
SEED = 42


# ── Weighting schemes (identical logic to the notebook's make_weights) ──────
def make_weights(data, cap=10.0):
    key = (data.astype(str).agg("|".join, axis=1)
           if isinstance(data, pd.DataFrame) else data.astype(str))
    counts = key.value_counts()
    w = key.map(lambda k: len(key) / (len(counts) * counts[k])).to_numpy()
    w = np.clip(w, None, cap)
    return w / w.mean(), len(counts)


class EssayDataset(Dataset):
    def __init__(self, texts, scores, weights, tokenizer, max_length):
        self.enc = tokenizer(list(texts), truncation=True, padding="max_length",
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


class WeightedTrainer(Trainer):
    """Applies per-example weights inside the MSE loss.

    The default Trainer averages the squared error uniformly. Here each
    example's error is scaled by its weight before averaging, which is the
    direct analogue of sklearn's `sample_weight`.
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        weights = inputs.pop("weight")
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        preds = outputs.logits.squeeze(-1)
        loss = (weights * (preds - labels) ** 2).mean()
        return (loss, outputs) if return_outputs else loss


def qwk(y_true, y_pred, lo=1, hi=6):
    from sklearn.metrics import cohen_kappa_score
    p = np.clip(np.round(y_pred), lo, hi).astype(int)
    t = np.clip(np.round(y_true), lo, hi).astype(int)
    return cohen_kappa_score(t, p, weights="quadratic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="bert")
    ap.add_argument("--scheme", choices=["none", "ell", "joint"], required=True)
    ap.add_argument("--csv", default="data/ASAP_2_Final_github_train.csv")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="scoring_service/artifacts")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = MODELS[args.model]

    df = pd.read_csv(args.csv, usecols=["score", "full_text"] + DEMOG)
    df = df[df.full_text.astype(str).str.len() > 50].reset_index(drop=True)
    for c in DEMOG:
        df[c] = df[c].fillna("Unknown")

    # Identical split to the notebook: same seed, proportions, stratify key
    idx = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30, random_state=SEED,
                                       stratify=df.score)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=SEED,
                                      stratify=df.score.iloc[idx_tmp])

    # Weights computed on the TRAINING split only
    demo_train = df[DEMOG].iloc[idx_tr].reset_index(drop=True)
    if args.scheme == "none":
        w_train, n_strata = np.ones(len(idx_tr)), 0
    elif args.scheme == "ell":
        w_train, n_strata = make_weights(demo_train["ell_status"])
    else:
        w_train, n_strata = make_weights(demo_train[DEMOG])

    print(f"Scheme: {args.scheme} | strata: {n_strata} | "
          f"weights {w_train.min():.2f}-{w_train.max():.2f}")

    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=1, problem_type="regression")

    ds = {
        "train": EssayDataset(df.full_text.iloc[idx_tr], df.score.iloc[idx_tr],
                              w_train, tok, args.max_length),
        # Validation and test are unweighted - evaluation must not be reweighted
        "val": EssayDataset(df.full_text.iloc[idx_va], df.score.iloc[idx_va],
                            np.ones(len(idx_va)), tok, args.max_length),
        "test": EssayDataset(df.full_text.iloc[idx_te], df.score.iloc[idx_te],
                             np.ones(len(idx_te)), tok, args.max_length),
    }

    trainer = WeightedTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"./tmp_{args.model}_rw_{args.scheme}",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size * 2,
            learning_rate=args.lr,
            warmup_ratio=0.1,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            fp16=torch.cuda.is_available(),
            logging_steps=100,
            seed=SEED,
            report_to="none",
            label_names=["labels"],
            remove_unused_columns=False,
        ),
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
    )
    trainer.train()

    pred = trainer.predict(ds["test"]).predictions.squeeze()
    y_test = df.score.iloc[idx_te].to_numpy()
    score = qwk(y_test, pred)
    print(f"\n[{args.model} / {args.scheme}] test QWK = {score:.4f}")

    tag = f"{args.model}_rw_{args.scheme}"
    np.savez(out / f"preds_{tag}.npz",
             pred=pred, y_true=y_test, idx_test=idx_te)
    (out / f"meta_{tag}.json").write_text(json.dumps({
        "checkpoint": checkpoint, "scheme": args.scheme,
        "n_strata": int(n_strata),
        "weight_min": float(w_train.min()), "weight_max": float(w_train.max()),
        "epochs": args.epochs, "test_qwk": float(score),
    }, indent=2))
    print(f"Saved: preds_{tag}.npz")


if __name__ == "__main__":
    main()
