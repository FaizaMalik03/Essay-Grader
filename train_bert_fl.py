"""
train_bert_fl.py - Federated fine-tuning of BERT across synthetic-profile schools.

Why the schools are built differently here
------------------------------------------
The synthetic generator used elsewhere in this project produces 310-dimension
feature vectors. A transformer cannot consume those - it needs text. Real
essays are therefore ASSIGNED to schools matching the composition profiles the
generator produces (ELL share from roughly 4% to 38%, and a corresponding
attainment gradient).

The client structure is identical to the synthetic simulation; only the source
of the essay content differs. This is stated explicitly rather than glossed:
these are real essays partitioned by composition, not generated ones.

Why LoRA
--------
FedAvg averages model parameters every round. Averaging 110 million parameters
across seven clients for thirty rounds is roughly 92 GB of communication and
many hours of compute. LoRA trains ~300k adapter parameters with the base model
frozen, so only the adapters are averaged - three orders of magnitude less to
communicate, and the pretrained weights are shared by construction.

The base model is held in memory across all rounds and clients; only adapter
tensors are swapped. This avoids reloading 440 MB seventy times.

Usage (Colab T4, roughly 25-40 min):

    python train_bert_fl.py --mode federated  --rounds 10
    python train_bert_fl.py --mode centralised --rounds 10

Both must be run: the centralised arm is the baseline federation is compared
against, and it uses identical LoRA settings so the comparison isolates the
effect of federating rather than of using adapters.

NOTE ON SEQUENCE LENGTH: default max_length is 256, not the 512 used for the
main transformer results, because federated training repeats the forward pass
many times over. Results are therefore internally comparable (federated vs
centralised) but NOT comparable to the headline BERT figures.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

SPLIT_SEED = 42
CHECKPOINT = "bert-base-uncased"

# Composition profiles taken from the synthetic schools in the notebook.
# (target ELL share, score tilt) - school 1 is low-ELL/low-attainment,
# school 7 is high-ELL/high-attainment.
SCHOOL_PROFILES = [
    (0.036, -0.60), (0.114, -0.30), (0.208, 0.00), (0.298, 0.30), (0.379, 0.60),
]


class EssayDataset(Dataset):
    def __init__(self, texts, scores, tok, max_length):
        self.enc = tok(list(texts), truncation=True, padding="max_length",
                       max_length=max_length, return_tensors="pt")
        self.labels = torch.tensor(np.asarray(scores), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return ({k: v[i] for k, v in self.enc.items()}, self.labels[i])


def qwk(y_true, y_pred, lo=1, hi=6):
    p = np.clip(np.round(y_pred), lo, hi).astype(int)
    t = np.clip(np.round(y_true), lo, hi).astype(int)
    return cohen_kappa_score(t, p, weights="quadratic")


def build_schools(df, rows, school_size, seed=42):
    """Assign real essays to schools with BOTH kinds of heterogeneity.

    Schools can differ from one another in two distinct ways, and only the
    second makes federated learning genuinely hard.

    *Composition* - which students a school contains. Varied here through ELL
    share, following the synthetic school profiles.

    *Concept drift* - what "good writing" looks like at that school. Different
    assignments elicit different vocabulary, typical length and argument
    structure, so the mapping from essay features to score genuinely differs.
    A model trained at one school transfers poorly to another.

    Composition alone leaves every school learning the same underlying rule
    from a different sample, which averaging recovers easily. Each school is
    therefore built primarily from **one essay prompt**, which supplies the
    drift, with ELL composition skewed within it.
    """
    rng = np.random.default_rng(seed)
    sub = df.iloc[rows]

    # Prompts are assigned to schools in ascending order of their own ELL share,
    # so the composition targets and the topic slices reinforce rather than fight
    # each other. Assigning arbitrarily collapses the achievable ELL spread to
    # about 12 percentage points, because several prompts contain too few ELL
    # students to reach the higher targets.
    if "prompt_name" in sub.columns:
        by_ell = (sub.groupby("prompt_name")
                  .apply(lambda g: (g.ell_status == "Yes").mean(), include_groups=False)
                  .sort_values())
        # When there are fewer schools than prompts, select prompts spread
        # evenly across the ELL range rather than taking the first few. Taking
        # the lowest five of seven collapses the achievable ELL spread from
        # about 35 percentage points to 10.
        n_p = len(by_ell)
        pick = np.unique(np.linspace(0, n_p - 1, min(len(SCHOOL_PROFILES), n_p)).round().astype(int))
        prompts = [by_ell.index[i] for i in pick]
    else:
        prompts = []

    schools = {}
    for k, (ell_target, tilt) in enumerate(SCHOOL_PROFILES):
        n_k = int(school_size)

        # Primary slice: one prompt per school, supplying the concept drift
        if prompts:
            pool = rows[(sub.prompt_name == prompts[k % len(prompts)]).to_numpy()]
        else:
            pool = rows

        pool_sub = df.iloc[pool]
        yes = pool[(pool_sub.ell_status == "Yes").to_numpy()]
        oth = pool[(pool_sub.ell_status != "Yes").to_numpy()]
        rng.shuffle(yes); rng.shuffle(oth)

        # Composition skew: target ELL share within the school's own prompt
        n_yes = min(int(n_k * ell_target), len(yes))
        n_oth = min(n_k - n_yes, len(oth))

        # Attainment tilt applied to the non-ELL portion
        if len(oth) > n_oth > 0:
            sc = df.score.to_numpy()[oth]
            w = np.exp(tilt * (sc - sc.mean())); w = w / w.sum()
            chosen = rng.choice(oth, size=n_oth, replace=False, p=w)
        else:
            chosen = oth[:n_oth]

        schools[f"school_{k+1}"] = np.concatenate([yes[:n_yes], chosen])
    return schools


def get_adapter_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if "lora" in k.lower() or "classifier" in k.lower()}


def set_adapter_state(model, state):
    model.load_state_dict(state, strict=False)


def average_states(states, weights):
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    out = {}
    for k in states[0]:
        stacked = torch.stack([s[k].float() * float(wi) for s, wi in zip(states, w)])
        out[k] = stacked.sum(0).to(states[0][k].dtype)
    return out


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for batch, _ in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out.append(model(**batch).logits.squeeze(-1).float().cpu().numpy())
    model.train()
    return np.concatenate([np.atleast_1d(o) for o in out])


def train_local(model, optimizer, loader, device, epochs=1):
    loss_fn = torch.nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for batch, labels in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(**batch).logits.squeeze(-1), labels)
            loss.backward()
            optimizer.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["federated", "centralised"], required=True)
    ap.add_argument("--csv", default="data/ASAP_2_Final_github_train.csv")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--school_size", type=int, default=1400,
                    help="essays per school; bounded by the real training pool")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="scoring_service/artifacts")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("ERROR: no GPU detected. Runtime > Change runtime type > T4 GPU.")
    torch.manual_seed(args.seed)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    df = pd.read_csv(args.csv,
                     usecols=["score", "full_text", "ell_status", "prompt_name"])
    df = df[df.full_text.astype(str).str.len() > 50].reset_index(drop=True)
    df["ell_status"] = df.ell_status.fillna("Unknown")

    idx = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.30,
                                       random_state=SPLIT_SEED, stratify=df.score)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50,
                                      random_state=SPLIT_SEED,
                                      stratify=df.score.iloc[idx_tmp])
    y_test = df.score.iloc[idx_te].to_numpy()

    schools = build_schools(df, idx_tr, args.school_size, seed=args.seed)
    print("=== Schools (one prompt each, ELL composition skewed within) ===")
    for k, rows in schools.items():
        sub = df.iloc[rows]
        top = sub.prompt_name.value_counts().index[0]
        print(f"  {k}: n={len(rows):5d}  score_mean={sub.score.mean():.2f}  "
              f"ell={100*(sub.ell_status=='Yes').mean():5.1f}%  prompt={top[:28]}")
    all_rows = np.concatenate(list(schools.values()))
    print(f"  total: {len(all_rows)} essays")

    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    base = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT, num_labels=1, problem_type="regression")
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                          target_modules=["query", "value"],
                          modules_to_save=["classifier"], task_type="SEQ_CLS")
    model = get_peft_model(base, lora_cfg).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable (LoRA) parameters: {trainable:,}")

    test_loader = DataLoader(
        EssayDataset(df.full_text.iloc[idx_te], y_test, tok, args.max_length),
        batch_size=args.batch_size * 2, shuffle=False)

    loaders = {k: DataLoader(
        EssayDataset(df.full_text.iloc[r], df.score.iloc[r], tok, args.max_length),
        batch_size=args.batch_size, shuffle=True) for k, r in schools.items()}
    pooled_loader = DataLoader(
        EssayDataset(df.full_text.iloc[all_rows], df.score.iloc[all_rows],
                     tok, args.max_length),
        batch_size=args.batch_size, shuffle=True)

    history = []
    if args.mode == "centralised":
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr)
        for rnd in range(1, args.rounds + 1):
            train_local(model, opt, pooled_loader, device, args.local_epochs)
            q = qwk(y_test, predict(model, test_loader, device))
            history.append({"round": rnd, "qwk": float(q)})
            print(f"  round {rnd:2d}  test QWK {q:.4f}", flush=True)
    else:
        global_state = get_adapter_state(model)
        sizes = [len(r) for r in schools.values()]
        for rnd in range(1, args.rounds + 1):
            local_states = []
            for k in schools:
                set_adapter_state(model, deepcopy(global_state))
                opt = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad], lr=args.lr)
                train_local(model, opt, loaders[k], device, args.local_epochs)
                local_states.append(get_adapter_state(model))
            global_state = average_states(local_states, sizes)
            set_adapter_state(model, global_state)
            q = qwk(y_test, predict(model, test_loader, device))
            history.append({"round": rnd, "qwk": float(q)})
            print(f"  round {rnd:2d}  test QWK {q:.4f}", flush=True)

    pred = predict(model, test_loader, device)
    score = qwk(y_test, pred)
    rmse = float(np.sqrt(((pred - y_test) ** 2).mean()))
    print()
    print("=" * 55)
    print(f"mode       : {args.mode}")
    print(f"test QWK   : {score:.4f}")
    print(f"test RMSE  : {rmse:.4f}")
    print("=" * 55)

    tag = f"bert_fl_{args.mode}"
    np.savez(out / f"preds_{tag}.npz", pred=pred, y_true=y_test, idx_test=idx_te)
    (out / f"meta_{tag}.json").write_text(json.dumps({
        "mode": args.mode, "rounds": args.rounds, "local_epochs": args.local_epochs,
        "n_schools": len(schools),
        "school_sizes": [int(len(r)) for r in schools.values()],
        "max_length": args.max_length, "lr": args.lr, "lora_r": args.lora_r,
        "trainable_params": int(trainable), "school_size": args.school_size,
        "split_seed": SPLIT_SEED, "test_qwk": float(score), "test_rmse": rmse,
        "history": history,
        "note": "real essays assigned to schools by composition profile; "
                "max_length differs from the main BERT results",
    }, indent=2))
    print(f"Saved: preds_{tag}.npz")


if __name__ == "__main__":
    main()
