"""
Estimate the calibration offset on the VALIDATION split.

    python calibrate.py --variant longformer --artifacts scoring_service/artifacts

The offset is mean(predicted) - mean(human) on validation. It is subtracted at
serve time. Estimating it on the test split and then reporting corrected test
metrics is circular, which is why this script refuses to touch the test file.

It is also MODEL-SPECIFIC. BERT needed +0.1068 because BERT over-predicted by
that much; applying the same constant to a model whose residual runs the other
way creates miscalibration rather than removing it. That bug is the reason this
script exists as a separate step instead of a hardcoded notebook constant.
"""

import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='longformer')
    ap.add_argument('--csv', default='ASAP2_full.csv')
    ap.add_argument('--artifacts', default='scoring_service/artifacts')
    ap.add_argument('--write-card', action='store_true',
                    help='also update calibration.offset_applied in model_card.json')
    args = ap.parse_args()

    val_path = os.path.join(args.artifacts, f'preds_{args.variant}_val.npz')
    if not os.path.exists(val_path):
        raise SystemExit(
            f'{val_path} not found.\n'
            f'The training script must save validation predictions. If you have an\n'
            f'older run with only preds_{args.variant}.npz, re-run it - do NOT\n'
            f'estimate the offset from the test split.')

    df = pd.read_csv(args.csv)
    idx = np.arange(len(df))
    idx_train, idx_temp = train_test_split(
        idx, test_size=0.30, random_state=SPLIT_SEED, stratify=df.score)
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=SPLIT_SEED,
        stratify=df.score.iloc[idx_temp])

    d = np.load(val_path)
    assert np.array_equal(d['idx_val'], idx_val), (
        'Validation indices in the npz do not match this split. The run used a '
        'different SPLIT_SEED or a different CSV.')

    y_val = df.score.to_numpy()[idx_val]
    resid = d['pred'] - y_val
    offset = float(resid.mean())
    se = float(resid.std(ddof=1) / np.sqrt(len(resid)))

    print(f'Variant           : {args.variant}')
    print(f'Validation n      : {len(idx_val):,}')
    print(f'Mean residual     : {offset:+.4f}  (SE {se:.4f})')
    print(f'95% CI            : [{offset-1.96*se:+.4f}, {offset+1.96*se:+.4f}]')
    print()
    if abs(offset) < 1.96 * se:
        print('The offset is not distinguishable from zero. Applying it is a')
        print('formality; report it as such rather than as a correction.')
    else:
        print(f'Apply at serve time as:  score = raw - ({offset:+.4f})')

    out = os.path.join(args.artifacts, f'calibration_{args.variant}.json')
    json.dump({'variant': args.variant, 'offset': offset, 'se': se,
               'n_val': int(len(idx_val)), 'estimated_on': 'validation split'},
              open(out, 'w'), indent=2)
    print(f'\nwrote {out}')

    if args.write_card:
        card_path = os.path.join(args.artifacts, 'model_card.json')
        if os.path.exists(card_path):
            card = json.load(open(card_path))
            card.setdefault('calibration', {})
            card['calibration']['offset_applied'] = round(offset, 4)
            card['calibration']['offset_estimated_on'] = 'validation split'
            card['calibration']['offset_variant'] = args.variant
            json.dump(card, open(card_path, 'w'), indent=2)
            print(f'updated {card_path}')


if __name__ == '__main__':
    main()
