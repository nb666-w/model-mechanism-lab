"""Evaluate frozen predictors of argmax changes during masked diffusion decoding."""
import argparse
import csv
import json
import math
from pathlib import Path


def log_feature(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('margin and attention must be finite and in [0, 1]')
    return math.log(max(value, 1e-8))


def predict(rows, fit, *, reverse=False):
    """Apply training-set normalization and a frozen logistic readout."""
    columns = fit['columns']
    means, scales, weights = fit['mean'], fit['scale'], fit['coefficient']
    if not columns or len({len(v) for v in (columns, means, scales, weights)}) != 1:
        raise ValueError('inconsistent predictor dimensions')
    if any(type(c) is not int or c not in (0, 1) for c in columns) or len(set(columns)) != len(columns):
        raise ValueError('columns must be distinct indices from [0, 1]')
    if not all(math.isfinite(float(v)) for v in [fit['intercept'], *means, *scales, *weights]):
        raise ValueError('non-finite predictor parameter')
    if any(s <= 0 for s in scales):
        raise ValueError('scales must be positive')
    attention = 'reverse_attention' if reverse else 'attention'
    probabilities = []
    for row in rows:
        features = (log_feature(row['margin']), log_feature(row[attention]))
        z = fit['intercept'] + sum((features[c] - m) / s * w for c, m, s, w in zip(columns, means, scales, weights))
        exp = math.exp(-abs(z))
        probabilities.append(1 / (1 + exp) if z >= 0 else exp / (1 + exp))
    return probabilities


def binary_metrics(probabilities, labels):
    """Tie-adjusted AUROC, Brier score and log loss on directed interventions."""
    if not labels or len(labels) != len(probabilities):
        raise ValueError('provide equally many probabilities and binary labels')
    if any(y not in (0, 1) for y in labels):
        raise ValueError('labels must be binary')
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError('invalid probability')
    positives, negatives = sum(labels), len(labels) - sum(labels)
    auc = None
    if positives and negatives:
        ranked = sorted(zip(probabilities, labels))
        start = 0
        positive_rank_sum = 0.0
        while start < len(ranked):
            end = start + 1
            while end < len(ranked) and ranked[end][0] == ranked[start][0]:
                end += 1
            average_rank = (start + 1 + end) / 2
            positive_rank_sum += average_rank * sum(label for _, label in ranked[start:end])
            start = end
        auc = (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    brier = sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / len(labels)
    clipped = [min(max(p, 1e-12), 1 - 1e-12) for p in probabilities]
    loss = -sum(math.log(p) if y else math.log1p(-p) for p, y in zip(clipped, labels)) / len(labels)
    return {'auc': auc, 'brier': brier, 'log_loss': loss}


def evaluate(rows, fits):
    labels = [int(r['flip']) for r in rows]
    if any(str(r['flip']) not in ('0', '1') for r in rows):
        raise ValueError('flip must be 0 or 1')
    models = {name: predict(rows, fits[name]) for name in ('margin_only', 'margin_plus_attention')}
    models['reversed_attention_control'] = predict(rows, fits['margin_plus_attention'], reverse=True)
    return {'directions': len(rows), 'flips': sum(labels),
            'scores': {name: binary_metrics(probs, labels) for name, probs in models.items()}}


def demo():
    # Invented features, labels and fit parameters for an offline usage example.
    rows = [dict(margin=m, attention=a, reverse_attention=r, flip=y) for m, a, r, y in (
        (0.15, 0.11, 0.4, 1), (0.36, 0.02, 0.4, 0), (0.08, 0.31, 0.01, 1),
        (0.20, 0.08, 0.2, 0), (0.28, 0.42, 0.09, 1), (0.52, 0.04, 0.3, 0))]
    fits = {'margin_only': dict(columns=[0], mean=[-1.4], scale=[0.7], coefficient=[-0.8], intercept=-0.2),
            'margin_plus_attention': dict(columns=[0, 1], mean=[-1.4, -2.0], scale=[0.7, 0.9],
                                          coefficient=[-0.8, 0.75], intercept=-0.2)}
    return rows, fits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=Path, help='CSV of held-out interventions')
    parser.add_argument('--fits', type=Path, help='JSON of previously fitted predictors')
    args = parser.parse_args()
    if (args.rows is None) != (args.fits is None):
        parser.error('--rows and --fits must be provided together')
    if args.rows is None:
        rows, fits = demo()
        source = 'synthetic demonstration'
    else:
        with args.rows.open(encoding='utf-8', newline='') as fin:
            rows = list(csv.DictReader(fin))
        fits = json.loads(args.fits.read_text(encoding='utf-8'))
        source = 'supplied evaluation records'
    print(json.dumps({'source': source, **evaluate(rows, fits)}, indent=2, allow_nan=False))
