"""Classification uncertainty metrics with explicit error labels and tied-score handling."""
import numpy as np


def entropy(probabilities):
    return -(probabilities * np.log(np.maximum(probabilities, 1e-30))).sum(axis=-1)


def risk_curve(errors, uncertainty):
    """Expected risk at each coverage when ties are selected uniformly."""
    errors, uncertainty = np.asarray(errors, float), np.asarray(uncertainty, float)
    if errors.ndim != 1 or errors.shape != uncertainty.shape or not len(errors):
        raise ValueError('Aligned, nonempty score/error vectors are required')
    if not np.isfinite(uncertainty).all() or not np.isin(errors, [0, 1]).all():
        raise ValueError('Finite scores and binary error labels are required')
    order = np.argsort(uncertainty, kind='stable')
    values, wrong = uncertainty[order], errors[order]
    ends = np.r_[np.flatnonzero(np.diff(values)) + 1, len(values)]
    starts = np.r_[0, ends[:-1]]
    cumulative = np.cumsum(wrong)
    prior = np.r_[0., cumulative[ends[:-1] - 1]]
    means = (cumulative[ends - 1] - prior) / (ends - starts)
    group = np.repeat(np.arange(len(ends)), ends - starts)
    ranks = np.arange(1, len(errors) + 1)
    return (prior[group] + (ranks - starts[group]) * means[group]) / ranks


def detection(errors, scores):
    """Error-positive AUROC and threshold-grouped average precision."""
    errors, scores = np.asarray(errors, float), np.asarray(scores, float)
    positives, negatives = errors.sum(), len(errors) - errors.sum()
    if positives == 0 or negatives == 0:
        return {'auroc': None, 'auprc': None}
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)) + 1, len(errors)]
    tp = np.cumsum(errors[order])[ends - 1]
    fp = ends - tp
    recall = np.r_[0., tp / positives]
    fpr = np.r_[0., fp / negatives]
    auroc = np.sum(np.diff(fpr) * (recall[1:] + recall[:-1]) / 2)
    ap = np.sum(np.diff(recall) * tp / ends)
    return {'auroc': float(auroc), 'auprc': float(ap)}


def summarize(rows, bins=15):
    errors = 1 - rows['correct'].astype(float)
    confidence = rows['confidence']
    ece = 0.
    reliability = []
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        mask = (confidence >= edges[i]) & ((confidence < edges[i+1]) if i < bins-1 else (confidence <= 1))
        reliability.append({'lower': float(edges[i]), 'upper': float(edges[i+1]), 'count': int(mask.sum()),
            'accuracy': float(rows['correct'][mask].mean()) if mask.any() else None,
            'mean_confidence': float(confidence[mask].mean()) if mask.any() else None})
        if mask.any():
            ece += mask.mean() * abs(rows['correct'][mask].mean() - confidence[mask].mean())
    oracle = np.cumsum(np.sort(errors)) / np.arange(1, len(errors) + 1)
    scores = {'one_minus_confidence': 1-confidence, 'entropy': rows['entropy'],
              'mutual_information': rows['mutual_information'],
              'top1_disagreement': 1-rows['consistency'], 'negative_cosine': -rows['cosine']}
    result = {'samples': len(errors), 'accuracy': float(1-errors.mean()),
              'top5': float(rows['top5'].mean()), 'nll': float(rows['nll'].mean()),
              'brier': float(rows['brier'].mean()), f'ece_{bins}_bins': float(ece),
              'error_prevalence': float(errors.mean()), 'reliability_bins': reliability, 'scores': {}}
    for name, score in scores.items():
        risk = risk_curve(errors, score)
        coverage = np.linspace(.01, 1, 100)
        curve_indices = np.maximum(0, np.ceil(coverage*len(risk)).astype(int)-1)
        result['scores'][name] = {**detection(errors, score), 'aurc': float(risk.mean()),
            'excess_aurc': float(risk.mean()-oracle.mean()),
            'risk_at_80pct_coverage': float(risk[max(0, int(.8*len(risk))-1)]),
            'risk_coverage': {'coverage': coverage.tolist(), 'risk': risk[curve_indices].tolist()}}
    return result


def paired_differences(reference, candidate, samples=500, seed=42):
    """Paired image bootstrap; accuracy and confidence-based AURC differences."""
    if not np.array_equal(reference['target'], candidate['target']):
        raise ValueError('Paired comparison requires identical example order and labels')
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        index = rng.integers(0, len(reference['target']), len(reference['target']))
        a, b = 1-reference['correct'][index], 1-candidate['correct'][index]
        values.append([float(candidate['correct'][index].mean()-reference['correct'][index].mean()),
                       float(risk_curve(b, 1-candidate['confidence'][index]).mean()-
                             risk_curve(a, 1-reference['confidence'][index]).mean())])
    interval = np.quantile(values, [.025, .975], axis=0)
    return {'definition': 'candidate minus reference; image-paired bootstrap, not training-seed uncertainty',
            'bootstrap_samples': samples, 'accuracy_difference_ci95': interval[:, 0].tolist(),
            'confidence_aurc_difference_ci95': interval[:, 1].tolist()}
