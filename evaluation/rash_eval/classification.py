"""Diagnosis score and differential score (phases 1 and 2).

Diagnosis score     balanced accuracy: % correct for each condition, then averaged over conditions.
Differential score  top-5 balanced accuracy: the same, but a case is correct if the reference
                    diagnosis is among the model's first five conditions.

A missing answer, or one that is not on the fixed list, counts as wrong.
"""
import numpy as np

from .data import MAX_DIFFERENTIAL, norm


def diagnosis_correct(label, pred, level="h2"):
    """1.0 if the predicted diagnosis is the reference diagnosis, else 0.0.

    level: "h2" = condition (used for the ranking), "h1" = disease group (reported only)."""
    return float(bool(pred) and norm(pred.get(level)) == norm(label[level]))


def differential_correct(label, pred, k=MAX_DIFFERENTIAL):
    """1.0 if the reference diagnosis is among the first k conditions, else 0.0."""
    ddx = pred.get("ddx") if pred else None
    if not isinstance(ddx, list):
        return 0.0
    return float(norm(label["h2"]) in [norm(d) for d in ddx[:k]])


def balanced_accuracy(correct, condition, weights=None):
    """Percentage correct for each condition, then the plain average over conditions (0 to 100).

    correct    one value per case, 1 = correct, 0 = wrong
    condition  the reference condition of each case, as an integer code
    weights    how often each case is counted (used by the bootstrap). A condition that is
               not drawn at all is left out of that average.
    """
    correct, condition = np.asarray(correct, float), np.asarray(condition)
    weights = np.ones(len(correct)) if weights is None else np.asarray(weights, float)
    total = np.bincount(condition, weights)
    right = np.bincount(condition, weights * correct)
    present = total > 0
    return 100 * float(np.mean(right[present] / total[present]))


def sensitivity_specificity(labels, preds, conditions):
    """Additional metric: sensitivity and specificity for each condition, in %."""
    true = {c: norm(row["h2"]) for c, row in labels.items()}
    said = {c: norm((preds.get(c) or {}).get("h2")) for c in labels}
    out = {}
    for condition in conditions:
        name = norm(condition)
        with_it = [c for c in labels if true[c] == name]
        without = [c for c in labels if true[c] != name]
        if not with_it:
            continue
        out[condition] = {
            "cases": len(with_it),
            "sensitivity": 100 * sum(said[c] == name for c in with_it) / len(with_it),
            "specificity": 100 * sum(said[c] != name for c in without) / len(without) if without else None,
        }
    return out
