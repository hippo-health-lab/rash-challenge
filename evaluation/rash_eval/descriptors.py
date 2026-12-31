"""Descriptor score (phase 2).

An LLM judge scores each of the 14 descriptors from 1 to 10 against the reference annotation.
Scores are averaged over all cases for each descriptor, then over the 14 descriptors.

    missing or empty answer             0, and the case stays in the average
    no valid judge score after retries  None: left out for ALL teams (see ranking.py), and counted
    no reference annotation             None: there is nothing to compare with

The judge is any function  judge(field, reference, answer) -> integer from 1 to 10.
See judge.py for the place where the final judge goes.
"""
import numpy as np

from .data import DESCRIPTORS, is_text

MAX_RETRIES = 5


def ask_judge(judge, field, reference, answer):
    """Ask once, then retry up to MAX_RETRIES times. None if there is never a valid score."""
    for _ in range(1 + MAX_RETRIES):
        score = judge(field, reference, answer)
        if isinstance(score, (int, np.integer)) and not isinstance(score, bool) and 1 <= score <= 10:
            return int(score)
    return None


def descriptor_scores(label, pred, judge):
    """Score one case. Returns ({descriptor: score or None}, number of judge failures)."""
    references = label.get("descriptors") or {}
    answers = pred.get("descriptors") if pred else None
    answers = answers if isinstance(answers, dict) else {}
    scores, failures = {}, 0
    for name in DESCRIPTORS:
        if not is_text(references.get(name)):
            scores[name] = None
        elif not is_text(answers.get(name)):
            scores[name] = 0
        else:
            scores[name] = ask_judge(judge, name, references[name], answers[name])
            failures += scores[name] is None
    return scores, failures


def mean_per_descriptor(matrix, weights=None):
    """matrix: cases x 14, NaN = left out. Returns 14 averages (NaN if a descriptor has no scores)."""
    matrix = np.asarray(matrix, float)
    weights = np.ones(len(matrix)) if weights is None else np.asarray(weights, float)
    valid = ~np.isnan(matrix)
    total = weights @ valid
    summed = weights @ np.where(valid, matrix, 0)
    return np.divide(summed, total, out=np.full(matrix.shape[1], np.nan), where=total > 0)


def descriptor_score(matrix, weights=None):
    """Average over cases for each descriptor, then over descriptors."""
    means = mean_per_descriptor(matrix, weights)
    means = means[~np.isnan(means)]
    return float(means.mean()) if len(means) else float("nan")
