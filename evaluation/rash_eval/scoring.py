"""Scores one team: all tasks, plus the additional metrics and analyses that need only one team."""
import numpy as np

from .classification import balanced_accuracy, diagnosis_correct, differential_correct, sensitivity_specificity
from .data import DESCRIPTORS, check_labels, check_predictions, norm
from .descriptors import descriptor_score, descriptor_scores, mean_per_descriptor

SUBGROUPS = ["cohort", "h1", "skin_tone"]              # h1 = disease group; the others are optional
MISSING_FLAG = 0.10                                    # flag teams with more missing cases than this
POOR_DESCRIPTORS = 5.0                                 # below this case average = poorly described (proposed)


def score_cases(labels, preds, phase, judge=None):
    """One row per case. This is all that the ranking needs, so no model is run again later."""
    rows = []
    for case_id in sorted(labels):
        label, pred = labels[case_id], preds.get(case_id)
        row = {
            "id": case_id,
            "patient": str(label.get("patient_id", case_id)),
            "condition": norm(label["h2"]),
            **{g: label.get(g) for g in SUBGROUPS},
            "answered": pred is not None,
            "diagnosis": diagnosis_correct(label, pred),
            "differential": differential_correct(label, pred),
            "differential_top3": differential_correct(label, pred, k=3),
            "group": diagnosis_correct(label, pred, level="h1"),
        }
        if phase == 2:
            row["descriptors"], row["judge_failures"] = descriptor_scores(label, pred, judge)
        rows.append(row)
    return rows


def matrix_of(rows):
    """Descriptor scores as a cases x 14 table, NaN = left out."""
    return np.array([[np.nan if r["descriptors"][d] is None else r["descriptors"][d] for d in DESCRIPTORS]
                     for r in rows], float)


def main_scores(rows):
    codes = np.unique([r["condition"] for r in rows], return_inverse=True)[1]
    out = {
        "cases": len(rows),
        "diagnosis": balanced_accuracy([r["diagnosis"] for r in rows], codes),
        "differential": balanced_accuracy([r["differential"] for r in rows], codes),
    }
    if "descriptors" in rows[0]:
        out["descriptors"] = descriptor_score(matrix_of(rows))
    return out


def additional_results(rows, labels, preds, classes):
    codes = np.unique([r["condition"] for r in rows], return_inverse=True)[1]
    groups = np.unique([str(r["h1"]) for r in rows], return_inverse=True)[1]
    out = {
        "differential_top3": balanced_accuracy([r["differential_top3"] for r in rows], codes),
        "disease_group": balanced_accuracy([r["group"] for r in rows], groups),
        "per_condition": sensitivity_specificity(labels, preds, classes["h2"]),
        "subgroups": {},
    }
    for group in SUBGROUPS:
        values = sorted({r[group] for r in rows if r[group]})
        if values:
            out["subgroups"][group] = {v: main_scores([r for r in rows if r[group] == v]) for v in values}
    if "descriptors" in rows[0]:
        table = matrix_of(rows)
        out["per_descriptor"] = dict(zip(DESCRIPTORS, mean_per_descriptor(table).tolist()))
        out["judge_failures"] = sum(r["judge_failures"] for r in rows)
        scored = ~np.isnan(table).all(axis=1)
        case_mean = np.nansum(table, axis=1) / np.maximum((~np.isnan(table)).sum(axis=1), 1)
        right = np.array([r["diagnosis"] == 1 for r in rows]) & scored
        # Unsupported diagnoses: correct diagnosis, but the lesion is poorly described.
        out["unsupported_diagnoses_percent"] = (
            100 * float(np.mean(case_mean[right] < POOR_DESCRIPTORS)) if right.any() else None)
    return out


def score_team(team, labels, preds, classes, phase, judge=None, judge_name=None, flops=None):
    """Everything about one team, as one dictionary that can be saved as JSON."""
    check_labels(labels, classes)
    rows = score_cases(labels, preds, phase, judge)
    missing = sum(not r["answered"] for r in rows) / len(rows)
    result = {
        "team": team,
        "phase": phase,
        "scores": main_scores(rows),
        "missing_cases_percent": 100 * missing,
        "flagged_for_missing_cases": missing > MISSING_FLAG,
        "additional": additional_results(rows, labels, preds, classes),
        "problems": check_predictions(labels, preds, classes, phase),
        "cases": rows,
    }
    if phase == 2:
        result["judge"] = judge_name
        result["scores"]["flops"] = flops
    return result
