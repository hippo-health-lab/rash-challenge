"""Statistical analyses: how certain are the scores and the ranking?

Patients, not images or visits, are drawn at random, so everything from one patient stays together.
All analyses use the saved scores per case. No model is run again.
"""
from itertools import combinations

import numpy as np

from .ranking import average_rank, combined_rank


def patient_draws(teams, n, rng):
    """n bootstrapped test sets: how often each case counts when patients are drawn with replacement."""
    patients = teams.patient.max() + 1
    for _ in range(n):
        yield np.bincount(rng.integers(0, patients, patients), minlength=patients)[teams.patient]


def interval(values):
    low, high = np.nanpercentile(values, [2.5, 97.5], axis=0)
    return low, high


def bootstrap(teams, n=1000, seed=0):
    """95% confidence intervals (all cases, each cohort, gap between cohorts) and rank stability."""
    rng = np.random.default_rng(seed)
    measured = [s for s in teams.scores() if s != "flops"]
    cohorts = sorted(c for c in set(teams.cohort) if c)
    cohorts = cohorts if len(cohorts) > 1 else []
    samples = {part: {s: [] for s in measured} for part in ["all", *cohorts]}
    places = []
    for w in patient_draws(teams, n, rng):
        scores = teams.scores(w)
        places.append(average_rank(combined_rank(scores, teams.phase)[1], lower_is_better=True))
        for s in measured:
            samples["all"][s].append(scores[s])
        for c in cohorts:
            part = teams.scores(w, only=teams.cohort == c)
            for s in measured:
                samples[c][s].append(part[s])

    point = {"all": teams.scores(), **{c: teams.scores(only=teams.cohort == c) for c in cohorts}}

    def summary(values, estimate):
        low, high = interval(np.array(values))
        return {team: {"score": float(estimate[i]), "ci95": [float(low[i]), float(high[i])]}
                for i, team in enumerate(teams.names)}

    out = {"resamples": n, "scores": {part: {s: summary(samples[part][s], point[part][s]) for s in measured}
                                      for part in samples}}
    out["cohort_gaps"] = {
        f"{a} minus {b}": {s: summary(np.array(samples[a][s]) - np.array(samples[b][s]), point[a][s] - point[b][s])
                           for s in measured}
        for a, b in combinations(cohorts, 2)}
    places = np.array(places)
    out["rank_stability"] = {team: {
        "first_place_percent": 100 * float(np.mean(places[:, i] == 1)),
        "place_ci95": [float(x) for x in interval(places[:, i])],
        "times_in_each_place": {str(float(p)): int(k) for p, k in zip(*np.unique(places[:, i], return_counts=True))},
    } for i, team in enumerate(teams.names)}
    return out


def holm(p):
    """Holm correction for testing many pairs."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def patient_parts(teams):
    """Splits each team's score into one part per patient (teams x patients). The parts add up to the score."""
    n_patients = teams.patient.max() + 1
    out = {}
    size = np.bincount(teams.condition)
    share = 100 / (len(size) * size[teams.condition])
    for s, table in teams.correct.items():
        out[s] = np.array([np.bincount(teams.patient, share * row, n_patients) for row in table])
    if teams.phase == 2:
        valid = ~np.isnan(teams.tables[0])
        count = valid.sum(axis=0)
        used = count > 0
        share = np.where(valid[:, used], 1 / (used.sum() * np.maximum(count[used], 1)), 0)
        out["descriptors"] = np.array([
            np.bincount(teams.patient, (np.nan_to_num(t[:, used]) * share).sum(axis=1), n_patients)
            for t in teams.tables])
    return out


def permutation_tests(teams, n=10000, seed=0):
    """Paired permutation test for every pair of teams.

    If two teams were equally good, swapping their answers for a random half of the patients
    would change nothing. p = how often such swaps give a difference at least as large as the real one.
    P-values are Holm-adjusted over all pairs, separately for each score.
    """
    rng = np.random.default_rng(seed)
    pairs = list(combinations(range(len(teams.names)), 2))
    out = {}
    if not pairs:
        return out
    diffs = {s: np.array([t[a] - t[b] for a, b in pairs]) for s, t in patient_parts(teams).items()}
    hits = {s: np.zeros(len(pairs)) for s in diffs}
    done = 0
    while done < n:
        batch = min(500, n - done)
        swaps = rng.integers(0, 2, (teams.patient.max() + 1, batch)) * 2.0 - 1
        for s, d in diffs.items():
            hits[s] += (np.abs(d @ swaps) >= np.abs(d.sum(axis=1))[:, None] - 1e-9).sum(axis=1)
        done += batch
    for s, d in diffs.items():
        p = (hits[s] + 1) / (n + 1)
        out[s] = [{"teams": [teams.names[a], teams.names[b]], "difference": float(d[k].sum()),
                   "p": float(p[k]), "p_holm": float(q), "significant": bool(q < 0.05)}
                  for k, ((a, b), q) in enumerate(zip(pairs, holm(p)))]
    return out
