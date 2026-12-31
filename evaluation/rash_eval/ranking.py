"""Rankings of phase 1 and phase 2.

Teams are ranked on each score first (rank 1 = best, tied teams share the average rank).
The ranks are then combined with the weights below, and the lowest combined rank is best.

    Phase 1 (public test set)                0.75 diagnosis + 0.25 differential   -> top 10 go on
    Phase 2 (all private cases together)     0.3 diagnosis + 0.1 differential
                                             + 0.3 descriptors + 0.3 FLOPs        -> winner
"""
import numpy as np

from .classification import balanced_accuracy
from .descriptors import descriptor_score
from .scoring import matrix_of

WEIGHTS = {
    1: {"diagnosis": 0.75, "differential": 0.25},
    2: {"diagnosis": 0.3, "differential": 0.1, "descriptors": 0.3, "flops": 0.3},
}
LOWER_IS_BETTER = {"flops"}
FINALISTS = 10


def average_rank(values, lower_is_better=False):
    """Rank 1 = best. Tied values share the average of their places, e.g. 1, 2.5, 2.5, 4."""
    v = np.round(np.asarray(values, float), 9)      # so that rounding noise does not break a tie
    v = v if lower_is_better else -v
    return np.array([1 + np.sum(v < x) + (np.sum(v == x) - 1) / 2 for x in v])


def combined_rank(scores, phase):
    """scores: {score name: one value per team}. Returns (ranks per score, combined rank)."""
    ranks = {s: average_rank(scores[s], s in LOWER_IS_BETTER) for s in WEIGHTS[phase]}
    return ranks, sum(w * ranks[s] for s, w in WEIGHTS[phase].items())


class Teams:
    """The per-case scores of all teams, side by side, for the ranking and the statistics."""

    def __init__(self, results):
        self.phase = results[0]["phase"]
        self.names = [r["team"] for r in results]
        if len(set(self.names)) != len(self.names):
            raise ValueError("two result files have the same team name")
        if any(r["phase"] != self.phase for r in results):
            raise ValueError("result files of phase 1 and phase 2 cannot be ranked together")
        if len({r.get("judge") for r in results}) > 1:
            raise ValueError("teams were scored with different judges")
        first = [(c["id"], c["condition"], c["patient"]) for c in results[0]["cases"]]
        for r in results:
            if [(c["id"], c["condition"], c["patient"]) for c in r["cases"]] != first:
                raise ValueError(f"{r['team']} was scored on other cases than {self.names[0]}")
        cases = results[0]["cases"]
        self.condition = np.unique([c["condition"] for c in cases], return_inverse=True)[1]
        self.patient = np.unique([c["patient"] for c in cases], return_inverse=True)[1]
        self.cohort = np.array([c.get("cohort") or "" for c in cases])
        self.correct = {s: np.array([[c[s] for c in r["cases"]] for r in results], float)
                        for s in ("diagnosis", "differential")}
        self.excluded = 0
        if self.phase == 2:
            self.flops = [r["scores"].get("flops") for r in results]
            if any(f is None for f in self.flops):
                missing = [n for n, f in zip(self.names, self.flops) if f is None]
                raise ValueError(f"FLOPs are missing for: {', '.join(missing)}")
            tables = np.array([matrix_of(r["cases"]) for r in results])      # teams x cases x 14
            # No judge score for one team -> that descriptor of that case is left out for all teams.
            left_out = np.isnan(tables).any(axis=0)
            self.excluded = int((left_out & ~np.isnan(tables).all(axis=0)).sum())
            tables[:, left_out] = np.nan
            self.tables = tables

    def scores(self, weights=None, only=None):
        """{score name: one value per team}. weights = how often each case counts (bootstrap)."""
        w = np.ones(len(self.condition)) if weights is None else np.asarray(weights, float)
        if only is not None:
            w = w * only
        out = {s: np.array([balanced_accuracy(row, self.condition, w) for row in table])
               for s, table in self.correct.items()}
        if self.phase == 2:
            out["descriptors"] = np.array([descriptor_score(t, w) for t in self.tables])
            out["flops"] = np.array(self.flops, float)
        return out


def rank_teams(teams):
    """Table of teams, best first."""
    scores = teams.scores()
    ranks, total = combined_rank(scores, teams.phase)
    place = average_rank(total, lower_is_better=True)
    table = [{
        "place": float(place[i]),
        "team": teams.names[i],
        "combined_rank": round(float(total[i]), 4),
        "scores": {s: float(v[i]) for s, v in scores.items()},
        "ranks": {s: float(r[i]) for s, r in ranks.items()},
    } for i in np.lexsort((teams.names, total.round(9)))]
    out = {"phase": teams.phase, "weights": WEIGHTS[teams.phase], "table": table,
           "judge_scores_excluded_for_all_teams": teams.excluded, "notes": []}
    if teams.phase == 1:
        out["finalists"] = [r["team"] for r in table[:FINALISTS]]
        if len(table) > FINALISTS and table[FINALISTS - 1]["combined_rank"] == table[FINALISTS]["combined_rank"]:
            out["notes"].append(f"Tie at place {FINALISTS}: the organizers must decide who goes on.")
    else:
        out["winner"] = [r["team"] for r in table if r["place"] == table[0]["place"]]
        if len(out["winner"]) > 1:
            out["notes"].append("Tie for first place: the organizers must decide.")
    return out


def kendall_tau(a, b):
    """Agreement of two rankings (tau-b), e.g. with the first and the second LLM judge. 1 = identical."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    i, j = np.triu_indices(len(a), 1)
    x, y = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
    size = np.sqrt(np.sum(x != 0) * np.sum(y != 0))
    return float(np.sum(x * y) / size) if size else float("nan")
