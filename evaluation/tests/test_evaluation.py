"""Simple checks of scores and ranking, with numbers that can be worked out by hand. Run:  python -m pytest"""
import copy
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rash_eval.classification import balanced_accuracy, differential_correct  # noqa: E402
from rash_eval.complexity import check_flops, estimate_flops  # noqa: E402
from rash_eval.data import DESCRIPTORS, check_predictions, read_json, read_jsonl  # noqa: E402
from rash_eval.descriptors import descriptor_score, descriptor_scores  # noqa: E402
from rash_eval.judge import standin_judge  # noqa: E402
from rash_eval.ranking import Teams, average_rank, kendall_tau, rank_teams  # noqa: E402
from rash_eval.scoring import score_team  # noqa: E402
from rash_eval.statistics import bootstrap, holm, patient_parts, permutation_tests  # noqa: E402

EX = os.path.join(ROOT, "examples")
LABELS = read_jsonl(os.path.join(EX, "labels.jsonl"))[0]
CLASSES = read_json(os.path.join(EX, "classes.json"))
PREDS = {t: read_jsonl(os.path.join(EX, "predictions", t + ".jsonl"))[0] for t in ("team_a", "team_b", "team_c")}
FLOPS = {"team_a": 8.1e13, "team_b": 1.2e13, "team_c": 4e13}


def scored(phase=2, preds=PREDS, judge=standin_judge):
    return [score_team(t, LABELS, p, CLASSES, phase, judge, "standin", FLOPS.get(t)) for t, p in preds.items()]


def perfect():
    return {c: {"id": c, "h1": r["h1"], "h2": r["h2"], "ddx": [r["h2"]], "descriptors": dict(r["descriptors"])}
            for c, r in LABELS.items()}


# --- scores ---------------------------------------------------------------------------------

def test_balanced_accuracy_counts_every_condition_equally():
    # 72 of 80, 6 of 15 and 1 of 5 correct: 79% plain accuracy, but (90 + 40 + 20) / 3 = 50% balanced
    correct = [1] * 72 + [0] * 8 + [1] * 6 + [0] * 9 + [1] + [0] * 4
    assert balanced_accuracy(correct, [0] * 80 + [1] * 15 + [2] * 5) == pytest.approx(50)


def test_differential_uses_only_the_first_five():
    label = {"h2": "Condition F"}
    ddx = ["condition a", "condition b", "condition c", "condition d", "condition e", "condition f"]
    assert differential_correct(label, {"ddx": ddx}) == 0
    assert differential_correct(label, {"ddx": ddx[1:]}) == 1
    assert differential_correct(label, {"ddx": ddx[1:]}, k=3) == 0


def test_perfect_and_empty_submissions():
    best = score_team("p", LABELS, perfect(), CLASSES, 2, standin_judge)
    assert [best["scores"][s] for s in ("diagnosis", "differential", "descriptors")] == [100, 100, 10]
    assert best["problems"] == [] and best["additional"]["disease_group"] == 100
    worst = score_team("e", LABELS, {}, CLASSES, 2, standin_judge)
    assert [worst["scores"][s] for s in ("diagnosis", "differential", "descriptors")] == [0, 0, 0]
    assert worst["flagged_for_missing_cases"]


@pytest.mark.parametrize("bad", [None, 5, "", [], {}, "not on the list"])
def test_unreadable_answers_score_zero_and_do_not_crash(bad):
    preds = perfect()
    case = next(iter(preds))
    preds[case] = {"id": case, "h1": bad, "h2": bad, "ddx": bad, "descriptors": bad}
    result = score_team("x", LABELS, preds, CLASSES, 2, standin_judge)
    row = next(r for r in result["cases"] if r["id"] == case)
    assert row["diagnosis"] == row["differential"] == 0 and set(row["descriptors"].values()) == {0}
    assert any(case in p for p in result["problems"])


def test_missing_descriptor_is_zero_but_judge_failure_is_left_out():
    label = {"descriptors": {d: "red" for d in DESCRIPTORS}}
    pred = {"descriptors": {d: "red" for d in DESCRIPTORS if d != "site"}}
    calls = []

    def judge(field, reference, answer):
        calls.append(field)
        return None if field == "size" else 8

    scores, failures = descriptor_scores(label, pred, judge)
    assert scores["site"] == 0 and scores["size"] is None and scores["count"] == 8 and failures == 1
    assert calls.count("size") == 6      # first try + 5 retries


def test_descriptor_score_averages_cases_first():
    # descriptor 1: (10 + 4) / 2 = 7; descriptor 2: only one valid score, 1  ->  (7 + 1) / 2 = 4
    assert descriptor_score([[10, 1], [4, np.nan]]) == pytest.approx(4)


def test_format_check_accepts_examples():
    for preds in PREDS.values():
        assert check_predictions(LABELS, preds, CLASSES, 2) == []


def test_flops_estimate():
    assert estimate_flops(27e9, 1500) == 81e12
    assert check_flops(90e12, 27e9, 1500) and not check_flops(20e12, 27e9, 1500)


# --- ranking --------------------------------------------------------------------------------

def test_average_rank_shares_ties():
    assert average_rank([80, 90, 80, 10]).tolist() == [2.5, 1, 2.5, 4]
    assert average_rank([5, 1, 3], lower_is_better=True).tolist() == [3, 1, 2]


def test_phase_2_ranking_by_hand():
    out = rank_teams(Teams(scored()))
    for row in out["table"]:
        r = row["ranks"]
        by_hand = 0.3 * r["diagnosis"] + 0.1 * r["differential"] + 0.3 * r["descriptors"] + 0.3 * r["flops"]
        assert row["combined_rank"] == pytest.approx(by_hand)
    assert next(r for r in out["table"] if r["team"] == "team_b")["ranks"]["flops"] == 1    # fewest FLOPs
    assert out["winner"] == [out["table"][0]["team"]]


def test_phase_1_selects_ten_and_reports_a_tie_at_the_cutoff():
    preds = {f"t{i:02d}": PREDS["team_a"] for i in range(12)}
    out = rank_teams(Teams(scored(1, preds)))
    assert len(out["finalists"]) == 10 and "Tie at place 10" in out["notes"][0]


def test_judge_failure_is_excluded_for_all_teams():
    results = scored()
    results[0]["cases"][0]["descriptors"]["site"] = None
    teams = Teams(results)
    assert teams.excluded == 1 and np.isnan(teams.tables[:, 0, DESCRIPTORS.index("site")]).all()


def test_teams_must_be_comparable():
    a, b = scored()[:2]
    for change in (lambda r: r.update(team=a["team"]), lambda r: r["cases"].pop(),
                   lambda r: r.update(judge="other"), lambda r: r["scores"].update(flops=None)):
        broken = copy.deepcopy(b)
        change(broken)
        with pytest.raises(ValueError):
            Teams([a, broken])


def test_kendall_tau():
    assert kendall_tau([1, 2, 3], [1, 2, 3]) == 1 and kendall_tau([1, 2, 3], [3, 2, 1]) == -1
    assert kendall_tau([1, 2, 3, 4], [1, 2, 4, 3]) == pytest.approx(4 / 6)


# --- statistics -----------------------------------------------------------------------------

def test_holm():
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_patient_parts_add_up_to_the_scores():
    results = scored()
    results[1]["cases"][3]["descriptors"]["size"] = None
    teams = Teams(results)
    scores = teams.scores()
    for name, parts in patient_parts(teams).items():
        assert parts.sum(axis=1) == pytest.approx(scores[name])


def test_statistics_on_clear_cut_teams():
    preds = {"good": perfect(), "same": perfect(), "empty": {}}
    results = [score_team(t, LABELS, p, CLASSES, 1) for t, p in preds.items()]
    teams = Teams(results)
    pairs = {tuple(x["teams"]): x for x in permutation_tests(teams, 2000)["diagnosis"]}
    assert pairs["good", "same"]["p"] == 1 and pairs["good", "empty"]["significant"]
    out = bootstrap(teams, 50)
    assert out["scores"]["all"]["diagnosis"]["good"]["ci95"] == pytest.approx([100, 100])
    assert out["rank_stability"]["empty"]["first_place_percent"] == 0
