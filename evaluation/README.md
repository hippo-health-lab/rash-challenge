# RASH evaluation and ranking code

**Status: draft.** The final condition list and the final LLM judge are not included yet. Diagnosis and differential will also be scored by an LLM judge. Until that is added, this version uses the exact-match scores below.

## Try it in one minute

You need Python 3.10 or newer. Everything in `examples/` is invented.

```
pip install -r requirements.txt
python score.py --labels examples/labels.jsonl --predictions examples/predictions/team_a.jsonl --classes examples/classes.json --phase 1
```

To score your own model, save its answers for cases you held out from the training set in the format below and change the three file names.
Add `--check` to check only the format.

## What is scored

| Task | Phase | Main score | Also reported | Code |
|---|---|---|---|---|
| Diagnosis | 1 and 2 | Balanced accuracy: % correct for each condition, then averaged | Per disease group; sensitivity and specificity per condition | `classification.py` |
| Differential | 1 and 2 | Top-5 balanced accuracy: correct if the reference diagnosis is in the first five | Top-3 balanced accuracy | `classification.py` |
| 14 descriptors | 2 | LLM judge, 1 to 10, averaged over cases, then over descriptors | Score per descriptor; % of correct diagnoses with poor descriptors | `descriptors.py`, `judge.py` |
| Complexity | 2 | FLOPs on one standard input, lower is better | Number of parameters (30 billion at most) | `complexity.py` |

A missing or unreadable answer scores 0. So does a diagnosis that is not on the fixed list.

**The LLM judge is a stand-in for now.** `--judge standin` only compares words, so that the whole pipeline can be tested. Its scores mean nothing clinically.

## Format of the predictions file

A `.jsonl` file with one line per case (wrapped here to be readable):

```
{"id": "case_0001",
 "h1": "disease group",
 "h2": "condition",
 "ddx": ["most likely condition", "second", "third"],
 "descriptors": {"type_of_lesion": "...", "site": "...", "count": "...", "arrangement": "...", "size": "...",
                 "color_pattern": "...", "border": "...", "surface_changes": "...", "exudate_or_discharge": "...",
                 "surrounding_skin_changes": "...", "secondary_changes": "...", "pattern_or_shape": "...",
                 "additional_notes": "...", "overall_description": "..."}}
```

- `h1`, `h2` and the names in `ddx` must come from the fixed list (`classes.json`).
- `ddx` is the differential diagnosis, most likely first, five conditions at most.
- `descriptors` is needed in phase 2 only.

The labels file has the same fields for the reference answers, plus `patient_id` and, if known, `cohort` and `skin_tone`. Scores are then also reported for each of these groups.

## Ranking

Score each team in phase 2, then rank them all:

```
python score.py --labels examples/labels.jsonl --predictions examples/predictions/team_a.jsonl --classes examples/classes.json --phase 2 --judge standin --flops 8.1e13
python score.py --labels examples/labels.jsonl --predictions examples/predictions/team_b.jsonl --classes examples/classes.json --phase 2 --judge standin --flops 1.2e13
python rank.py results/team_a.json results/team_b.json
```

Teams are ranked on each score first (1 = best, ties share the average rank). The lowest combined rank is best:

| | Combined rank | Result |
|---|---|---|
| Phase 1 | 0.75 × diagnosis + 0.25 × differential | 10 best teams go to phase 2 |
| Phase 2 | 0.3 × diagnosis + 0.1 × differential + 0.3 × descriptors + 0.3 × FLOPs | winner |

`rank.py` also saves, in `ranking.json`:

- 95% confidence intervals (1,000 bootstrapped test sets, drawn by patient), for all cases and for each cohort
- the gap between cohorts, with its confidence interval
- how often each team finishes in each place in those 1,000 test sets
- a paired permutation test for every pair of teams (10,000 permutations, Holm-adjusted)

## For the organizers

- **Never commit real labels or result files.** The files in `results/` contain the score of every case.
- **Judge:** add the final LLM judge in `rash_eval/judge.py`. If it gives no valid score after 5 retries, that descriptor of that case is left out for all teams, and `rank.py` reports how many were left out.
- **FLOPs:** see `rash_eval/complexity.py`. Run all models on the same input, in plain PyTorch.
- **Blank image test:** run the model on gray images and score that predictions file like any other.
- **Second judge:** score the teams again with the other judge, then compare the two rankings with `kendall_tau` in `rash_eval/ranking.py`.
- **Tests:** `pip install pytest`, then `python -m pytest` in this folder. The FLOPs tests also need PyTorch and are skipped without it.

License: CC BY-NC 4.0.
