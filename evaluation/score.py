"""Score one team.

    python score.py --labels examples/labels.jsonl --predictions examples/predictions/team_a.jsonl \
                    --classes examples/classes.json --phase 2 --judge standin --flops 8.1e13

Prints the scores and saves everything, including the score of every case, to results/<team>.json.
Add --check to only check the format of the predictions file.
"""
import argparse
import json
import os
import sys

from rash_eval.data import check_predictions, read_json, read_jsonl
from rash_eval.judge import JUDGES
from rash_eval.scoring import score_team


def main():
    a = argparse.ArgumentParser(description="Score one team's predictions.")
    a.add_argument("--labels", required=True, help="reference annotations (.jsonl)")
    a.add_argument("--predictions", required=True, help="the team's answers (.jsonl)")
    a.add_argument("--classes", required=True, help="fixed lists of disease groups (h1) and conditions (h2)")
    a.add_argument("--phase", type=int, choices=[1, 2], required=True)
    a.add_argument("--team", help="team name (default: name of the predictions file)")
    a.add_argument("--judge", choices=sorted(JUDGES), help="phase 2: which LLM judge to use")
    a.add_argument("--flops", type=float, help="phase 2: FLOPs on the standard input, see rash_eval/complexity.py")
    a.add_argument("--out", default="results", help="folder for the result file")
    a.add_argument("--check", action="store_true", help="only check the format")
    args = a.parse_args()

    labels, label_problems = read_jsonl(args.labels)
    if label_problems:
        sys.exit("Problem in the labels file: " + "; ".join(label_problems[:5]))
    preds, problems = read_jsonl(args.predictions)
    classes = read_json(args.classes)

    if args.check:
        problems += check_predictions(labels, preds, classes, args.phase)
        print("\n".join(problems[:50]))
        print(f"{len(labels)} cases, {len(preds)} predictions, {len(problems)} problems")
        sys.exit(1 if problems else 0)

    if args.phase == 2 and not args.judge:
        a.error("phase 2 needs --judge")
    team = args.team or os.path.splitext(os.path.basename(args.predictions))[0]
    result = score_team(team, labels, preds, classes, args.phase, JUDGES.get(args.judge), args.judge, args.flops)
    result["problems"] = problems + result["problems"]

    print(f"{team}, phase {args.phase}, {len(labels)} cases")
    for name, value in result["scores"].items():
        if name != "cases":
            print(f"  {name:14}", "not measured" if value is None else f"{value:.4g}")
    if args.judge == "standin":
        print("  WARNING: descriptors were scored with the stand-in, not with the real LLM judge.")
    if result["flagged_for_missing_cases"]:
        print("  FLAG: more than 10% of the cases have no answer.")
    if result["problems"]:
        print(f"  {len(result['problems'])} format problems, first ones:", *result["problems"][:5], sep="\n    ")
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, team + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("  saved to", path)


if __name__ == "__main__":
    main()
