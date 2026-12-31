"""Rank all teams from the result files that score.py saved.

    python rank.py results/*.json --out ranking.json

Prints the ranking and saves it with confidence intervals, rank stability and pairwise tests.
"""
import argparse
import json

from rash_eval.data import read_json
from rash_eval.ranking import Teams, rank_teams
from rash_eval.statistics import bootstrap, permutation_tests


def main():
    a = argparse.ArgumentParser(description="Rank all teams.")
    a.add_argument("results", nargs="+", help="result files of all teams, same phase")
    a.add_argument("--out", default="ranking.json")
    a.add_argument("--bootstrap", type=int, default=1000, help="bootstrapped test sets (0 = skip)")
    a.add_argument("--permutations", type=int, default=10000, help="permutations per pair (0 = skip)")
    a.add_argument("--seed", type=int, default=2027)
    args = a.parse_args()

    teams = Teams([read_json(p) for p in args.results])
    ranking = rank_teams(teams)
    if args.bootstrap:
        ranking["bootstrap"] = bootstrap(teams, args.bootstrap, args.seed)
    if args.permutations:
        ranking["permutation_tests"] = permutation_tests(teams, args.permutations, args.seed)

    names = list(ranking["weights"])
    print("Place  Team".ljust(27) + "".join(n.rjust(16) for n in names) + "   Combined rank")
    for row in ranking["table"]:
        cells = "".join(f"{row['scores'][n]:.4g} ({row['ranks'][n]:g})".rjust(16) for n in names)
        print(f"{row['place']:<7g}{row['team'][:19]:20}" + cells + f"{row['combined_rank']:16.3f}")
    print("Numbers in brackets are ranks, 1 = best.")
    print("Finalists:" if teams.phase == 1 else "Winner:", ", ".join(ranking.get("finalists") or ranking["winner"]))
    for note in ranking["notes"]:
        print("NOTE:", note)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(ranking, f, indent=1)
    print("saved to", args.out)


if __name__ == "__main__":
    main()
