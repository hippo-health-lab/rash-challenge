"""Makes the example files in this folder. Everything is invented: no patients, no real annotations."""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = {
    "h1": ["group one", "group two", "group three"],
    "h2": ["condition a", "condition b", "condition c", "condition d", "condition e", "condition f"],
}
GROUP = {c: CLASSES["h1"][i // 2] for i, c in enumerate(CLASSES["h2"])}
WORDS = "round oval red brown small large single many raised flat dry smooth left right upper lower".split()
FIELDS = [
    "type_of_lesion", "site", "count", "arrangement", "size", "color_pattern", "border",
    "surface_changes", "exudate_or_discharge", "surrounding_skin_changes", "secondary_changes",
    "pattern_or_shape", "additional_notes", "overall_description",
]


def write(name, rows):
    path = os.path.join(HERE, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def main():
    rng = random.Random(1)
    labels = []
    for i in range(60):
        condition = rng.choices(CLASSES["h2"], [8, 6, 4, 3, 2, 2])[0]
        labels.append({
            "id": f"case_{i:04d}", "patient_id": f"patient_{i * 5 // 6:03d}",
            "cohort": "cohort 1" if i < 40 else "cohort 2",
            "skin_tone": rng.choice(["V-VI", "III-IV"] if i < 40 else ["I-II", "III-IV"]),
            "h1": GROUP[condition], "h2": condition,
            "descriptors": {f: " ".join(rng.sample(WORDS, 3)) for f in FIELDS},
        })
    write("labels.jsonl", labels)
    with open(os.path.join(HERE, "classes.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(CLASSES, f, indent=1)
    for team, skill in [("team_a", 0.8), ("team_b", 0.6), ("team_c", 0.4)]:
        rows = []
        for x in labels:
            others = [c for c in CLASSES["h2"] if c != x["h2"]]
            rng.shuffle(others)
            order = [x["h2"]] + others if rng.random() < skill else others[:4] + [rng.choice([x["h2"], others[4]])]
            rows.append({"id": x["id"], "h1": GROUP[order[0]], "h2": order[0], "ddx": order[:5],
                         "descriptors": {f: t if rng.random() < skill else " ".join(rng.sample(WORDS, 3))
                                         for f, t in x["descriptors"].items()}})
        write(f"predictions/{team}.jsonl", rows)


if __name__ == "__main__":
    main()
