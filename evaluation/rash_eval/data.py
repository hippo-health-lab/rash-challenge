"""Reading files, and checking that a predictions file has the right format."""
import json

MAX_DIFFERENTIAL = 5

# Field names of the 14 morphological descriptors.
DESCRIPTORS = [
    "type_of_lesion", "site", "count", "arrangement", "size", "color_pattern", "border",
    "surface_changes", "exudate_or_discharge", "surrounding_skin_changes", "secondary_changes",
    "pattern_or_shape", "additional_notes", "overall_description",
]


def norm(name):
    """Capital letters and extra spaces do not matter. Spelling does."""
    return " ".join(name.lower().split()) if isinstance(name, str) else None


def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def read_jsonl(path):
    """Return ({case id: row}, [problems]). If an id appears twice, the last line counts."""
    rows, problems = {}, []
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                case_id = str(row["id"])
            except (ValueError, KeyError, TypeError):
                problems.append(f"line {n}: not valid JSON with an 'id'")
                continue
            if case_id in rows:
                problems.append(f"line {n}: {case_id} appears more than once, the last line counts")
            rows[case_id] = row
    return rows, problems


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def check_labels(labels, classes):
    """Stop if a reference label is not on the fixed list: that is our mistake, not a team's."""
    allowed = {norm(c) for c in classes["h2"]}
    wrong = sorted(c for c, row in labels.items() if norm(row.get("h2")) not in allowed)
    if not labels or wrong:
        raise ValueError(f"labels file is empty, or has diagnoses that are not on the list: {wrong[:5]}")


def check_predictions(case_ids, preds, classes, phase):
    """Return a list of format problems. An empty list means that the file is fine."""
    groups, conditions = {norm(c) for c in classes["h1"]}, {norm(c) for c in classes["h2"]}
    problems = []
    for case_id in sorted(case_ids):
        if case_id not in preds:
            problems.append(f"{case_id}: no prediction")
            continue
        p = preds[case_id]
        if norm(p.get("h1")) not in groups:
            problems.append(f"{case_id}: h1 '{p.get('h1')}' is not on the list of disease groups")
        if norm(p.get("h2")) not in conditions:
            problems.append(f"{case_id}: h2 '{p.get('h2')}' is not on the list of conditions")
        ddx = p.get("ddx")
        if not isinstance(ddx, list) or not ddx:
            problems.append(f"{case_id}: ddx must be a list of 1 to {MAX_DIFFERENTIAL} conditions")
        else:
            if len(ddx) > MAX_DIFFERENTIAL:
                problems.append(f"{case_id}: ddx has {len(ddx)} entries, "
                                f"only the first {MAX_DIFFERENTIAL} count")
            for entry in ddx[:MAX_DIFFERENTIAL]:
                if norm(entry) not in conditions:
                    problems.append(f"{case_id}: ddx entry '{entry}' is not on the list")
        if phase == 2:
            answers = p.get("descriptors")
            answers = answers if isinstance(answers, dict) else {}
            for name in DESCRIPTORS:
                if not is_text(answers.get(name)):
                    problems.append(f"{case_id}: descriptor '{name}' is missing or empty")
            for name in sorted(set(answers) - set(DESCRIPTORS)):
                problems.append(f"{case_id}: unknown descriptor '{name}'")
    extra = set(preds) - set(case_ids)
    if extra:
        problems.append(f"{len(extra)} predicted ids are not in the case list and are ignored")
    return problems
