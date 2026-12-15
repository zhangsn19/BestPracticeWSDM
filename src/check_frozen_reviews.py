"""Offline check of saved reviewer outputs. No retrieval or publishing calls."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from data_models import PostWithContext, ProposedMisleadingNote
from note_writer import blind_check, pair_review


def replay(data, saved):
    status = data["status"]
    if status in ("original_unavailable", "unverified"):
        return {"status": status}
    if status != "graded" or saved["baseline"] != status:
        raise ValueError("Incomplete frozen case")
    post = PostWithContext.model_validate(data["post"])
    note = ProposedMisleadingNote.model_validate(data["note"])
    old = saved["new_audit"]
    responses = {
        id(pair_review.SCHEMA): "pair_review", id(pair_review.CHALLENGE): "counterexample_review",
        id(pair_review.IMPLICATION): "implication_review", id(blind_check.PLAN): "blind_question",
        id(blind_check.ANSWER): "blind_answer",
    }

    def recorded(prompt, schema, **options):
        name = responses[id(schema)]
        if options.get("search") is not False or name not in old:
            raise ValueError("New review needs fresh evidence")
        return {field: old[name][field] for field in schema["required"]}

    audit = {key: data["audit"][key] for key in ("claim_review", "claim_verdict")}
    with patch.object(pair_review, "get_grok_search_json_response", recorded), patch.object(
            blind_check, "get_grok_search_json_response", recorded):
        points = pair_review.grade(post, note, audit, None)
    return {"status": "passed" if points is not None else "withheld",
            "points": audit["pair_review"]["points"]}


def evaluate(folder):
    cases = {}
    for path in sorted(folder.glob("*.json")):
        if not path.stem.isdecimal():
            continue
        original, final = path.read_bytes(), path.with_suffix(".final").read_bytes()
        row = replay(json.loads(original), json.loads(final))
        row["digest"] = sha256(sha256(original).digest() + sha256(final).digest()).hexdigest()
        cases[path.stem] = row
    if not cases or not any("points" in r for r in cases.values()):
        raise ValueError("No graded cases")
    return cases


def compare(reference, candidate):
    changed = {}
    for key in sorted(set(reference) | set(candidate)):
        before, after = reference.get(key), candidate.get(key)
        if not before or not after or before["digest"] != after["digest"]:
            changed[key] = "inputs"
        elif before["status"] != after["status"]:
            changed[key] = "decision"
        elif before.get("points") != after.get("points"):
            changed[key] = "score"
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--initialize", action="store_true")
    args = parser.parse_args()
    cases = evaluate(args.folder)
    if args.initialize:
        with args.reference.open("x", encoding="utf8") as output:
            json.dump(cases, output, indent=2)
    changes = compare(json.loads(args.reference.read_text(encoding="utf8")), cases)
    print(json.dumps({"graded": sum("points" in row for row in cases.values()),
                      "total": len(cases), "changes": changes}))
    raise SystemExit(bool(changes))
