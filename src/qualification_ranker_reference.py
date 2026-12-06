"""Freeze the team's pre-publication structural-score median using official test note texts."""

import argparse
import json
import math
import sqlite3
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import median

import dotenv

from check_scores import get_all_test_notes_written
from public_draft_ranker import load_shadow, shadow_prediction
from research_plan import save_plan

FILENAME = "draft-ranker-qualification-reference.json"


def freeze(directory, notes, as_of):
    path = directory / "public-draft-ranker.json"
    model = load_shadow(path)
    if model is None or as_of.tzinfo is None:
        raise ValueError("Expected frozen ranking weights and a timezone-aware cutoff")
    scores, seen = [], {}
    for n in notes:
        nid = str(n["id"])
        if ((int(nid) >> 22) + 1288834974657) > as_of.timestamp() * 1000:
            continue
        text = (n.get("info") or {}).get("text") or ""
        digest = sha256(text.encode()).hexdigest()
        if nid in seen:
            if seen[nid] != digest:
                raise ValueError("Inconsistent official text for one note ID")
            continue
        seen[nid] = digest
        if prediction := shadow_prediction(path, text):
            scores.append(prediction["value"])
    if len(set(scores)) < 2:
        raise ValueError("Need at least two distinct scores from official test notes")
    cutoff = median(scores)
    reference = {
        "model_id": model[0],
        "frozen_at_utc": as_of.astimezone(UTC).isoformat(),
        "qualification_median": cutoff,
        "official_test_notes": len(seen),
        "scored_texts": len(scores),
        "above_qualification_median": sum(v > cutoff for v in scores),
        "public_training_median": model[2],
        "above_public_training_median": sum(v > model[2] for v in scores),
        "reference_sha256": sha256(
            json.dumps(sorted(seen.items())).encode()
        ).hexdigest(),
        "method": "Median score of available official test note texts posted by the freeze time. Grades are not inputs. Only subsequent predictions using these frozen weights can enter the prospective comparison.",
    }
    save_plan(directory / FILENAME, reference)
    return reference


def read(directory):
    try:
        ref = json.loads((directory / FILENAME).read_text())
        at = datetime.fromisoformat(ref["frozen_at_utc"])
        median_score = ref["qualification_median"]
        if (
            isinstance(ref["model_id"], str)
            and at.tzinfo
            and type(median_score) in (float, int)
            and math.isfinite(median_score)
        ):
            return ref, at.timestamp()
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        pass
    return {}, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    args = parser.parse_args()
    dotenv.load_dotenv()
    freeze_at = datetime.now(UTC)
    receipts = get_all_test_notes_written()
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        if conn.execute("""SELECT 1 FROM state WHERE key='admitted' AND value='true'
            UNION ALL SELECT 1 FROM submissions WHERE mode='public' LIMIT 1""").fetchone():
            raise SystemExit(
                "Qualification reference must be frozen before public service"
            )
        print(json.dumps(freeze(args.db.parent, receipts, freeze_at), indent=2))
