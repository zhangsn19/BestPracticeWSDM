import json
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import public_record_omissions as study


class RecordOmissionTests(TestCase):
    def test_prefer_shared_citation_and_orient_results_by_the_classified_argument(self):
        day = date(2026, 12, 6)
        at = study.study_bounds(day)[0] + study.HOUR
        post = str((at - 1288834974657) << 22)

        def note(nid, writer, delta, text, url):
            return {
                "tweetId": post,
                "noteId": nid,
                "noteAuthorParticipantId": writer,
                "createdAtMillis": str(at + delta),
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "summary": text + " https://example.org/" + url,
            }

        rows = [
            note("1", "A", 1, "It did not say this.", "record"),
            note("2", "A", 2, "Another account.", "record"),
            note("3", "B", 6, "Another account.", "different"),
            note("4", "C", 90, "It says something else.", "record"),
        ]
        cohort = study.freeze(rows, {"A", "B", "C"}, day, 1)
        (pair,) = cohort["pairs"]
        self.assertEqual((pair["cue"]["note"], pair["peer"]["note"]), ("1", "4"))
        with TemporaryDirectory() as d:
            plan, tags = Path(d, "plan"), Path(d, "tags")
            plan.write_text(json.dumps(cohort))
            tags.write_text(
                json.dumps(
                    {
                        "plan_digest": sha256(plan.read_bytes()).hexdigest(),
                        "model": "m",
                        "labels": {"1": "explicit_record", "4": "silence"},
                    }
                )
            )
            with (
                patch.object(study, "read_release", return_value={"1": "CRH"}),
                patch.object(
                    study, "state_at", side_effect=lambda row, target, horizon: row
                ),
            ):
                result = study.report(plan, tags, Path(d))
        lexical = result["periods"]["earlier"]["all"]["72"]
        semantic = result["silence_vs_explicit_record"]["earlier/first_sample"]["72"]
        self.assertEqual((lexical["net_CRH_lower"], lexical["net_CRH_upper"]), (0, 1))
        self.assertEqual(
            (semantic["net_CRH_lower"], semantic["net_CRH_upper"]), (-1, 0)
        )
        cell = Counter()
        study.compare(cell, "NMR", "CRH", names=("silence", "explicit_record"))
        self.assertEqual(
            (cell["known_pairs"], cell["explicit_record_only_CRH"]), (1, 1)
        )
