import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import eligible_precheck_study as study
from cnapi import legacy_auth

DAY = date(2026, 12, 7)
CUTOFF = study.cutoff_ms(DAY)


def post_at(at):
    return str((at - 1288834974657) << 22)


def note(n, at, p=None):
    return {
        "tweetId": p or post_at(at - 1000),
        "noteId": n,
        "summary": "A sourced claim. https://example.org/ref",
        "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
        "createdAtMillis": str(at),
    }


def status(r, label, lag):
    return {
        "noteId": r["noteId"],
        "createdAtMillis": r["createdAtMillis"],
        "currentStatus": label or "NMR",
        "firstNonNMRStatus": label,
        "timestampMillisOfFirstNonNMRStatus": str(int(r["createdAtMillis"]) + lag)
        if label
        else "",
    }


class EligiblePrecheckTests(TestCase):
    def test_complete_window_and_missing_labels_survive_older_selection(self):
        notes = [note(str(i), CUTOFF - 100000 + i) for i in range(5)] + [
            note("young", CUTOFF + 1)
        ]
        history = [
            status(notes[0], "CRH", 72 * study.HOUR),
            status(notes[1], "CRH", 72 * study.HOUR + 1),
            status(notes[2], "CRNH", study.HOUR),
            status(notes[3], "", 0),
            status(notes[5], "CRH", 0),
        ]
        mature, young, c = study.cohort(
            {r["tweetId"] for r in notes}, notes, history, DAY
        )
        self.assertEqual(
            [r.outcome for r in mature],
            ["early_crh", "other", "early_crnh", "other", None],
        )
        self.assertEqual(
            ([r.note for r in young], c["missing_history"]), (["young"], 1)
        )
        selection, _, population = study.select(mature, 6)
        self.assertEqual(population["representatives"]["unknown"], 1)
        self.assertEqual(selection["early_crh"], [mature[0]])

    def test_same_post_selection_and_per_post_ineligibility_cache(self):
        a = study.Example("1", "12", 1, "one", (), "early_crh")
        b = study.Example("1", "13", 10, "two", (), "other")
        f = study.Example("1", "14", 2 * study.HOUR, "three", (), "other")
        _, pairs, _ = study.select([a, b, f], 10)
        self.assertEqual(pairs, [(a, b)])
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                study,
                "claim_opinion_score",
                side_effect=study.IneligibleEvaluationError(),
            ) as score,
        ):
            path = Path(tmp) / "scores.db"
            first, calls, stopped = study.evaluate([a, b], path, 5, "2026-12-08")
            again, more, _ = study.evaluate([a, b, f], path, 5, "2026-12-08")
            self.assertEqual((calls, more, score.call_count, stopped), (1, 0, 1, None))
            self.assertEqual(first["12"], (None, "post_ineligible"))
            self.assertEqual(again["14"], (None, "post_ineligible"))
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                study, "claim_opinion_score", side_effect=RuntimeError("HTTP 403")
            ),
        ):
            out, n, stopped = study.evaluate(
                [a, b], Path(tmp) / "scores.db", 2, "2026-12-08"
            )
            self.assertEqual((n, stopped), (1, "403"))
            self.assertEqual({x[1] for x in out.values()}, {"unchecked", "403"})

    def test_evaluate_403_is_post_specific_only_for_documented_problem_text(self):
        response = Mock(status_code=403)
        cmd = ["-X", "POST", "/2/notes/evaluate", "-d", "{}"]
        with (
            patch.dict(
                legacy_auth.os.environ, {key: "example" for key in legacy_auth.ENV_KEYS}
            ),
            patch.object(legacy_auth.requests, "request", return_value=response),
        ):
            response.json.return_value = {"detail": study.INELIGIBLE_DETAIL}
            with self.assertRaises(study.IneligibleEvaluationError):
                legacy_auth.request(cmd)
            response.json.return_value = {"detail": "permission denied"}
            with self.assertRaises(RuntimeError) as err:
                legacy_auth.request(cmd)
            self.assertIs(type(err.exception), RuntimeError)

    def test_followup_accepts_only_original_identity_after_common_maturity(self):
        notes = [note(str(i), CUTOFF - 3600000 * i) for i in range(3)]
        entries = [
            {
                "note": r["noteId"],
                "post": r["tweetId"],
                "created_ms": int(r["createdAtMillis"]),
                "digest": study.sha256(r["summary"].encode()).hexdigest(),
                "score": -0.2,
            }
            for r in notes
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_text(
                json.dumps(
                    {
                        "snapshot": "2026-12-06",
                        "date_evaluated": "2026-12-07",
                        "notes": entries,
                    }
                )
            )
            hist = [status(r, "CRH", study.HOUR) for r in notes[:2]]
            notes[1]["summary"] = "changed"
            info = study.followup(path, DAY, notes, hist)["per_score_band"][
                "nonpositive"
            ]
            self.assertEqual(
                info,
                {
                    "selected": 3,
                    "early_crh": 1,
                    "missing_exact_note": 1,
                    "unknown_history": 1,
                },
            )
