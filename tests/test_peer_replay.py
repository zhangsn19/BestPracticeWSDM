from unittest import TestCase

from peer_replay import blind_review, later_sample, metrics, split


class PeerReplayTests(TestCase):
    def test_next_snapshot_does_not_reuse_exposed_or_graded_posts(self):
        row = {"team": "peer", "post": "first", "note": "a", "status": "CRNH"}
        previous = [row, dict(row, post="second", note="b", status="NMR")]
        mature = dict(row, post="second", note="b", status="CRH")
        current = [
            dict(row, note="other"),
            mature,
            mature,
            dict(row, post="seen", note="c"),
            dict(row, team="ours", post="new", note="d"),
            dict(row, post="third", status="NMR"),
        ]
        self.assertEqual(later_sample(current, "ours", ["seen"], previous), [mature])

    def test_grouped_stable_and_excluded(self):
        rows = [
            {"post": str(i), "note": str(i), "team": "peer", "status": "CRH"}
            for i in range(50)
        ]
        check = split(rows, "own", [])
        pid = check["holdout"][0]["post"]
        rows.extend(
            [
                dict(rows[0], post=pid, note="second"),
                dict(rows[0], team="own", note="mine"),
                dict(rows[0], status="NMR", note="pending"),
                rows[0],
            ]
        )
        groups = split(reversed(rows), "own", [pid])
        self.assertEqual(sum(map(len, groups.values())), 51)
        self.assertEqual(sum(r["post"] == pid for r in groups["development"]), 2)
        self.assertEqual(
            {r["post"] for r in groups["holdout"]},
            {r["post"] for r in check["holdout"]} - {pid},
        )

    def test_no_labels_and_no_missing_score_imputation(self):
        rows = [
            {
                "post": "pid",
                "note": "nid",
                "team": "privateTeam",
                "status": "CRH",
                "text": "draft",
            },
            {
                "post": "pid",
                "note": "nid2",
                "team": "privateTeam",
                "status": "CRNH",
                "text": "another",
            },
        ]

        def ask(prompt, schema):
            for field in ("CRH", "CRNH", "privateTeam", "nid"):
                self.assertNotIn(field, prompt)
            return {"0": 80, "1": 80}

        scores = blind_review(rows, {"pid": "original"}, ask)
        self.assertEqual(metrics(rows, scores)["auc"], 0.5)
        self.assertIsNone(metrics(rows, {"nid": 80})["auc"])
        with self.assertRaises(ValueError):
            blind_review(rows, {"pid": "original"}, lambda *a: {"0": True, "1": 80})
