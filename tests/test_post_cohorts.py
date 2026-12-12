import unittest
from types import SimpleNamespace

from post_cohorts import cluster, monthly_fit, rank_pool


class PostCohortTests(unittest.TestCase):
    def test_url_digits_are_not_a_numeric_claim(self):
        fit = monthly_fit()
        self.assertIsNone(cluster("https://t.co/123456789012345", fit))
        text = "The city recorded 512 incidents yesterday."
        self.assertEqual(cluster(text, fit), fit["numeric"])
        self.assertNotEqual(cluster("A city update https://t.co/123", fit), fit["numeric"])

    def test_trial_only_moves_near_ties(self):
        fit = monthly_fit()
        ordinary = "A city update about recent incidents"
        numeric = "The city recorded 512 incidents yesterday."
        posts = {"a": ordinary, "b": numeric, "c": ordinary, "d": numeric, "e": ordinary}
        visible = {pid: SimpleNamespace(post=SimpleNamespace(text=text)) for pid, text in posts.items()}
        rows = [
            (3, True, 0, False, 900, 0, "a"),
            (3, True, 0, False, 700, 0, "b"),
            (3, True, 0, False, 1200, 0, "c"),
            (2, True, 0, False, 2000, 0, "d"),
            (3, True, 0, True, 20, 0, "e"),
        ]
        baseline, proposed, _ = rank_pool(rows, visible, fit)
        self.assertEqual([r[-1] for r in baseline], list("ecabd"))
        self.assertEqual([r[-1] for r in proposed], list("ecbad"))
