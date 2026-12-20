from unittest import TestCase

import public_rank
from rising_posts import Pace


class PublicRankTests(TestCase):
    def test_strong_verified_drafts_shortcut_comparison_but_never_skip_it(self):
        delay = public_rank.comparison_fraction
        self.assertLess(delay(3, .9), delay(3, .1))
        self.assertLess(delay(3, .1), delay(0, .1))
        self.assertLessEqual(delay(-9, 0), 1.)
        self.assertGreaterEqual(delay(100, 1), .25)
        self.assertGreater(delay(-2, .8), .8)

    def test_fresh_post_can_outrank_an_older_source_lead(self):
        def priority(age, lead=False):
            return public_rank.priority(
                age_hours=age, has_source_lead=lead, has_reader_hint=False, context_complete=True
            )

        self.assertGreater(priority(2), priority(12, lead=True))
        self.assertGreater(priority(6, lead=True), priority(2))
        for hour in (6, 12):
            self.assertAlmostEqual(priority(hour - .001), priority(hour + .001), places=3)

    def test_single_reading_is_not_measured_growth(self):
        for pace in (None, Pace("unknown", 100_000, 25_000), Pace("flat", 0, 0, 0)):
            self.assertEqual(public_rank.growth_signal(pace), 0)

    def test_short_sample_captures_acceleration_before_five_minute_confirmation(self):
        slow = public_rank.growth_signal(Pace("unknown", 500, 125, 100))
        steady = public_rank.growth_signal(Pace("unknown", 500, 125, 5000))
        accelerating = public_rank.growth_signal(Pace("unknown", 500, 125, 5000, .8))
        confirmed = public_rank.growth_signal(Pace("rising", 5000, 5000, 5000, .8))
        self.assertLess(0, slow)
        self.assertLess(slow, steady)
        self.assertLess(steady, accelerating)
        self.assertLess(accelerating, confirmed)
        self.assertLessEqual(confirmed, 1)

    def test_confirmed_rate_still_matters_when_recent_traffic_is_equal(self):
        spike = public_rank.growth_signal(Pace("rising", 1000, 1000, 5000))
        sustained = public_rank.growth_signal(Pace("rising", 5000, 5000, 5000))
        self.assertLess(spike, sustained)

    def test_signed_evaluation_can_outweigh_a_growth_advantage_without_a_cutoff(self):
        def rank(score, growth=.8):
            return public_rank.publication_priority(.8, score, age_hours=2, early_growth=growth)

        self.assertGreater(rank(-3), 0)
        self.assertLess(rank(-3), rank(-1))
        self.assertLess(rank(-1), rank(1, growth=0))
        self.assertAlmostEqual(rank(-.0001), rank(.0001), places=3)

    def test_freshness_and_growth_break_ties_without_erasing_weak_review(self):
        rank = public_rank.publication_priority
        older = rank(.8, .5, age_hours=24, early_growth=0)
        recent = rank(.8, .5, age_hours=2, early_growth=0)
        rising = rank(.8, .5, age_hours=2, early_growth=.8)
        self.assertLess(older, recent)
        self.assertLess(recent, rising)
        self.assertLess(rank(.2, 3, age_hours=0, early_growth=1, reader_score=1), older)

    def test_reader_score_is_optional_and_has_limited_influence(self):
        def rank(reader):
            return public_rank.publication_priority(
                .8, .5, age_hours=3, early_growth=.3, reader_score=reader
            )

        self.assertLess(rank(0), rank(None))
        self.assertLess(rank(None), rank(1))
        self.assertLessEqual(rank(1) - rank(0), .050001)
        self.assertEqual(rank(None), rank(float('nan')))
