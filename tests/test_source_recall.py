from unittest import TestCase

from audit_citation_controls import find_alternative, summary
from replay_related_sources import related_sources


class SourceRecallTests(TestCase):
    def test_match_requires_rare_terms_and_excludes_the_donor(self):
        story = "Greenland weather balloon radar event"
        ctx = {str(i): "general statement" for i in range(100)}
        ctx.update(donor=story, target=story, weak="general statement")
        seeds = {"donor": story + " https://example.org/a"}
        result = related_sources(ctx, seeds, {"donor", "target", "weak"})
        self.assertEqual(set(result), {"target"})
        self.assertEqual(result["target"][1:], ("donor", ["https://example.org/a"]))

    def test_same_host_control_rejects_same_post_path_or_content_and_counts_errors(
        self,
    ):
        base = "https://example.org/item"
        pool = {
            "example.org": {
                base + "?tag=a": ("q", {"one", "two", "three"}),
                base + "-2": ("p", {"one", "two", "three"}),
                base + "-3": ("q", {"weather", "two", "three"}),
                base + "-4": ("q", {"boats", "rivers", "ferries"}),
            }
        }
        self.assertEqual(
            find_alternative("p", base, "weather balloon radar", pool, "seed"),
            base + "-4",
        )
        c = {
            (v, m): (v == "original", m == "explicit_open")
            for m in ("standard", "explicit_open")
            for v in ("original", "same_host_swap", "unrelated_reference")
        }
        bad = dict(c)
        bad["same_host_swap", "explicit_open"] = None
        result = summary([c, bad])
        self.assertEqual(result["same_host_swap"]["pairs_with_error"], 1)
        self.assertEqual(result["original"]["standard"]["approved"], 2)
        self.assertEqual(result["unrelated_reference"]["standard"]["approved"], 0)
