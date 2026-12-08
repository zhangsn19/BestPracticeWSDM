from datetime import UTC, datetime
from unittest import TestCase

from public_broadcast_sources import benchmark, cues, episodes, match


class BroadcastSourceTests(TestCase):
    first = "The museum catalogue gives the date of the original sitting"
    last = "and lists the artist who made the second pencil study"
    unrelated = "Listeners wrote in about the exhibition opening later this month"

    def spans(self):
        return [
            {"text": self.first + " yesterday", "from_seconds": 0, "to_seconds": 8},
            {"text": self.last, "from_seconds": 8, "to_seconds": 15},
        ]

    def episode(self, name="a", rows=None):
        if rows is None:
            rows = [
                ("00:00:00", self.unrelated),
                ("00:08:20", "Speaker 1: " + self.first),
                ("00:08:29", self.last),
            ]
        return {"guid": name, "state": "available", "cues": rows}

    def test_source_with_context_and_recognition_error(self):
        source = match({"entries": [self.episode()]}, self.spans())["source"]
        self.assertEqual(source["guid"], "a")
        self.assertEqual(
            (source["first_cue"], source["last_cue"]), ("00:08:20", "00:08:29")
        )
        self.assertEqual(source["matched_words"], 20)
        self.assertEqual(len(source["passages"]), 2)

    def test_duplicates_and_separated_phrases(self):
        copies = [self.episode(), self.episode("b")]
        self.assertEqual(match({"entries": copies}, self.spans())["state"], "ambiguous")
        ep = self.episode()
        ep["cues"] += [("00:18:14", self.first), ("00:18:22", self.last)]
        self.assertEqual(
            match({"entries": [ep]}, self.spans())["state"], "ambiguous_passage"
        )
        spread = self.episode(rows=[("00:01:10", self.first), ("01:43:20", self.last)])
        self.assertEqual(
            match({"entries": [spread]}, self.spans())["state"], "no_match"
        )

    def test_input_times_and_missing_speech(self):
        cat = {"entries": [self.episode()]}
        self.assertEqual(match(cat, [])["state"], "insufficient_speech")
        with self.assertRaises(ValueError):
            match(cat, self.spans()[::-1])
        with self.assertRaises(ValueError):
            match(cat, [{**self.spans()[0], "from_seconds": float("nan")}])
        with self.assertRaises(ValueError):
            cues("00:05:10\nFirst\n00:05:00\nSecond")
        self.assertEqual(len(cues("99:59:59\nFirst\n100:00:00\nSecond")), 2)

    def test_feed_dates_host_and_clip_id(self):
        guid = "98765432-aaaa-bbbb-cccc-1234567890ab"
        url = "https://api.omny.fm/orgs/123/clips/" + guid + "/transcript"
        item = f"""<item><guid>{guid}</guid><link>https://omny.fm/shows/art/artist</link>
          <pubDate>Mon, 7 Dec 2026 17:05:00 GMT</pubDate>
          <podcast:transcript type="text/plain" url="{url}"/></item>"""
        before = datetime(2026, 12, 8, tzinfo=UTC)

        def parse(value):
            return episodes(
                f'<rss xmlns:podcast="https://podcastindex.org/namespace/1.0"><channel>{value}</channel></rss>',
                before,
            )

        self.assertEqual([e["guid"] for e in parse(item)], [guid])
        for bad in (
            item.replace(url, url.replace(guid, "wrong")),
            item.replace("api.omny.fm", "example.org"),
            item.replace("https://omny.fm", "http://omny.fm"),
            item.replace("7 Dec", "9 Dec"),
            item.replace("Mon, 7 Dec 2026 17:05:00 GMT", "undated"),
        ):
            self.assertEqual(parse(bad), [])

    def test_frozen_cases_and_missing_episode_controls(self):
        cat = {
            "entries": [
                self.episode(),
                self.episode("b", [("00:00:00", self.unrelated)]),
            ]
        }
        cases = [{"post": "p", "expected": "a"}, {"post": "q", "expected": None}]
        clips = [
            {"post": "q", "state": "no_supported_clip", "spans": []},
            {"post": "p", "state": "transcribed", "spans": self.spans()},
        ]
        report = benchmark(cat, cases, clips)
        self.assertEqual(
            report["search_states"], {"insufficient_speech": 1, "matched": 1}
        )
        self.assertEqual(report["expected_episode_found"], 1)
        self.assertEqual(report["without_expected_episode"], {"no_match": 1})
        with self.assertRaises(ValueError):
            benchmark(cat, cases, clips[1:])
        with self.assertRaises(ValueError):
            benchmark({"entries": []}, cases, clips)
