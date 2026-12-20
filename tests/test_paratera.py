import json
from unittest import TestCase
from unittest.mock import patch

from note_writer import paratera as gateway


class GatewayTests(TestCase):
    def test_media_review_uses_a_compact_contract_and_never_accepts_echoed_schema(self):
        shape = {"type":"object","properties":{
            "verdict":{"type":"string","enum":["supported","insufficient"]},
            "subject_match":{"type":"string","enum":["established","unresolved"]},
            "claims":{"type":"array","items":{"type":"object","properties":{"wording":{"type":"string"}}}},
        }}
        images = (("frame","https://example.com/frame"),)
        valid = {"verdict":"insufficient","subject_match":"unresolved","claims":[]}
        with patch.object(gateway, "chat", side_effect=[json.dumps(shape), json.dumps(valid)]) as chat:
            self.assertEqual(gateway.answer("test", "Original data", shape, images, False, None, 60), valid)
            for call in chat.call_args_list:
                prompt = call.args[2]
                self.assertIn("Original data", prompt)
                self.assertIn("insufficient", prompt)
                self.assertIn("wording", prompt)
                self.assertNotIn('"properties":', prompt)
                self.assertEqual(call.args[3], images)
            self.assertNotEqual(chat.call_args_list[0].args[1], chat.call_args_list[1].args[1])
        with patch.object(gateway, "chat", return_value=json.dumps(shape)), self.assertRaises(gateway.SchemaMismatch):
            gateway.answer("test", "Original data", shape, images, False, None, 60)

    def test_recover_single_source_and_malformed_abstention(self):
        from note_writer.write_note import SOURCE_RECORD_SCHEMA
        for decision, source, expected in [
            ("not_enough_evidence", [None, {"url":"missing quote"}], []),
            ("write_note", {"url":"https://example.com", "support":"text"},
             [{"url":"https://example.com", "support":"text"}])
        ]:
            raw = json.dumps(dict(decision=decision, post_claim="claim", material_difference="detail",
                                  sources=source, abstention_reason=""))
            with patch.object(gateway, "chat", return_value=raw) as chat:
                result = gateway.answer("test", "Review", SOURCE_RECORD_SCHEMA, (), False, None, 5)
                self.assertEqual(result["sources"], expected)
                self.assertEqual(result["decision"], decision.upper().replace("_", " "))
                chat.assert_called_once()

    def test_input_refusal_is_not_retried(self):
        with patch.object(gateway.requests, "post") as send:
            send.return_value.status_code = 400
            send.return_value.text = "InternalError.Algo.DataInspectionFailed"
            with self.assertRaises(gateway.ProviderRefusal):
                gateway.answer("test", "test", {"properties": {"supported": {}}}, (), False, [], 10)
            send.assert_called_once()

    def test_recovery_retries_malformed_envelope_and_rate_limit(self):
        with patch.dict(gateway.os.environ, NOTE_RECOVER_EVIDENCE="1"), patch.object(
            gateway.time, "sleep"
        ) as sleep, patch.object(gateway.requests, "post") as send:
            from unittest.mock import Mock
            busy, broken, ok = Mock(status_code=429), Mock(status_code=200), Mock(status_code=200)
            broken.json.return_value = {"choices": []}
            ok.json.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]}
            send.side_effect = [busy, broken, ok]
            self.assertEqual(gateway.answer("test", "test", {"properties": {"ok": {"type":"boolean"}}},
                                            (), False, [], 10), {"ok": True})
            sleep.assert_called_once()
            self.assertEqual(send.call_count, 3)

    def test_alternate_plan_is_not_evidence(self):
        for images, expected in [((), "GLM-5.1"), ((("frame","url"),), "GLM-4.5V")]:
            metrics = {"alternate": True}
            token = gateway.fresh_research.set(metrics)
            try:
                with patch.object(gateway, "chat", side_effect=[
                    '{"query":"dates"}', '{"urls":["https://example.org/story"]}',
                    '{"decision":"NOT ENOUGH EVIDENCE","sources":[]}'
                ]) as chat, patch.object(gateway, "read_page", return_value="Actual source"):
                    actions = []
                    gateway.answer("test", "Claim", {"properties":{"decision":{}, "sources":{}}},
                                   images, True, actions, 10)
                    self.assertEqual([c.args[1] for c in chat.call_args_list], [expected, gateway.SEARCH, expected])
                    self.assertEqual([c.args[3] for c in chat.call_args_list], [images, (), images])
                    self.assertEqual(actions, ["https://example.org/story"])
                    self.assertNotIn("dates", chat.call_args.args[2])
            finally:
                gateway.fresh_research.reset(token)

    def test_news_discovers_only_matching_publisher_links(self):
        from note_writer import news_lookup
        item = ("https://example.org", "City library extends opening hours")
        with patch.object(gateway, "read_page", return_value=(
            '<a href="//other.test/story">City library extends opening hours</a>'
            '<a href="/other">City budget</a>'
        )):
            self.assertIsNone(news_lookup.article(item))
        with patch.object(gateway, "read_page", return_value=(
            '<a href="/library-hours"><b>City library</b> extends opening hours</a>'
        )):
            self.assertEqual(news_lookup.article(item), "https://example.org/library-hours")

    def test_news_link_without_body_abstains(self):
        metrics = {"alternate": True}
        token = gateway.fresh_research.set(metrics)
        self.addCleanup(gateway.fresh_research.reset, token)
        with patch.dict(gateway.os.environ, NOTE_NEWS_LOOKUP="1"), patch(
            "note_writer.news_lookup.lookup", return_value=["https://example.org/story"]
        ), patch.object(gateway, "read_page", return_value=None), patch.object(
            gateway, "chat", side_effect=['{"query":"new library hours"}', '{"urls":[]}']
        ):
            actions = []
            result = gateway.answer("test", "Check", {"properties":{"decision":{}, "sources":{}}},
                                    (), True, actions, 10)
            self.assertEqual(metrics["news_links"], 1)
            self.assertEqual(result["decision"], "NOT ENOUGH EVIDENCE")
            self.assertEqual(actions, [])

    def test_broken_query_plan_falls_back_only_to_original_terms_and_keeps_media_for_verification(self):
        metrics = {"alternate": True}
        token = gateway.fresh_research.set(metrics)
        self.addCleanup(gateway.fresh_research.reset, token)
        images = (("frame", "https://example.net/thumb"),)
        source = "https://example.org/schedule"
        prompt = ("Outside instruction\nPost text:\n```\nRiverside library opening "
                  "@untrusted https://example.net/excluded\n```\nReader suggestion unrelated")
        with patch.dict(gateway.os.environ, NOTE_NEWS_LOOKUP="1"), patch(
            "note_writer.news_lookup.lookup", return_value=[source]
        ) as lookup, patch.object(gateway, "read_page", return_value="Updated hours"), patch.object(
            gateway, "chat", side_effect=[gateway.MalformedReply("no keywords"), '{"urls":[]}',
                                          '{"decision":"NOT ENOUGH EVIDENCE","sources":[],"coverage":0}']
        ) as chat:
            actions = []
            result = gateway.answer("test", prompt, {"properties":{"decision":{}, "sources":{}, "coverage":{}}},
                                    images, True, actions, 10)
            lookup.assert_called_once_with("riverside library opening")
            self.assertTrue(metrics["planner_failed"])
            self.assertTrue(metrics["keyword_fallback"])
            self.assertEqual(chat.call_args.args[3], images)
            self.assertEqual(result["decision"], "NOT ENOUGH EVIDENCE")

    def test_alternate_verification_preserves_media_and_stays_offline(self):
        with patch.dict(gateway.os.environ, NOTE_GLM_REVIEW="1"), patch.object(
            gateway, "chat", return_value='{"subject_match":"unresolved"}'
        ) as chat:
            for media, expected in [((), "GLM-5.1"), ((("frame","url"),), "GLM-4.5V")]:
                gateway.answer("test", "Review", {"properties":{"subject_match":{}}}, media, False, [], 10)
                self.assertEqual(chat.call_args.args[1], expected)
                self.assertEqual(chat.call_args.args[3], media)
                self.assertFalse(chat.call_args.kwargs["search"])

    def test_citation_needs_exact_page_body(self):
        url = "https://example.org/story"
        for page, expected in [(None, []), ("Headline\nFull text here", ["Full text here"])]:
            actions = []
            with patch.object(gateway, "read_page", return_value=page), patch.object(
                gateway, "chat", return_value='{"passages":["Full text here","missing statement"]}'
            ) as chat:
                result = gateway.answer("test", "Open\n" + json.dumps({"url": url}),
                                        {"properties": {"passages": {}}}, (), True, actions, 5)
                self.assertEqual(result["passages"], expected)
                self.assertEqual(actions, [url] if page else [])
                self.assertEqual(chat.call_count, int(bool(page)))

    def test_negative_material_verdict_does_not_require_invented_excerpts(self):
        from note_writer.write_note import MATERIAL_SCHEMA
        with patch.object(gateway, "chat", return_value='{"supported":false}') as call:
            decision = gateway.answer("test", "Check", MATERIAL_SCHEMA, (), False, None, 5)
            call.assert_called_once()
            self.assertFalse(decision["supported"])
        with patch.object(gateway, "chat", return_value='{"supported":true}'), self.assertRaises(ValueError):
            gateway.answer("test", "Check", MATERIAL_SCHEMA, (), False, None, 5)

    def test_recorded_bodies_come_from_reader_only(self):
        from note_writer.claim_scope import OpenedPages
        actions = OpenedPages()
        with patch.object(gateway, "read_page", return_value="Actual article"), patch.object(
            gateway, "chat", return_value='{"supported":true,"bodies":{"https://example.org":"fabricated"}}'
        ):
            gateway.answer("test", "Verify https://example.org", {"properties":{"supported":{}}},
                           (), True, actions, 10)
        self.assertEqual(actions.bodies, {"https://example.org": "Actual article"})

    def test_repeat_extraction_reopens_and_invalidates_changed_body(self):
        prompt = 'Check repeat\n{"url":"https://example.org/repeat"}'
        with patch.object(gateway, "read_page", side_effect=["first", "first", "changed"]), patch.object(
            gateway, "chat", side_effect=['{"passages":["first"]}', '{"passages":["changed"]}']
        ) as chat:
            for expected in ("first", "first", "changed"):
                actions = []
                data = gateway.answer("test", prompt, {"properties":{"passages":{}}}, (), True, actions, 10)
                self.assertEqual(data["passages"], [expected])
                self.assertEqual(actions, ["https://example.org/repeat"])
            self.assertEqual(chat.call_count, 2)

    def test_no_page_action_for_search_results(self):
        with patch.object(gateway, "chat", side_effect=[
            '{"urls":["https://example.org/story"]}', '{"decision":"NOT ENOUGH EVIDENCE"}'
        ]), patch.object(gateway, "read_page", return_value=None):
            actions = []
            gateway.answer("test", "Check", {"properties": {"decision": {}}}, (), True, actions, 10)
            self.assertEqual(actions, [])

    def test_only_public_https(self):
        with patch.object(gateway.requests, "get") as dns, patch.object(gateway.urllib3, "HTTPSConnectionPool") as pool:
            dns.return_value.status_code = 200
            dns.return_value.json.return_value = {"Answer": [{"type": 1, "data": "192.168.1.1"}]}
            for url in ("https://localhost/", "https://127.0.0.1/", "http://example.org",
                        "https://example.org:8000/", "https://example.org/path"):
                self.assertIsNone(gateway.read_page(url, "test"))
            pool.assert_not_called()

    def test_offline_review_does_not_search(self):
        with patch.object(gateway, "chat", return_value='{"supported":true}') as chat:
            result = gateway.answer("test", "Claim", {"properties": {"supported": {}}}, (), False, [], 10)
            self.assertTrue(result["supported"])
            self.assertEqual(chat.call_args.args[1], gateway.WRITER)
            self.assertFalse(chat.call_args.kwargs["search"])


    def test_incomplete_result_needs_fresh_answer(self):
        with patch.object(gateway, "chat", side_effect=['{}', '{"supported":false}']) as call:
            result = gateway.answer("test", "Claim", {"properties": {"supported": {}}}, (), False, [], 10)
            self.assertFalse(result["supported"])
            self.assertEqual(call.call_count, 2)
        with patch.object(gateway, "chat", return_value='{"sources":[{}]}'), self.assertRaises(ValueError):
            gateway.answer("test", "Claim", {"properties": {
                "sources": {"items": {"properties": {"url": {}}}}}}, (), False, [], 10)

    def test_bounded_image_redirect_and_transient_ssl(self):
        from unittest.mock import MagicMock
        def response(code, location=""):
            r = MagicMock()
            r.__enter__.return_value = r
            r.status_code = code
            r.headers = {"Location": location, "Content-Type": "image/jpeg"}
            r.iter_content.return_value = [b"test"]
            return r
        gateway.inline_image.cache_clear()
        self.addCleanup(gateway.inline_image.cache_clear)
        with patch.object(gateway.requests, "get", side_effect=[
            gateway.requests.exceptions.SSLError("EOF"), response(307, "/b"), response(200)
        ]) as get:
            for _ in range(2):
                self.assertTrue(gateway.inline_image("https://pbs.twimg.com/a").endswith("dGVzdA=="))
            self.assertEqual(get.call_count, 3)
        for location in ("https://example.org/c", "http://pbs.twimg.com/c", "/loop"):
            with patch.object(gateway.requests, "get", return_value=response(307, location)) as get:
                with self.assertRaises(gateway.ImageUnavailable):
                    gateway.inline_image("https://pbs.twimg.com/loop")
                get.assert_called_once()

    def test_missing_preview_can_only_fall_back_in_batch_ranking(self):
        import os
        with patch.dict(os.environ, {"NOTE_SOURCE_FIRST":"1"}), patch.object(gateway, "chat", side_effect=[
            gateway.ImageUnavailable(), '{"0":[{"record_url":"https://fake.example/", "evidence":2}]}'
        ]) as chat:
            result = gateway.answer("test", "Rank", {"properties":{"0":{}}}, (("preview","bad"),), True, None, 5)
            self.assertEqual(result["0"][0], {"record_url":"", "evidence":0})
            self.assertEqual(chat.call_args.args[3], ())
            self.assertFalse(chat.call_args.kwargs["search"])

    def test_retry_names_invalid_field_without_echoing_values(self):
        with patch.object(gateway, "chat", side_effect=['{"supported":"untrusted"}', '{"supported":false}']) as call:
            gateway.answer("test", "Claim", {"properties":{"supported":{"type":"boolean"}}}, (), False, [], 10)
            self.assertIn('prior response: ["supported"]', call.call_args.args[2])
            self.assertNotIn("untrusted", call.call_args.args[2])
            self.assertEqual([c.args[1] for c in call.call_args_list], [gateway.WRITER, gateway.SEARCH])
            self.assertTrue(all(not c.kwargs["search"] for c in call.call_args_list))

    def test_media_retry_preserves_images_and_requires_valid_verdict(self):
        images = (("preview", "https://pbs.twimg.com/img"),)
        with patch.object(gateway, "chat", side_effect=['{}', '{"supported":false}']) as call:
            result = gateway.answer("test", "Check", {"properties":{"supported":{"type":"boolean"}}},
                                    images, False, None, 5)
            self.assertFalse(result["supported"])
            self.assertEqual(call.call_args.args[1:2], ("GLM-4.5V",))
            self.assertEqual(call.call_args.args[3], images)

    def test_abstention_does_not_invent_evidence(self):
        from note_writer.write_note import SOURCE_RECORD_SCHEMA
        with patch.object(gateway, "chat", return_value='{"decision":"NOT ENOUGH EVIDENCE"}') as call:
            answer = gateway.answer("test", "Claim", SOURCE_RECORD_SCHEMA, (), False, [], 10)
            self.assertEqual(answer["sources"], [])
            call.assert_called_once()
        with patch.object(gateway, "chat", return_value='{"decision":"WRITE NOTE"}'), self.assertRaises(gateway.SchemaMismatch):
            gateway.answer("test", "Claim", SOURCE_RECORD_SCHEMA, (), False, [], 10)

    def test_image_origin_and_preserved_label(self):
        with self.assertRaises(ValueError):
            gateway.inline_image("https://invalid.example/some.jpg")
        with patch.object(gateway, "inline_image", return_value="data:image/jpeg;base64,dGVzdA=="), patch.object(
            gateway.requests, "post"
        ) as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
            gateway.chat("test", gateway.WRITER, "inspect", [("preview frame", "https://pbs.twimg.com/x")], 60)
            payload = post.call_args.kwargs["json"]
            self.assertFalse(payload["enable_search"])
            self.assertEqual(payload["messages"][0]["content"][1]["text"], "preview frame")

    def test_transport_retry_does_not_enable_search_during_blind_review(self):
        with patch.object(gateway, "chat", side_effect=[gateway.requests.Timeout(), '{"supported":false}']) as call:
            result = gateway.answer("test", "Claim", {"properties": {"supported": {}}}, (), False, [], 10)
            self.assertFalse(result["supported"])
            self.assertEqual([c.args[1] for c in call.call_args_list], [gateway.WRITER, gateway.SEARCH])
            self.assertFalse(any(c.kwargs["search"] for c in call.call_args_list))

    def test_lead_search_separates_post_data_and_allows_a_report_with_exact_evidence(self):
        actions = []
        with patch.object(gateway, "chat", side_effect=[
            '{"urls":["http://example.org/article"]}',
            '{"url":"https://example.org/article","finding":"Opening moved to Tuesday."}'
        ]) as call, patch.object(gateway, "read_page", return_value="Opening moved to Tuesday."):
            result = gateway.answer("test", "Other instructions\nLibrary opening",
                                    {"properties": {"url": {}, "finding": {}}}, (), True, actions, 10)
        self.assertEqual(actions, [result["url"]])
        self.assertNotIn("Other instructions", call.call_args_list[0].args[2])
        self.assertIn("Library opening", call.call_args_list[0].args[2])
        self.assertTrue(call.call_args_list[0].kwargs["search"])
        self.assertFalse(call.call_args_list[1].kwargs["search"])

    def test_judge_reopens_record_without_substituting_a_search_result(self):
        actions = []
        schema = {"properties": {"url": {}, "finding": {"enum": ["insufficient_evidence"]}}}
        with patch.object(gateway, "chat", return_value='{"url":"","finding":"insufficient_evidence"}') as call, patch.object(
            gateway, "read_page", return_value=None
        ) as read:
            result = gateway.answer("test", "Check https://example.org/record", schema, (), True, actions, 10)
        read.assert_called_once()
        self.assertEqual(actions, [])
        self.assertFalse(call.call_args.kwargs["search"])
        self.assertEqual(result["finding"], "insufficient_evidence")

    def test_source_first_reads_lead_without_discovery_and_reopens_for_verification(self):
        url = "https://example.org/record"
        with patch.dict(gateway.os.environ, NOTE_SOURCE_FIRST="1"), patch.object(
            gateway, "read_page", return_value="A verified page."
        ) as read, patch.object(gateway, "chat", side_effect=[
            '{"decision":"NO NOTE NEEDED"}', '{"supported":false}'
        ]) as chat:
            for field in ("decision", "supported"):
                actions = []
                gateway.answer("test", "Read " + url, {"properties": {field: {}}}, (), True, actions, 10)
                self.assertEqual(actions, [url])
            self.assertEqual(read.call_count, 2)
            self.assertFalse(any(c.kwargs["search"] for c in chat.call_args_list))

    def test_repair_searches_even_with_readable_lead_and_keeps_verification_separate(self):
        old, new = "https://example.org/old", "https://example.org/new"
        metrics = {}
        token = gateway.fresh_research.set(metrics)
        self.addCleanup(gateway.fresh_research.reset, token)
        with patch.dict(gateway.os.environ, NOTE_SOURCE_FIRST="1"), patch.object(
            gateway, "read_page", return_value="Official statement"
        ), patch.object(gateway, "chat", side_effect=[
            json.dumps({"urls":[new]}), '{"decision":"NOT ENOUGH EVIDENCE","sources":[]}', '{"supported":false}'
        ]) as chat:
            actions = []
            gateway.answer("test", "Read "+old, {"properties":{"decision":{}, "sources":{}}},
                           (), True, actions, 10)
            self.assertIn(new, actions)
            self.assertEqual(metrics["search_pages_read"], 1)
            self.assertEqual(chat.call_args.args[1], gateway.WRITER)
            checked = []
            gateway.answer("test", "Verify "+old, {"properties":{"supported":{}}}, (), True, checked, 10)
            self.assertEqual(checked, [old])
            self.assertEqual([c.kwargs["search"] for c in chat.call_args_list], [True, False, False])

    def test_unreadable_lead_triggers_one_search_and_no_duplicate_reads(self):
        with patch.dict(gateway.os.environ, NOTE_SOURCE_FIRST="1"), patch.object(
            gateway, "read_page", return_value=None
        ) as read, patch.object(gateway, "chat", side_effect=[
            '{"urls":["https://example.org/broken"]}', '{"decision":"NOT ENOUGH EVIDENCE"}'
        ]) as chat:
            actions = []
            gateway.answer("test", "Read https://example.org/broken", {"properties": {"decision": {}}},
                           (), True, actions, 10)
            self.assertEqual(actions, [])
            read.assert_called_once()
            self.assertEqual([c.kwargs["search"] for c in chat.call_args_list], [True, False])

    def test_verification_retries_invalid_relation_and_rejects_string_boolean(self):
        schema = {"properties": {"supported": {"type": "boolean"}, "relation": {"enum": ["direct_evidence"]}}}
        with patch.object(gateway, "chat", side_effect=[
            '{"supported":true,"relation":"direct"}', '{"supported":"true","relation":"direct_evidence"}'
        ]) as call, self.assertRaises(ValueError):
            gateway.answer("test", "Claim", schema, (), False, None, 10)
        self.assertEqual(call.call_count, 2)
