---
name: note-writer-rsi
description: Improve a WSDM Cup Community Notes writer from experiment traces, test-mode receipts and public ratings. Use for RSI iterations, strategy promotion, or resuming the competition writer.
---

### Establish the current state

From the writer repository, read `src/compete.py` for the running entry point and `src/rsi.py` for the optimizer. Inspect the latest `official_receipts`, `public_access`, `rsi_decision` and `batch_error` events in `.run/competition.jsonl`. Use `.venv/bin/python src/rsi.py` for the read-only per-generation summary. With older logs, run `.venv/bin/python src/rsi.py --replay-legacy .run/qualification.jsonl` to measure how many rejected drafts the earlier rewrite actually recovered. Historical decisions without arm identity cannot establish the effect of a new prompt.

### Improve one policy

Start with the dominant measurable failure across posts. Preserve the incumbent, hypothesis, model and scoring conditions. The first challenger seeks an attributable original record. Later challengers are generated from aggregate outcomes of up to four recent experiments. A research challenger can change the instruction or expose untrusted note-request suggestions to retrieval. Test one change at a time and keep suggestions out of independent verification. For public receipts, compare CRH and CRNH grouped by the actual policy and note age in `ratings_by_policy_and_age`. Inspect whether the bottleneck is retrieval, writing, source verification, service errors, or scarce human ratings before changing algorithm code. Apply changes to all eligible cases. Keep individual posts, feed data and credentials out of the Git history.

Run the normal regression command `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`. Exercise promotion, retention and restart with fixtures if changing the RSI algorithm itself. The implemented comparison measures a verified, X-positive initial draft per comparable post. A refusal counts as zero. A provider error is reported separately. Fresh post IDs are required for confirmation. Look at both arm counts, discordant pairs, and errors before interpreting the sign test.

### Operate through qualification and scoring

Use the existing database and a single submitting process. From the repo, run `.venv/bin/python src/compete.py --model MODEL --publish-when-admitted` with the configured authorized backend when continuing an authorized competition run. Omitting the publish flag runs qualification only. The local backend uses `--public-corpus` instead of `--model MODEL`. It preloads published ClaimReview records from a fixed RSS feed and the publisher’s recent sitemap and compares text locally. It can test normalization policies until candidates are exhausted. A long sequence of zero matches calls for improving source coverage or enabling an authorized research backend. A process can be reattached in the existing tmux session. A tmux window alone is insufficient evidence of operation. Verify new batch events and X receipts.

A timeout after POST leaves the row in `sending`. Reconcile it against X before any retry. For a negative experiment, retain the incumbent and inspect what the next challenger changes. On public traffic, experimental challengers run in shadow. Monitor `info.rating_status` on public receipts, scoring dates, CRH and CRNH. Compare status snapshots at similar ages and check the official standings when available. Timeouts, positive draft evaluations, test receipts and public receipts each answer different questions. Report the latest timestamp and the next external dependency if blocked.
