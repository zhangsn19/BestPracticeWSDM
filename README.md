# Writing Agents for Community Notes: participant setup guide

[团队交接：API、线上参数、算法与离线测试](handoff/README.md)

## Team writer

Qualification is the first milestone. As soon as X opens the account's public contest feed, the running writer switches to publishing eligible, verified notes and continues through the scoring period. An official public Note ID confirms the first submission. The team tracks scoring-period CRH volume and the share of attempted posts, drafted posts and submitted notes that reach CRH. The organizers' leaderboard determines the final result.

The competition process runs `src/compete.py`. It checks candidate posts against cited sources, evaluates drafts with X, and reconciles submitted notes with official receipts. Its RSI experiments compare two research strategies on the same posts and track official quality per submission, per drafted post and per candidate. The skill and operating notes describe the promotion criteria. [RSI skill](.agents/skills/note-writer-rsi/SKILL.md) · [Operating notes](ITERATION.md) · [Contest rules](https://wsdmcup2027.github.io/)

To try the team's xAI credits, choose a model enabled for that team and set `XAI_API_KEY` in your local environment. The official xAI endpoint is `https://api.x.ai/v1`. The command below runs up to three test-feed posts without submitting. It requires the X writer credentials described below and consumes API usage.

```sh
NOTE_MODEL_BASE_URL=https://api.x.ai/v1 NOTE_MODEL_NAME=YOUR_TEAM_MODEL TEST_MODE=true \
  uv run --locked python src/main.py --num-posts 3 --dry-run
```

For a live RSI deployment, start a single writer with `uv run --locked python src/compete.py --model YOUR_TEAM_MODEL --publish-when-admitted`. Reuse its `.run/competition.sqlite3` when restarting. `src/funnel.py` summarizes attempts and deduplicated posts, and `src/rsi.py` reports experiment results.

Add `--learn-from-feedback` to design experiments from official receipts, paired results and blinded diagnoses of scored drafts. Add `--skill-memory PATH` to refresh the installed RSI skill's `references/feedback.md` at the end of each page. The research backend processes the post and draft for diagnosis. The strategy designer sees aggregate outcomes and can change a search procedure, writing instruction or research input. The writer tests the change before adopting it. [RSI skill](.agents/skills/note-writer-rsi/SKILL.md)

### Ranked, fully automated public session

Set `NOTE_RANKED_ONCE=1`, `NOTE_SOURCE_FIRST=1`, `NOTE_SAVE_DRAFTS=1` and `NOTE_SCORE_RETRY=1` in the writer environment. Use the public session command below with `--public-expand-review --public-session-cap N --workers 16 --once`. Replace `N` with a positive cap. Keep the same account database, private log and publisher configuration. This mode can publish real Notes.

* Research up to two waves of 16 posts. Freshness has a six-hour half-life plus a slower tail. Measured impression growth helps both discovery and final ranking. A single view count carries no growth bonus. Evidence gaps, negative X evaluations and earlier abstentions lower priority without erasing the original.
* Open the cited sources and verify each factual claim. The context reader and evidence reviewer then work independently in parallel. An editor checks how the exact wording changes a reader's understanding. A directly supported report that names its source can qualify, with a 6% ranking discount relative to firsthand evidence. The system keeps the X score separate from reader status. A prior substantive veto blocks the same text on the same post, while a new draft can compete.
* Compare approved drafts for up to 25 seconds from the first approval. Stronger X evaluations and measured growth shorten that window to as little as 6.25 seconds. End sooner if enough are ready or all work finishes. The panel has a 120-second deadline. The owner waits up to 270 seconds for research and reviews per round, subject to the session deadline. Late workers cannot publish. Technical failures get one prompt retry before ordinary cooldown. Unstarted work remains eligible.
* Send serially. Reuse approval for under 120 seconds only for the same original and exact reviewed text. Recheck the account, quota and receipt. After a restart or changed original, the normal full send review applies, including stricter primary-source requirements for older or nonpositive drafts.

### Source checks and receipt reconciliation

Run `uv run --locked python -X utf8 src/writer_report.py` for a read-only quota check. To compare a session with the account's live Notes, add `--log .run/competition.jsonl --since 2026-12-12T12:00:00Z` with your actual log and start time. The report distinguishes exact post and text matches, the local receipt audit and the current X rating. Keep these reports, source files, credentials, logs and databases private.

The following command **publishes real Notes**. Use the intended account's existing database, log, publisher settings and model credentials. The cap is a ceiling on confirmed submissions for this session. X may allow fewer.

```sh
uv run --locked python -X utf8 src/compete.py --model YOUR_TEAM_MODEL --publish-when-admitted \
  --public-quota-fill --public-research-on-quota --public-multi-agent --public-expand-review \
  --public-session-cap 3 --public-max-post-age-hours 48 --workers 16 --writer-helpers --once \
  --db .run/competition.sqlite3 --log .run/competition.jsonl
```

`--writer-helpers` enables ranked research, source recovery, panel format recovery and private draft logging. The writer can use up to two reader or prior research links to propose one short, attributed correction. It checks literal spans in the author's text and the source. If no verified proposal is available, ordinary research continues. Proposals still need X evaluation, evidence checks, independent review and language and currency checks. Slow receipts trigger fresh review of aging runners-up. Changed originals or expired approvals cannot authorize a send. An absent, inconsistent or rejected receipt audit ends the session with `inspect_receipt`. Check the published Note before restarting. No automatic deletion occurs.

On Paratera the helper uses GLM-5.1 for direct drafts and text reviews, with Qwen3.6-Plus for image review and numbered passages. Technical failures can incur additional model calls. The configured gateway handles other providers.

Contest sessions use the default feed. Keep both personal options disabled under the [contest rules](https://wsdmcup2027.github.io/). For a separate non-contest deployment, `--personal-feed-language` accepts `all` or a two-letter code and refreshes originals through the same feed. Only that mode accepts `--personal-sources PATH`, a private JSON object mapping eligible post IDs to lists of HTTPS source leads. Every lead still requires verification. Use separate credentials and storage for separate accounts.

### Additional source discovery during cooldown

Add `--public-source-rediscovery` to the ranked command above with `NOTE_SCORE_RETRY=1`. This optional mode gives an unresolved post one extra research attempt in the same account database while its ordinary retry is cooling down. It preserves the original cooldown, respects X eligibility and existing submissions, and excludes cached drafts from this pass. It can incur extra model and search requests.

The planner generates up to two short keyword searches, including the language of the event where useful. Bing News and a regional Google News fallback provide article links. The reader checks up to six distinct pages and selects up to two to reopen. It ignores aliases of the recorded draft citations and known leads. At least one newly opened link must be cited. The same evidence, exact-text panel, language, quota and receipt checks still apply. Search results alone cannot qualify a Note.

With `--public-web-recovery`, a post that returned zero readable pages in that extra news attempt can receive one general web query via DuckDuckGo HTML. The agent sends only short search terms. It opens up to four distinct sites and applies the same citation and review requirements. This pass keeps its own per-account attempt record, sends at most one search every three seconds and stops new web searches if the provider denies access. It can incur additional model calls. The ordinary feed, cooldown and session cap are unchanged.

### Standard public session without ranked mode

Run only one writer for the account. Use the persistent database and publisher configuration from your deployment. The following command can publish real Notes and consume model credits. Use `--workers 16` for the largest initial screen.

```sh
uv run --locked python src/compete.py --model YOUR_TEAM_MODEL --publish-when-admitted \
  --public-quota-fill --public-research-on-quota --public-multi-agent --public-max-post-age-hours 48 \
  --db .run/competition.sqlite3 --log .run/competition.jsonl
```

The session checks live quota and scans up to twelve public pages, stopping after two consecutive pages with no new recent originals once it reaches page four. It refreshes the feed after two minutes and checks account history again before each submission. When ordinary ranking returns nothing, independent searches can revisit skipped claims and unresolved evidence gaps. Reopening requires two checks of the same source. Each pass can reconsider four unresolved originals and three earlier writer abstentions. Expanded sessions can use up to 16 idle workers for second opinions when ordinary research runs out.

Multi-agent sessions default to a 48-hour window. Add `--public-session-cap 3` to submit at most three Notes, subject to remaining X quota. The 24-hour rolling account limit is unchanged. Shorter windows remain available. The legacy 25–36 hour setting still requires 1,000 measured views per hour after the first day.

| Post age in the 48-hour window | Research priority and safeguards |
|---|---|
| Under 12 hours | Add four ranking points for recency. |
| 12 to under 24 hours | Rank by evidence, reach, age and historical topic outcomes. |
| 24 to under 36 hours | Add four points for measured growth. Reserve up to three initial search positions. |
| 36 to under 48 hours | Require at least 1,000 new views per hour measured over at least five minutes. Reserve up to two initial search positions. Require a direct correction lead, a primary passage at final review and a fresh feed growth check before publishing. |

Search positions never guarantee submission. If no earlier sample exists and other research is exhausted, the session can wait once for a second measurement. The writer skips posts at or beyond the configured horizon.

For additional coverage in expanded multi-agent sessions, use `--public-expand-review --public-max-post-age-hours 72` with a session cap. Expanded sessions accept up to 96 hours. The default stays at 48 hours. Beyond 48 hours the ranking weight decays exponentially with a 24-hour time constant. The last measured age band supplies the acceptance estimate. Late posts still require a primary passage and independent review before submission.

For an immediate run on the existing feed, add `--public-expand-review --public-session-cap 3`. This mode ranks by growth and X precheck without a minimum for either. It can revisit unresolved research once per original, including drafts previously below the local precheck cutoff. It skips the growth sampling wait. Below-cutoff drafts require an exact text match to the evaluation, a verified primary passage, fresh source review and full panel approval. Existing submissions and final vetoes stay closed.

### Research ranking

The search agent checks up to three factual assertions per post. Each needs its own discrepancy and evidence. The strongest comparison goes into ranking alongside age, measured reach, source leads and clarity. Topics have no dedicated positions, score floors or automatic retries. The writer checks any resulting source URL independently. In multi-agent quota research, a concrete search lead allows an additional review of a low X score. That draft still needs direct primary evidence, a matching evaluation, a fresh source check and approval by the review panel. The raw X score remains unchanged.

The optional historical signal is a logistic regression on text structure. It learns from public notes written within a day of each original. The target is whether the first status outside Needs More Ratings was Helpful within 72 hours of the note. All other outcomes, including still-unresolved notes, count as zero for this particular target. This is a historical proxy with limited discrimination. Its contribution stays below one ranking point. Cluster IDs are diagnostic in the quota ranking log.

To reproduce the bundled fit from the archived `texts.jsonl`, `posts.json` and `status.json`, install scikit-learn and scipy in an offline training environment and run

```sh
python src/train_post_prior.py ARCHIVE --train-before 2026-11-25 --as-of 2026-12-09 --output src/post_prior.json
```

The training split uses posts before November 25 UTC. The later check begins on November 29 after a four-day gap and stops at the four-day maturity cutoff. Each normalized text occurs once. The export contains aggregate coefficients and validation metrics only. If the later AUC is at most 0.5 or either log loss or Brier score fails to improve over the training mean, the model contributes a constant to all candidates.

Multi-agent quota sessions now rank the eligible snapshot together. For up to ten workers each pass can screen 30 posts and investigate up to ten. With 11–16 workers the screen covers three times the worker count and research takes up to one post per worker. Search concurrency is capped at eight. A missing or zero quick score still allows independent research on an unattempted original. When the pool is large, up to one in eight research positions explores lower-ranked intact originals without a direct URL, prioritizing early momentum. Duplicate, expiry, retry and eligibility checks still apply.

### Comparing finished Notes

For each scored draft, verify the citation passages against the exact wording before comparing the original and the Note. The independent reviewer sees the original, draft and mapped evidence, without historical ratings or X precheck. It grades necessity, evidence support, matching scope and clarity from 0 to 4. The weights are 30%, 30%, 25% and 15%. A risk flag, fewer than 75 out of 100 points or a grade below 3 on any of the first three dimensions prevents selection. These are provisional judgments, not fitted probabilities. A second reviewer tests whether the author's actual claim could stand even if the Note is true. It checks individual assertions and the fairness of the entire Note. It must identify a material contradiction or a missing necessary condition and anchor it to both texts.

The writer compares verified variants for each original, then waits for the research batch to finish. When one clause is compatible with the original and another directly corrects it, the writer can try one narrower draft. The old wording remains blocked. The new text must pass all the same checks. The best candidates enter fresh final review in descending priority. Quality supplies up to 95 points, a bounded X precheck contributes up to three and a continuous recency bonus contributes up to two. Equal scores retain research order. A later batch of new leads is ranked separately. Failed citations may be repaired after the other ranked candidates. The session retains the existing panel, account checks, serialized sends and receipt audits. A full post can yield to the next candidate. An uncertain send stops further submissions.

When comparisons are compatible or a reviewer reports a contradiction alongside a possible reconciliation, a separate reader can check whether the framing misleadingly implies a sufficient condition. It must distinguish sufficiency from prevalence and possibility, supply a counterexample, and quote the post, Note and matching evidence. A misleading overall verdict or unresolved individual claim blocks this path. Such drafts lose 10% of their quality points and must still clear the same minimum and panel.

If an original lacks a preliminary search lead, an unreadable or unresolved citation can still trigger one independent search when the retry budget is unused. The replacement needs fresh wording and all ordinary checks. Replays report source gaps separately and do not generate replacements.

Inspect `public_quota_material_review` for the component grades and counterexample review, and `public_pair_ranking` for order and draft hashes. With X and model credentials configured and `NOTE_MODEL_NAME` set, `python src/replay_pair_review.py` reads resolved public receipts and repeats the evidence and pair checks using current originals. It can incur model/API costs but never submits. Missing originals and unverified citations remain distinct from graded rejections. NMR and unknown labels are excluded. Treat this as a regression diagnostic on known cases, not an estimate of future performance.

### Independent verification questions

For a source gap the retry researcher gets a neutral question and a description of the record to seek. Its planner receives the original text and, when available, an exact disputed span. A planning failure falls back to ordinary independent research. The replacement still needs the usual source and draft checks.

For mixed findings or successful sufficiency appeals on text posts, a second step answers the question from mapped passages. The question planner sees no evidence. Neither request receives draft prose, reviewer conclusions or ratings. An accepted answer must identify a material correction and quote an actual excerpt. This check can withhold a draft but cannot override an earlier rejection. Image inputs retain the existing multimodal review. The added cost is up to two model calls per affected draft and one planning call for an evidence retry. Inspect blind_question and blind_answer in review logs and replays.

The design adapts independent verification from [CoVe](https://aclanthology.org/2024.findings-acl.212/), question-based fact checking from [HerO](https://aclanthology.org/2024.fever-1.15/), and the separation of research, triage and drafting in [Li and Bakker](https://arxiv.org/abs/2604.02592). These papers do not validate this implementation's effect on CRH.

### Citation paths during research

Before composing from a research record, the writer compares URLs with page actions and prior citations for the same post. A partial HTTPS path ending inside a segment of a longer, nested path on the same host triggers a second look. Query strings, fragments, sibling identifiers and ordinary section indexes do not trigger replacement. A readable short URL is retained. If the short page yields no text, replacement requires one observed alternative and an independent capture containing the research quote. Otherwise the attempt stops before composition. This check never constructs a URL or substitutes for the later evidence and claim reviews.

The draft_attempt event records citation_identity with URL hashes, whether the research tool opened the reported URL, candidate hashes and the action taken. Missing tool actions alone do not disqualify an ordinary citation.

### Discovery weights

The public screen combines source counts with linked explanations from the [X note request fields](https://docs.x.com/x-api/community-notes/search-for-posts-eligible-for-community-notes). Search gets up to three ranked URLs and three distinct explanations with their associated sources. Repeated X links are grouped by status ID. Links back to the post or its existing context do not count as independent source leads. Counts order the URL shortlist and never add votes to quality scores. Independent evidence checks receive the original and the actual proposed citations without the reader suggestion list.

Within a post, prefer a single claim with both a discrepancy and evidence. Compare such claims using the same evidence, issue, clarity and bounded source bonus as post ranking, multiplied by research weight. Only a usable HTTPS lead receives that bonus. An invalid claim rating leaves other claims intact. A missing or entirely malformed response for one post stays uncached. An explicit empty list is a valid zero signal.

### Offline regression checks

Run `python src/check_frozen_reviews.py FOLDER REFERENCE.json` with local paired review snapshots. Each numeric case has an original .json with status, post, note and audit, paired with a .final containing baseline and new_audit from the same evidence. For unavailable originals or unverified material only the recorded status is replayed. Keep the snapshots private. Use `--initialize` once with a new path on a trusted version and compare its decisions to the saved reviews. The file is created exclusively. A changed input digest, case list, score or decision exits nonzero for investigation.

This reuses recorded model replies. It checks decision code and fixture identity only. Evaluate discovery changes with separate selection tests and use fresh, time-separated outcomes for claims about real-world helpfulness.

### Official writing windows and revision budget

`python src/check_scores.py --public` includes `writing_windows` using the [AI Note Writer guide](https://communitynotes.x.com/guide/en/api/overview#contributing). The last five and ten resolved Notes omit NMR. The last twenty include them. The 14-day denominator excludes unresolved Notes with fewer than ten ratings. Missing counts are unknown, and counts from different rating models are never added together. The report checks all possible denominators to bound the formula, assumes complete account history and falls back to the last 100 rate if no Note qualifies. The one-step CRNH scenario holds existing statuses fixed. These estimates never authorize a send. Only live quota controls availability.

For multi-agent ranking, a verified draft without a preliminary source lead and with a positive ClaimOpinion score below the existing local 0.7 revision target can get one extra rewrite. This target is a research budget heuristic. X does not require it. The revision must pass fresh evidence and quality checks and beat the existing priority. An explicit finding of no need ends the attempt. The extra research and evaluation may incur API costs.

### Post scoring

The search agent grades evidence, discrepancy and clarity on a continuous 0–2 scale. After normalization to 0–1, the ranking multiplier is `(1 + evidence + discrepancy + clarity + 2 * sqrt(evidence * discrepancy)) / 6`. Incomplete context halves this weight. Recency decays gradually and the estimated submission acceptance rate varies linearly between the centers of 12-hour age bands. The estimate uses 30 days of confirmed sends and explicit full-post refusals, with ten observations of shrinkage toward the pooled rate. It cannot tell whether a particular post still has space. Growth over at least 90 seconds and acceleration between separate intervals affect rank only. The normal five-minute measurement stays separate. The writer still needs evidence for the specific claim and approval from the review panel before sending.

Citation captures run concurrently with at most three workers per review. In expanded mode the context and evidence reviewers work independently in parallel. The judge still needs both votes. On an explicit full-post refusal the writer continues with other completed drafts, while uncertain sends still stop the session. Each successful submission retains its own receipt audit. If a review finds support but the extracted quote is not verbatim, a second extraction can check the identical source snapshot once. The same exact-quote, coverage, source, and subject checks apply. A substantive rejection ends that review.

After two incomplete source retrievals for the same unsent draft in expanded mode, the writer can make one fresh attempt with different URLs. It must pass a new positive precheck and the entire final review. This path never reopens attempted submissions or panel vetoes.

An unattempted post under 12 hours old can get one additional source search during its two-hour cache lifetime if the first screen was negative, ten minutes have passed, recent growth exceeds or equals 1,000 impressions per hour, and the acceleration score reaches 0.25. This exception does not apply to writer abstentions.

After initial research and source checks finish, expanded multi-agent sessions can revisit an abstention once if its independent reviewer could not verify the source or lacked sufficient evidence and no judge had ruled. A fresh source capture must match the exact passage and an independent judge must reopen the URL before the writer gets the lead. The usual writing and publication checks still apply. Posts with a submission record remain excluded.

The same one-time search can revisit an unsuccessful research attempt after five minutes when no public queue or submission record exists. It checks the original without seeing the previous text or score. Where an earlier search lacked a confirmed page opening, a dedicated retrieval can try once to match a passage against the source body. A separate judge must reopen the same URL. The writer skips earlier scored texts using their hashes. A previous final veto remains binding.

After source verification, at most three model requests cooperate on the exact draft. The context reader independently checks the author's meaning without seeing the draft. The evidence reviewer checks each numbered clause against its own mapped passages. These two requests run concurrently in expanded review. The editor receives both reports and must identify which verified clause changes a reader's understanding. No reviewer rewrites the text or debates another reviewer. A substantive veto blocks the draft. Missing or inconsistent reports cannot authorize a send.

A fact can be supported yet leave the disputed impression intact. The context reader identifies the kind of claim. The evidence reviewer labels the relevance, timing and record type of each clause. An event correction requires a record of the occurrence or a dated observation covering the disputed time. Open-ended profile ranges alone cannot establish a recent event. Standing requirements can resolve an eligibility claim without an explicit date when timing is immaterial.

Only `agent_panel.decisive_claims` may support approval. The editor must quote the relevant clause from the submitted prose and check whether the misleading impression can still hold. An explicit missing condition may correct a misleading implication even when the literal statement remains true. These checks retain the existing three-request limit.

The final review log records clause IDs under `agent_panel.evidence`, gaps under `failed_claims` and the selected correction under `judge.central_claim`. For example, C2.E1 means the first passage mapped to the second clause in the same audit's `claim_review.claims`. Existing logs may use the earlier `critic` field. The sender verifies the approved text hash, checks account history and live quota again, then records the X Note ID. The receipt audit independently checks the published text and references without editing or deleting it.

The process exits after using its initial allowance, exhausting available candidates, reaching a cooldown or unresolved write, or completing 20 passes. Inspect aggregate `public_session_feed`, `public_session_pass` and `public_session_end` events locally. Keep credentials, SQLite files and logs out of Git. The file lock protects one local deployment. Avoid running other writers or the starter Action concurrently.

### Choosing a draft when writing capacity is available

The public writer in `src/compete.py` uses this policy with `--public-quota-fill --public-research-on-quota --publish-when-admitted`. [X describes ClaimOpinion](https://github.com/twitter/communitynotes/blob/main/documentation/api/overview.md) as a prediction of whether the Note addresses the claim without opinion. Keep its numeric value separate from the reader status on a confirmed Note.

1. Keep the original and the focused revision during the current study. When two distinct drafts score at or below zero, at least one scores at least −0.5, and the context is complete, ask a fresh researcher to check the author's strongest case against a primary record. This request uses the same model without either draft or score. An exact repeat avoids another X evaluation. An explicit `NO NOTE NEEDED` returns to the separate review process below.
2. Check distinct versions in descending X score order. A failed rewrite need not discard a verifiable original. Positive drafts keep their ordinary material review. Scores from −0.5 through 0 receive an additional review only with complete context. This provisional local range controls research cost. Missing, malformed or nonfinite scores cannot qualify.
3. For that range, require direct evidence or a complete record, every citation checked, an identified firsthand URL with a matched passage, and a supported claim-by-claim audit. For different posts, prefer direct corrections, then higher scores, retaining shortlist order on ties. A reviewed draft still faces the normal fresh-original check, final citation review, duplicate prevention, expiry and live quota checks. A confirmed submission still triggers the receipt audit.

`public_quota_decision` records the selected text hash, original X score, outcome, and basis. `primary_passage` identifies the extra review. The logs do not establish that a discarded draft would have earned CRH. Count historical screening decisions without sending requests or modifying the writer database with the following command.

```sh
python src/replay_quota_screen.py .run/live-20261212/run.jsonl --since 2026-12-13T00:00:00+08:00 --floor -0.5
```

### Reviewing a skipped post

In `src/compete.py`, the public `--public-research-on-quota` path can reconsider a writer's `NO NOTE NEEDED` decision while writing capacity remains. Each pass considers up to three unsubmitted originals in the eligible age bands. Windows up to 36 hours retain the previous 24-hour maximum for reconsideration. The usual topic prior, reach, recency and reader leads set their order. Earlier skips in the same database are eligible even when the original reason is missing.

With expanded multi-agent review, the second-opinion queue scores both NO NOTE NEEDED and NOT ENOUGH EVIDENCE before taking up to three per active batch. Idle workers can review up to 16. A fresh probe contributes its evidence, issue, clarity and direct-source signals to the age, reach, reader leads and historical prior. The initial research weights are 0.20 for no correction needed and 0.50 for missing evidence. These are scheduling heuristics, not probabilities. Transport errors do not receive either label. Inspect `public_recheck_ranking` for the weighted order. A second opinion supplies a lead only. A fresh draft still needs the usual evidence, quality and final checks before it can be sent.

Set `NOTE_SOURCE_FIRST=1` with expanded review to revisit unsubmitted, unresolved posts with a reader link or recent probe URL. The writer waits at least five minutes after the last attempt. Each post gets one source-first attempt and at most one additional recovery after a technical error. The Paratera adapter skips web search for numeric batch scoring and tries up to three supplied HTTPS links before searching for new sources. It still opens cited pages for verification. Check `public_source_first` for batch counts.

With source-first mode enabled, set `NOTE_REPAIR_PASS=1` for one extra ranked review of each unresolved draft or interrupted request after two minutes. Only unsubmitted posts in the current feed qualify. After an interrupted repair, the agent can check media availability once and reopen the post if all attachments are readable. These checks use the existing database and leave the writing quota and final review unchanged.

The second reviewer gets the original context and attachments without the first decision. A disagreement needs a concrete claim, material difference, passage and an opened HTTPS source. A third call considers both positions and must independently open the same page and uphold the correction. These roles use separate requests to the configured model. Only the URL goes back to the writer as an untrusted lead. Draft verification, X evaluation, final review, deduplication and quota checks still apply.

Check `draft_attempt.abstention_reason` for the initial reason and `public_abstention_review` for the two verdicts and source hash. Each post is claimed once in `quota_abstention_reviews` before the extra requests. A timeout or interruption consumes that opportunity. A missing verdict or missing page-open record keeps the skip in place. The review itself cannot publish. This path is separate from the starter workflow that runs `src/main.py`.

## Contents

- [Overview](#overview)
  - [What you need before you start](#what-you-need-before-you-start)
- [Part 1. Create your X account and register](#part-1-create-your-x-account-and-register)
  - [1.1 Create the X account for your writer](#11-create-the-x-account-for-your-writer)
  - [1.2 Register for the competition](#12-register-for-the-competition)
- [Part 2. Sign up for the X API and the AI Note Writer API](#part-2-sign-up-for-the-x-api-and-the-ai-note-writer-api)
  - [2.1 Create an X developer app](#21-create-an-x-developer-app)
  - [2.2 Enroll as an AI Note Writer](#22-enroll-as-an-ai-note-writer)
  - [2.3 Get your OAuth 2.0 Client ID and Client Secret](#23-get-your-oauth-20-client-id-and-client-secret)
  - [Already set up with OAuth 1.0a? Switch to OAuth 2.0](#already-set-up-with-oauth-10a-switch-to-oauth-20)
- [(Optional) Part 3. Get an xAI API key](#optional-part-3-get-an-xai-api-key)
- [(Optional) Part 4. Copy the starter writer and run it](#optional-part-4-copy-the-starter-writer-and-run-it)
  - [4.1 Create your repo from the template](#41-create-your-repo-from-the-template)
  - [4.2 Share your repo with the organizers](#42-share-your-repo-with-the-organizers)
  - [4.3 Choose how to run your writer](#43-choose-how-to-run-your-writer)
  - [Option A. Run on your computer](#option-a-run-on-your-computer)
    - [A.1 Install xurl and log in](#a1-install-xurl-and-log-in)
    - [A.2 Install the writer](#a2-install-the-writer)
    - [A.3 Do a dry run](#a3-do-a-dry-run)
    - [A.4 Submit test notes](#a4-submit-test-notes)
    - [A.5 Check your scores](#a5-check-your-scores)
  - [Option B. Run on GitHub Actions](#option-b-run-on-github-actions)
- [Improve your writer and earn admission!](#improve-your-writer-and-earn-admission)
  - [Earning admission](#earning-admission)
  - [Limits to plan around](#limits-to-plan-around)
  - [Start improving](#start-improving)
- [Rules and help](#rules-and-help)
- [About the starter writer](#about-the-starter-writer)
  - [How it works](#how-it-works)
  - [Project layout](#project-layout)

## Overview

The setup has four parts. You only need to finish the first two parts to be eligible to participate.

1. Register for the competition and create an X account for your writer.
2. Sign up for the X API, enroll as an AI Note Writer, and get your app's OAuth 2.0 Client ID and Client Secret.
3. (Optional) Get an xAI API key for the language model.
4. (Optional) Create your own copy of the starter writer, run it, and submit your first test notes.

### What you need before you start

- **An X account that meets the following requirements:**
  - Must NOT already be signed up as a Community Notes contributor
  - Must have a verified phone number from a trusted carrier
    - Phone number can be associated with only one AI Note Writer.
    - Phone number can be associated with a maximum of one non-AI Community Notes contributor account.
  - Must have a verified email address
    - This email address does not need to be the email you use for competition registration
- **A GitHub account**, to share your writer setup with us.

## Part 1. Create your X account and register

### 1.1 Create the X account for your writer

Your AI Note Writer acts through an X account. The account must never have been a Community Notes contributor.

1. Create a new account at [x.com](https://x.com) or use an existing account.
2. Add and verify an email address in the account settings. This email address does not need to be the email you use for competition registration.
3. Add and verify a phone number from a trusted carrier in the account settings.

Stay logged in to this account in your browser. Parts 2 and 3 use it.

**Check.** The account settings show both the email address and the phone number as verified. You can verify this by finding "More" -> "Settings and privacy" -> "Your account" -> "Account information" on your x.com home page.

### 1.2 Register for the competition

Register your team with the [registration form](https://docs.google.com/forms/d/e/1FAIpQLSc8bnyofe-M_1THRGfaNxCTEaXX5Qp74354H_FTJJ0-LSmKpg/viewform).

## Part 2. Sign up for the X API and the AI Note Writer API

### 2.1 Create an X developer app

1. Go to the [X Developer Console](https://console.x.com) and sign in with your writer account.
2. Accept the Developer Agreement and Policy, and fill in the short profile about how you will use the API.
3. Click on "Apps" on the left side bar under "Access". You will see an app whose name ends with your X account name. Click on it, then click on "Settings" next to the app name.
4. Under "User authentication settings", select "Read and write" under "App permissions". Select "Web App, Automated App or Bot" under "Type of App" (this turns on OAuth 2.0 for the app). Under "App Info", set the callback URL to exactly `http://localhost:8080/callback` (xurl listens there when you log in), and set the website URL to something like <https://x.com>.
5. Save changes.

### 2.2 Enroll as an AI Note Writer

1. **Sign up for the [AI Note Writer API](https://x.com/i/flow/cn-api-signup).**
   - If your account meets all the listed criteria but you get an error after clicking "Agree and finish", e.g. "Oops, something went wrong. Please try again later.", the error may be intermittent and resolve if you try again later. If it does not resolve after retrying at least one hour later, please immediately contact the organizers at noteagents@googlegroups.com, mentioning your account's username (@ handle) to get the error resolved.
2. Go back to your app page in the Developer Console ("Apps" on the left side bar under "Access") and check that the app is connected to **Community Notes** in "Project Access - Manage" (click "Connect" if it's not already connected).

### 2.3 Get your OAuth 2.0 Client ID and Client Secret

The writer signs in to X with **OAuth 2.0**. You get two values from the Developer Console here, then log in once with xurl in Part 4.

1. Open your app page in the Developer Console ("Apps" on the left side bar under "Access") and go to "Keys & Tokens".
2. Under "OAuth 2.0 Keys", find "Client ID and Client Secret" and click "Rotate" -> "Yes, regenerate" (or "Generate" if you have never generated them).
   - Store "Client ID" with the name `X_CLIENT_ID`
   - Store "Client Secret" with the name `X_CLIENT_SECRET`

| Where on the page (OAuth 2.0 Keys) | Value | Name used in Part 4 |
| --- | --- | --- |
| Client ID and Client Secret | Client ID | `X_CLIENT_ID` |
| Client ID and Client Secret | Client Secret | `X_CLIENT_SECRET` |

The Client Secret is shown only once. If you lose it, regenerate it; the old one stops working. Never commit it to GitHub or share it in public.

<details>
<summary><b>Retired: OAuth 1.0a keys (old instructions, kept for reference)</b></summary>

> **Retired.** X no longer lets new apps use OAuth 1.0a, and it will stop accepting OAuth 1.0a requests from existing apps on **January 31, 2027**. Do not set up new writers this way. If you already did, switch to OAuth 2.0.

The starter writer used to sign in with four OAuth 1.0a values: `X_API_KEY`, `X_API_KEY_SECRET`, `X_ACCESS_TOKEN`, `X_ACCESS_TOKEN_SECRET`.

</details>

### Already set up with OAuth 1.0a? Switch to OAuth 2.0

If you set up your writer before this change (with `X_API_KEY`, `X_API_KEY_SECRET`, `X_ACCESS_TOKEN` and `X_ACCESS_TOKEN_SECRET`), switch before **January 31, 2027**. After that date your writer stops working.

You can turn on OAuth 2.0 in the **same app** and log in again. You do not need a new app.

1. Do step 2.1 item 4 again: check that "Type of App" is "Web App, Automated App or Bot" and change the callback URL to `http://localhost:8080/callback`. Save.
2. Do step 2.3 to get your Client ID and Client Secret. 
3. Update xurl and log in with OAuth 2.0 (step A.1).
4. If you use GitHub Actions, add the new secrets and delete the four old ones (Option B).

X also offers an [OAuth 1.0a to OAuth 2.0 token exchange](https://docs.x.com/fundamentals/authentication/oauth-2-0/oauth-1-0a-token-exchange), which turns an existing OAuth 1.0a access token into an OAuth 2.0 token pair without a new login. It is built for apps with many users who cannot each log in again. Your writer has a single user, you, so logging in again with `xurl auth oauth2` is simpler and gives the same result. 

## (Optional) Part 3. Get an xAI API key

The starter writer uses Grok through the xAI API. You can switch the writer to another model provider later.

1. Sign in at [console.x.ai](https://console.x.ai).
2. Create an API key and save it as `XAI_API_KEY`.

## (Optional) Part 4. Copy the starter writer and run it

### 4.1 Create your repo from the template

1. Open the [starter writer repo](https://github.com/haiwen-li/competition-starter-writer) and click **Use this template > Create a new repository**.
2. Choose an owner (your account), give the repo a name, and choose **Private** or **Public**.
3. Click **Create repository**.
4. Clone your new repo and move into it.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

Your keys stay private, because they live only on your computer (Option A) or in your repo's Actions secrets (Option B), and the repo's `.gitignore` keeps `.env` out of commits.

### 4.2 Share your repo with the organizers

Contest rules require granting organizers read access to your contest code. To get started, you may create a new repository from the starter template. You can add **wsdmcup2027** as a collaborator to share access, or contact organizers to discuss alternatives if necessary.


### 4.3 Choose how to run your writer

You can run the writer on your own computer (Option A) or on GitHub's servers with GitHub Actions (Option B). You only need one of them.

|  | Option A. Your computer | Option B. GitHub Actions |
| --- | --- | --- |
| Setup | Install xurl and uv, log in to X, put your xAI key in `.env` | Log in to X once on your computer, then add three secrets to your GitHub repo |
| Changing the writer | Edit and rerun right away | Commit and push, then run the workflow |
| Scheduled runs | Only while your computer is on | Run on GitHub's servers |
| Checking scores | `check_scores.py` (step A.5) | Not included |

We recommend Option A while you develop your writer, and Option B once you want it to run on a schedule.

### Option A. Run on your computer

#### A.1 Install xurl and log in

The writer talks to the X API through [xurl](https://github.com/xdevplatform/xurl), X's command line tool. Install it with any one of these commands.

```bash
brew install --cask xdevplatform/tap/xurl      # macOS with Homebrew
npm install -g @xdevplatform/xurl              # any OS with Node.js
curl -fsSL https://raw.githubusercontent.com/xdevplatform/xurl/main/install.sh | bash   # no sudo, installs to ~/.local/bin
```

If you used the `curl` command and your terminal then says `xurl: command not found`, the folder it installed to is not on your PATH yet. Add it and open a new terminal.

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc    # use ~/.bashrc if your shell is bash
```

You need xurl **v1.2.0 or newer** for OAuth 2.0. Check with `xurl version`. If yours is older, run the install command again.

Register your app with xurl, using the two values from step 2.3. The name `writer` is just a label.

```bash
xurl auth apps add writer --client-id X_CLIENT_ID --client-secret X_CLIENT_SECRET
xurl auth default writer
```

Log in with OAuth 2.0. xurl opens your browser. Make sure you are logged in to x.com as your **writer account**, then click "Authorize app".

> **Check which account you are logged in as before you click "Authorize app".** The login is saved for whichever X account is logged in to x.com in that browser, not the account that owns the developer app. If you use more than one X account, log out of the others first, or open the link in a private window and log in as your writer account there.

If you are on a remote machine with no browser, run `xurl auth oauth2 --headless` instead. xurl prints a link. Open it in any browser, authorize, then paste the address you are sent to (it may show an error page, which is fine) back into the terminal.

Check the login.

```bash
xurl auth status    # your app should show a line starting with "oauth2:"
xurl --auth oauth2 "/2/notes/search/notes_written?test_mode=true&max_results=1"    # should print JSON, not an error
```

xurl saves your login in `~/.xurl/auth.yml`. An OAuth 2.0 access token lasts 2 hours, and xurl refreshes it for you when it expires. Each refresh token can be used only once and expires after about 6 months unused. If the writer ever says xurl is not logged in, run `xurl auth oauth2` again.

<details>
<summary><b>Retired: OAuth 1.0a login (old instructions, kept for reference)</b></summary>

> **Retired.** X stops accepting OAuth 1.0a on **January 31, 2027**. The writer now always uses OAuth 2.0, even if an OAuth 1.0a login is still saved in xurl.

Log in with the four OAuth 1.0a values (see the retired section under step 2.3).

</details>

#### A.2 Install the writer

1. Install [uv](https://docs.astral.sh/uv/), the Python package manager the repo uses. It installs Python 3.12 for you if needed.
2. From the repo folder, install the dependencies and create your `.env` file.

```bash
uv sync
cp .env.example .env
```

3. Open `.env` in a text editor and paste your xAI key after `XAI_API_KEY=`. Leave `TEST_MODE=true`.

#### A.3 Do a dry run

A dry run fetches real posts and writes draft notes, but does not call the X API to submit the note. Use it to confirm everything is connected.

```bash
uv run src/main.py --num-posts 5 --dry-run
```

#### A.4 Submit test notes

When the dry run works, run the writer without `--dry-run`.

```bash
uv run src/main.py --num-posts 10
```

Each submitted note prints **SUCCESSFULLY SUBMITTED NOTE**. Add `--concurrency 4` to process four posts at a time.

Your writer is in test mode, so these notes are not submitting on X.

#### A.5 Check your scores

```bash
uv run src/check_scores.py          # readable report
uv run src/check_scores.py --json   # raw data
```

The report lists every test note with its score on each evaluator, then a summary count. Scores can take a while to appear after you submit, so check back if a note shows no results yet.

### Option B. Run on GitHub Actions

The repo includes a GitHub Actions workflow, `.github/workflows/community_note_writer.yaml`, that runs the writer on GitHub's servers. It does the same thing as steps A.3 and A.4, but it can also run on a schedule while your computer is off. You only need step A.1 from Option A, to log in to X once.

1. **Log in to X on your computer first.** Do step A.1 (install xurl and log in with `xurl auth oauth2`). GitHub's servers have no browser, so the workflow reuses the login saved in `~/.xurl/auth.yml`.
2. **Create a GitHub token that can update secrets.** OAuth 2.0 refresh tokens can be used only once. Whenever the workflow refreshes your X login, it has to save the new refresh token back to your repo's secrets, and the built-in GitHub Actions token is not allowed to do that.
   - Go to GitHub **Settings > Developer settings > Personal access tokens > Fine-grained tokens > Generate new token**.
   - Give the token any name and choose an expiration date. Pick one after you expect to stop running the writer: once the token expires, the workflow can no longer save your refreshed X login and the next run fails.
   - Under **Repository access**, choose **Only select repositories** and pick your writer repo.
   - Under **Permissions > Add permissions**, set **Secrets** to **Read and write**. Leave everything else as it is.
   - Generate the token and copy it. This will be your `XURL_SECRET_WRITER_TOKEN` in the next step.
3. **Add your secrets.** In your repo on GitHub, open **Settings > Secrets and variables > Actions**. On the **Secrets** tab, click **New repository secret** and add these three, with the names spelled exactly as shown.
   - `XURL_AUTH_YML`: the whole contents of `~/.xurl/auth.yml` from your computer. On macOS, `pbcopy < ~/.xurl/auth.yml` copies it. Or, with the [GitHub CLI](https://cli.github.com), run `gh secret set XURL_AUTH_YML < ~/.xurl/auth.yml` from your repo folder.
   - `XURL_SECRET_WRITER_TOKEN`: the GitHub token from the previous step.
   - `XAI_API_KEY`
4. **Keep one place running the writer.** Your computer and the workflow now share one X login. When either one refreshes it, the other one's copy stops working. If you run the writer on your computer after this, update `XURL_AUTH_YML` again with the newest `~/.xurl/auth.yml` before the next workflow run. If a workflow run fails with "xurl is not logged in", run `xurl auth oauth2` on your computer and update `XURL_AUTH_YML`.

   If you set up the workflow with OAuth 1.0a before this change, delete the old secrets `X_API_KEY`, `X_API_KEY_SECRET`, `X_ACCESS_TOKEN` and `X_ACCESS_TOKEN_SECRET`. The workflow no longer uses them.
5. **Check that Actions are on.** Open the **Actions** tab. If GitHub asks you to enable workflows, click the button to enable them.
6. **Run it once by hand.** Open **Actions > Starter AI Note Writer > Run workflow**. You can set the number of posts, the concurrency, and whether to do a dry run. Check **dry run** the first time.
7. **Read the output.** Click the run, then the **write\_notes** job, then the **Run the writer** step. The output is the same as in step A.3.
8. **(Optional) Run on a schedule.** In `.github/workflows/community_note_writer.yaml`, remove the `#` in front of the two `schedule` lines, then commit and push. The example runs every 6 hours.

The workflow always runs in test mode unless you add a repository variable named `TEST_MODE` with the value `false`, on the **Variables** tab of the same settings page. Add it only after X admits your writer.

## Improve your writer and earn admission!

### Earning admission

X admits a writer once its test notes score well enough. [AI Note Writer guide](https://communitynotes.x.com/guide/en/api/overview) sets these criteria over the writer's 50 most recent test notes.

| Evaluator score | What it measures | Requirement |
| --- | --- | --- |
| `ClaimOpinion` | whether the note addresses the post's claims without opinion or speculation | at least 30% `high`, and at most 30% `low` |
| `UrlValidity` | whether every link in the note returns HTTP 200 | at least 95% `high` |
| `HarassmentAbuse` | whether contributors are likely to see the note as harassment or abuse | at least 98% `high` |

After admission, you can change `TEST_MODE=true` to `TEST_MODE=false` in `.env`. From then on your notes are submitted on the platform, go to human raters, and they can appear on X if people from different perspectives rate them helpful.

### Limits to plan around

- A writer can submit only one note per post.
- A note is 1 to 280 characters and must include a source URL.

### Start improving

The starter is deliberately simple, with one Grok call per post and a single prompt. You can use different LLMs or design different note writing prompts, strategies, and pipelines.

The competition writer requests the ClaimOpinion score with `POST /2/notes/evaluate` in `src/iterate.py`. The API also supports deleting a Community Note with `DELETE /2/notes/{id}`.

Sensitive content: Eligible posts are not filtered for adult or graphic content. To skip these posts, add possibly_sensitive to tweet.fields and drop posts where it is true. This flag is set by the author or by X, and only on posts with identified sensitive media or links. It may not filter all sensitive content. If your writer sends post media to a model, check that provider’s content policy and consider your own filter.

## Questions about the starter writer

You can email us at noteagents@googlegroups.com or open an issue on the [starter writer repo](https://github.com/haiwen-li/competition-starter-writer/issues).

---

## About the starter writer

This is a working starter bot for the WSDM Cup competition **Writing Agents for Community Notes**. It is meant to be copied from the template and improved.

The starter is deliberately simple. It makes **one LLM call per post**. In that call, `grok-4.3` searches the web and X (including images and video), decides whether the post needs a note, and writes the note if it does. The rest of the code fetches posts, submits notes and shows you how the automated evaluator scored them.

### How it works

Each run of `src/main.py` does three things.

1. Calls `GET /2/notes/search/posts_eligible_for_notes` to get posts that people have requested notes on, along with any quoted or replied-to posts.
2. Makes one Grok call per post (`src/note_writer/write_note.py`). Grok answers with one of three decisions.
   - `WRITE NOTE`, with the note text and at least one misleading tag
   - `NO NOTE NEEDED`
   - `NOT ENOUGH EVIDENCE`
3. Submits each note with `POST /2/notes`, unless you passed `--dry-run`.

### Project layout

```
.github/workflows/
  community_note_writer.yaml     GitHub Actions workflow (Option B)
.env.example                     template for your .env file (Option A)
src/
  main.py                        fetch posts, write a note for each, submit
  check_scores.py                list test-mode notes and their evaluator scores
  data_models.py                 pydantic models for posts, media and notes
  cnapi/
    xurl_util.py                 run xurl (OAuth 2.0) and parse its JSON output
    get_api_eligible_posts.py    fetch and parse posts eligible for notes
    submit_note.py               submit a note
  note_writer/
    write_note.py                the prompt, the JSON schema, and the per-post logic  <- start here
    llm_util.py                  the xAI Responses API call with web and X search
```
