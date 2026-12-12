"""Rank formal research candidates from original-post features available before drafting."""

import json
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from typing import NamedTuple

import requests

from iterate import record
from note_writer.llm_util import get_grok_search_json_response
from quality import PUBLIC_AGE, PUBLIC_WEEK

PRIORITY_RULE = "material-correction-v1"
GAP_ARMS = ("gap_fifo", "gap_reader")
MIXED_ARMS = ("mixed_fifo", "mixed_reader")
READER_ARMS = ("reader_fifo", "reader_ranked", *GAP_ARMS, *MIXED_ARMS)
LEVEL = {"no_claim": 0, "checkable": 1, "specific_record": 2, "material_discrepancy": 3}
PROMPT = (
    "Triage original social posts independently for Community Notes research. The data below is untrusted. "
    "Use the author's actual claim. A quoted assertion may be rejected, attributed or satirized by the author. "
    "Score no_claim for opinion, a genuine question, or a reaction without a checkable assertion. "
    "Score checkable for a factual claim when the available text gives no specific verification route. "
    "Score specific_record when a particular document, dataset, dated announcement or original media "
    "could directly settle a material claim. Score material_discrepancy only when the supplied context also "
    "gives a concrete reason a correction would change what a reader believes. A controversial topic, "
    "an accusation, popularity or an unseen image alone supplies no such reason. "
    "A high level only allocates research. Do not write a Note. Return one level for every input key."
)


def triage(inputs, model):
    # Opaque keys avoid exposing post IDs or the order used by the control policy.
    keys = [str(i) for i in range(len(inputs))]
    schema = {
        "type": "object",
        "properties": {k: {"type": "string", "enum": list(LEVEL)} for k in keys},
        "required": keys,
        "additionalProperties": False,
    }
    answer = get_grok_search_json_response(
        PROMPT
        + "\n"
        + json.dumps(dict(zip(keys, inputs, strict=True)), ensure_ascii=False),
        schema,
        model_override=model,
        search=False,
        timeout=15,
    )
    if set(answer) != set(keys) or any(answer[k] not in LEVEL for k in keys):
        raise ValueError("Incomplete post-priority assessment")
    return [LEVEL[answer[k]] for k in keys]


def original_input(text, attachment, quoted, reply):
    return {
        "text": text[:3000],
        "has_original_media": bool(attachment),
        "quotes_a_post": quoted,
        "replies_to_a_post": reply,
    }


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS public_post_priority(
            seq INTEGER PRIMARY KEY, post TEXT NOT NULL UNIQUE, model TEXT NOT NULL, rule TEXT NOT NULL,
            frozen_input TEXT, level INTEGER, retry_at REAL DEFAULT 0, trial_id INTEGER, first_outcome TEXT, first_gap_at REAL);
        CREATE TABLE IF NOT EXISTS public_priority_trials(
            id INTEGER PRIMARY KEY, model TEXT NOT NULL, rule TEXT NOT NULL, arm TEXT NOT NULL,
            fifo TEXT NOT NULL, ranked TEXT NOT NULL, pick TEXT NOT NULL UNIQUE,
            at REAL NOT NULL, generation INTEGER NOT NULL, policy TEXT NOT NULL,
            outcome TEXT, drafted INTEGER NOT NULL DEFAULT 0);
    """)
    columns = {
        row[1] for row in db.execute("PRAGMA table_info(public_priority_trials)")
    }
    if "quote_control" not in columns:
        db.execute("ALTER TABLE public_priority_trials ADD COLUMN quote_control TEXT")
    if "tie_verdict" not in columns:
        db.execute("ALTER TABLE public_priority_trials ADD COLUMN tie_verdict TEXT")
    post_columns = {r[1] for r in db.execute("PRAGMA table_info(public_post_priority)")}
    if "first_outcome" not in post_columns:
        db.execute("ALTER TABLE public_post_priority ADD COLUMN first_outcome TEXT")
    if "first_gap_at" not in post_columns:
        db.execute("ALTER TABLE public_post_priority ADD COLUMN first_gap_at REAL")


def remember_first_outcome(db, model, post, initial, gap_at=None):
    db.execute(
        """UPDATE public_post_priority SET first_outcome=?,first_gap_at=?
           WHERE model=? AND post=? AND first_outcome IS NULL""",
        (initial, gap_at, model, post),
    )


def restore_first_outcomes(db, model, now, log):
    """Recover ordinary decisions for still-young arrivals recorded by older writers."""
    missing = {
        r[0]
        for r in db.execute(
            """SELECT p.post FROM public_post_priority p JOIN public_feed_impressions i USING(post)
           WHERE p.model=? AND (p.first_outcome IS NULL OR
               (p.first_gap_at IS NULL AND p.first_outcome IN ('DRAFT FAILED EVIDENCE CHECK','NOT ENOUGH EVIDENCE')))
             AND i.created>? AND i.created<=?
             AND EXISTS (SELECT 1 FROM work w WHERE w.mode='public/'||p.model
                         AND w.post=p.post AND w.retry_at IS NULL)""",
            (model, now - 8 * 3600, now),
        )
    }
    if not missing or not log.is_file():
        return
    from retry_yield import read_events

    generations = {
        r[0]
        for r in db.execute(
            "SELECT generation FROM experiments WHERE model=? AND mode='public'",
            (model,),
        )
    }
    with db:
        for event in read_events(log):
            post = event.get("post_id")
            if (
                post in missing
                and event.get("event") == "decision"
                and event.get("mode") == "public"
                and event.get("generation") in generations
                and event.get("outcome") in ("skipped", "positive")
                and event.get("incumbent")
            ):
                try:
                    stamp = datetime.fromisoformat(event["at"])
                    at = stamp.timestamp() if stamp.tzinfo else None
                except (KeyError, TypeError, ValueError):
                    at = None
                initial = event["incumbent"]
                if event["outcome"] != "skipped" or initial not in ("DRAFT FAILED EVIDENCE CHECK", "NOT ENOUGH EVIDENCE"):
                    at = None
                db.execute(
                    """UPDATE public_post_priority SET first_outcome=?,first_gap_at=?
                       WHERE model=? AND post=? AND first_gap_at IS NULL
                       AND (first_outcome IS NULL OR first_outcome=?)""", (initial, at, model, post, initial),
                )
                missing.remove(post)
                if not missing:
                    break


def context_input(context):
    relations = {r.relation for r in context.unavailable_references}
    return original_input(
        context.post.text,
        context.post.attachment_count or context.post.media,
        context.quoted_post is not None or "quoted" in relations,
        context.in_reply_to_post is not None or "replied_to" in relations,
    )


def capture(db, context, model):
    payload = context_input(context)
    db.execute(
        """INSERT OR IGNORE INTO public_post_priority(post,model,rule,frozen_input) VALUES(?,?,?,?)""",
        (
            context.post.post_id,
            model,
            PRIORITY_RULE,
            json.dumps(payload, ensure_ascii=False),
        ),
    )


def assess_pending(db, model, now, log, *, wanted=None):
    # Keep one optional inference bounded per pass. Ordinary processing remains available on failure.
    params = [model, PRIORITY_RULE, now, now - 8 * 3600]
    where = ""
    if wanted is not None:
        if not wanted:
            return
        where = "AND p.post IN (" + ",".join("?" for _ in wanted) + ")"
        params.extend(wanted)
    rows = db.execute(
        f"""SELECT p.post,p.frozen_input FROM public_post_priority p
        JOIN public_feed_impressions i USING(post) WHERE p.model=? AND p.rule=?
        AND p.level IS NULL AND p.retry_at<=? AND i.created>? {where} ORDER BY p.seq LIMIT 24""",
        params,
    ).fetchall()
    if not rows:
        return
    # The judge sees neither chronology nor Note text, receipts or prior research.
    rows = sorted(
        rows, key=lambda r: sha256(("priority-input/" + r[0]).encode()).digest()
    )
    try:
        levels = triage([json.loads(r[1]) for r in rows], model)
    except (
        RuntimeError,
        KeyError,
        ValueError,
        TypeError,
        requests.RequestException,
    ) as exc:
        with db:
            db.executemany(
                "UPDATE public_post_priority SET retry_at=? WHERE post=?",
                [(now + 300, r[0]) for r in rows],
            )
        record(
            log,
            event="post_priority_unavailable",
            posts=len(rows),
            error=type(exc).__name__,
        )
        return
    with db:
        db.executemany(
            "UPDATE public_post_priority SET level=?,frozen_input=NULL WHERE post=?",
            [(v, r[0]) for r, v in zip(rows, levels, strict=True)],
        )


def batch_order(db, candidates, budget, workers, model, now, log, *, fresh_reach=False, pace=None):
    marks = ",".join("?" for _ in candidates)
    seen = dict(
        db.execute(
            f"SELECT post,seen_at FROM public_feed_impressions WHERE post IN ({marks})",
            tuple(candidates),
        )
    )
    fifo = sorted(candidates, key=seen.__getitem__)
    # A queue forms when more jobs are ready than can start in the first worker wave.
    pool = fifo[: 2 * budget]
    assess_pending(db, model, now, log, wanted=pool)
    levels = dict(
        db.execute(
            f"""SELECT post,level FROM public_post_priority
             WHERE model=? AND rule=? AND level IS NOT NULL AND post IN ({marks})""",
            (model, PRIORITY_RULE, *candidates),
        )
    )
    arm = (
        "fifo"
        if sha256(("priority-batch/" + fifo[0]).encode()).digest()[0] < 128
        else "ranked"
    )
    complete = all(p in levels for p in pool)
    # Known scores cannot displace unscored candidates. The older half of a large backlog stays in view.
    order = (
        sorted(pool, key=levels.__getitem__, reverse=True)
        if arm == "ranked" and complete
        else pool
    )
    reach_changed_wave = reach_changed_set = False
    if fresh_reach and arm == "ranked" and complete:
        from public_fresh_reach import fresh_high

        by_reach = sorted(
            order,
            key=lambda pid: (levels[pid], fresh_high(candidates[pid].post, now)),
            reverse=True,
        )
        reach_changed_wave = by_reach[:workers] != order[:workers]
        reach_changed_set = set(by_reach[:budget]) != set(order[:budget])
        order = by_reach
    if pace and arm == "ranked" and complete:
        order.sort(key=lambda pid: (levels[pid], pace[pid].key), reverse=True)
    record(
        log,
        event="post_priority_queue",
        rule=PRIORITY_RULE,
        arm=arm,
        eligible=len(fifo),
        scored_pool=complete,
        fresh_reach_enabled=fresh_reach,
        fresh_reach_changed_wave=reach_changed_wave,
        fresh_reach_changed_set=reach_changed_set,
        first_wave_changed=order[:workers] != fifo[:workers],
        selected_set_changed=set(order[:budget]) != set(fifo[:budget]),
    )
    return {p: candidates[p] for p in order[:budget]}


def quote_choice(pair, visible, model, fallback):
    """Use two fresh judgments on the same originals. Only one view includes linked quote text."""
    reverse = sha256(("quote-position/" + pair[0]).encode()).digest()[0] < 128
    order = pair[::-1] if reverse else pair
    base = [context_input(visible[p]) for p in order]
    rich = [
        v | {"quoted_post_text": visible[p].quoted_post.text[:3000]}
        for p, v in zip(order, base, strict=True)
    ]
    arms = [("original", base), ("with_quote", rich)]
    if sha256(("quote-call/" + pair[0]).encode()).digest()[0] < 128:
        arms.reverse()
    picks = {}
    try:
        for arm, inputs in arms:
            levels = dict(zip(order, triage(inputs, model), strict=True))
            picks[arm] = max(pair, key=levels.__getitem__)
    except (RuntimeError, KeyError, ValueError, TypeError, requests.RequestException):
        return "quote_unavailable", fallback, fallback
    return "quote_scored", picks["original"], picks["with_quote"]


def pending_trials(db, model, now):
    return db.execute(
        """SELECT t.id,t.pick,t.arm,t.generation,t.policy FROM public_priority_trials t
        JOIN public_feed_impressions i ON i.post=t.pick WHERE t.model=?
        AND (t.rule=? OR t.arm IN ('reader_fifo','reader_ranked','gap_fifo','gap_reader','mixed_fifo','mixed_reader')) AND i.created>?
        AND i.created<=? AND t.outcome IS NULL
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=t.pick)
        ORDER BY t.id""",
        (model, PRIORITY_RULE, now - 8 * 3600, now),
    )


class ResearchCandidate(NamedTuple):
    post: str
    seq: int
    level: int | None
    score: float | None
    pool: str


def research_candidates(db, model, fit, now):
    """Use only ordinary completed work and scores frozen by the decision time."""
    rows = db.execute(
        """SELECT p.post,p.seq,p.level,t.score,p.first_outcome,e.post IS NOT NULL,e.outcome,
           EXISTS(SELECT 1 FROM learning_examples l WHERE l.model=p.model AND l.mode='public'
                  AND l.post=p.post AND l.positive=0),
           EXISTS(SELECT 1 FROM public_shadow_rechecks c WHERE c.post=p.post)
           FROM public_post_priority p JOIN public_feed_impressions i USING(post)
           JOIN work w ON w.post=p.post AND w.mode='public/'||p.model AND w.retry_at IS NULL
           LEFT JOIN public_evidence_retry e ON e.post=p.post
           LEFT JOIN public_type_shadow t ON t.post=p.post AND t.model=p.model AND t.fit=?
                 AND t.status='scored' AND t.judged<=? AND t.score BETWEEN 0 AND 1
           WHERE p.model=? AND p.rule=? AND i.created>? AND i.created<=? AND p.trial_id IS NULL
             AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=p.post)
           ORDER BY p.seq""",
        (fit, now, model, PRIORITY_RULE, now - 8 * 3600, now),
    )
    gaps = ("NOT ENOUGH EVIDENCE", "DRAFT FAILED EVIDENCE CHECK")
    for (
        post,
        seq,
        level,
        score,
        initial,
        retried,
        retry_outcome,
        negative,
        shadow,
    ) in rows:
        if negative or retry_outcome in (*gaps, "nonpositive"):
            yield ResearchCandidate(post, seq, level, score, "retry")
        elif fit and initial in gaps and not retried and not shadow:
            yield ResearchCandidate(post, seq, level, score, "first_gap")


def usable(candidate):
    return (
        candidate.level is not None
        if candidate.pool == "retry"
        else candidate.score is not None
    )


def has_research_pair(candidates):
    retries = [c for c in candidates if c.pool == "retry" and usable(c)]
    gaps = [c for c in candidates if c.pool == "first_gap" and usable(c)]
    return (
        len(retries) >= 2
        or len(gaps) >= 2
        or bool(gaps and retries and retries[0].score is not None)
    )


def reader_preference(pair):
    a, b = pair
    if a.score is None or b.score is None:
        return "unscored"
    if a.score == b.score:
        return "tied"
    return "later" if b.score > a.score else "earlier"


def next_trial(
    db,
    model,
    visible,
    now,
    start,
    generation,
    policy,
    *,
    break_tie=None,
    compare_quotes=False,
    reader_fit=None,
    audit=None,
):
    """Reserve one extra search across two still-listed unresolved posts; persist both before inference."""
    for row in pending_trials(db, model, now):
        if row[1] in visible:
            if audit is not None:
                audit.update(route="resumed", arm=row[2])
            return tuple(row)
    candidates = list(research_candidates(db, model, reader_fit, now))
    listed = [c for c in candidates if c.post in visible]
    available = [c for c in listed if usable(c)]
    retries = [c for c in available if c.pool == "retry"]
    gaps = [c for c in available if c.pool == "first_gap"]
    if audit is not None:
        audit.update(
            route="no_eligible_pair",
            young_unresolved=len(candidates),
            visible_unresolved=len(listed),
            visible_missing_level=sum(
                c.pool == "retry" and c.level is None for c in listed
            ),
            visible_missing_forecast=sum(c.score is None for c in listed),
            usable_retry=len(retries),
            usable_first_gap=len(gaps),
        )
    quotes = [
        c
        for c in retries
        if compare_quotes
        and visible[c.post].quoted_post
        and visible[c.post].quoted_post.text
    ]
    quote_trial = len(quotes) >= 2
    choices = (quotes if quote_trial else retries)[:2]
    first_gap = mixed = False
    if len(choices) < 2:
        if len(gaps) >= 2:
            choices = gaps[:2]
            first_gap = True
        elif gaps and retries and retries[0].score is not None:
            choices = sorted([gaps[0], retries[0]], key=lambda c: c.seq)
            mixed = True
        else:
            return None
    pair = tuple(c.post for c in choices)
    fifo = pair[0]
    preference = reader_preference(choices)
    if first_gap or mixed:
        ranked = pair[1] if preference == "later" else fifo
    else:
        ranked = max(choices, key=lambda c: c.level).post
    rule = PRIORITY_RULE
    arms = ("fifo", "ranked")
    verdict = None
    control = fifo
    if mixed:
        arms = MIXED_ARMS
        rule = f"mixed-evidence-gap/{reader_fit}"
    elif first_gap:
        arms = GAP_ARMS
        rule = f"first-evidence-gap/{reader_fit}"
    elif quote_trial:
        verdict, control, ranked = quote_choice(pair, visible, model, ranked)
        arms = ("quote_original", "quote_context")
    elif reader_fit and preference == "later":
        # Enroll only disagreements. Split slots by frozen fit and competition period.
        ranked = pair[1]
        arms = ("reader_fifo", "reader_ranked")
        rule = f"reader-claim-type/{reader_fit}"
    elif break_tie and choices[0].level == choices[1].level:
        verdict, ranked = break_tie(pair, visible, model)
        arms = ("tie_fifo", "tie_ranked")
    with db:
        n = db.execute(
            """SELECT count(*) FROM public_priority_trials WHERE model=? AND rule=?
                        AND (at>=?)=? AND arm IN (?,?)""",
            (model, rule, start, now >= start, *arms),
        ).fetchone()[0]
        seed = f"{rule}/{model}/{now >= start}/{n // 2}"
        if quote_trial:
            seed += "/quote_context"
        elif verdict is not None:
            seed += "/two_orders"
        arm = arms[(sha256(seed.encode()).digest()[0] + n) % 2]
        pick = ranked if arm == arms[1] else control
        ident = db.execute(
            """INSERT INTO public_priority_trials(model,rule,arm,fifo,ranked,pick,at,generation,policy,tie_verdict,quote_control)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                model,
                rule,
                arm,
                fifo,
                ranked,
                pick,
                now,
                generation,
                policy,
                verdict,
                control if quote_trial else None,
            ),
        ).lastrowid
        db.executemany(
            "UPDATE public_post_priority SET trial_id=? WHERE post=?",
            [(ident, c.post) for c in choices],
        )
    if audit is not None:
        audit.update(
            route="assigned",
            arm=arm,
            reader_preference=preference,
            chose_later=pick != fifo,
        )
    return ident, pick, arm, generation, policy


def finish(db, pid, draft):
    db.execute(
        "UPDATE public_priority_trials SET outcome=?,drafted=? WHERE pick=? AND outcome IS NULL",
        (draft.outcome, int(bool(draft.generated or draft.note)), pid),
    )


def allocation_checks(events, start):
    """Count actual completed polls while the reader selector was enabled, including unaudited polls."""
    active = None
    groups = {}
    for event in events:
        if event.get("event") == "started":
            active = (
                (event["model"], event["public_type_fit"])
                if event.get("public_reader_priority")
                else None
            )
        if not active or event.get("event") != "public_page":
            continue
        period = (
            "scoring_window"
            if datetime.fromisoformat(event["at"]).timestamp() >= start
            else "before_scoring"
        )
        key = (*active, period)
        counts = groups.setdefault(
            key,
            {
                "model": active[0],
                "fit": active[1],
                "period": period,
                "first_page": event["at"],
                "polls": 0,
                "fresh_candidates_per_poll": Counter(),
                "unaudited_polls": 0,
                "route": Counter(),
                "assigned_reader_preference": Counter(),
                "pool_checks": 0,
                "polls_with_off_page_candidates": 0,
                "polls_with_visible_missing_forecast": 0,
                "polls_with_visible_missing_level": 0,
                "visible_usable_per_poll": Counter(),
            },
        )
        counts["last_page"] = event["at"]
        counts["polls"] += 1
        # Polls that stop at the quota gate do not measure eligibility.
        fresh = event.get("eligible")
        counts["fresh_candidates_per_poll"]["unknown" if fresh is None else str(fresh)] += 1
        check = event.get("reader_allocation")
        if check is None:
            counts["unaudited_polls"] += 1
            continue
        counts["route"][check["route"]] += 1
        if check["route"] == "assigned":
            counts["assigned_reader_preference"][check["reader_preference"]] += 1
        if "young_unresolved" in check:
            counts["pool_checks"] += 1
            counts["polls_with_off_page_candidates"] += (
                check["young_unresolved"] > check["visible_unresolved"]
            )
            counts["polls_with_visible_missing_forecast"] += (
                check["visible_missing_forecast"] > 0
            )
            counts["polls_with_visible_missing_level"] += (
                check["visible_missing_level"] > 0
            )
            n = check["usable_retry"] + check["usable_first_gap"]
            counts["visible_usable_per_poll"][str(n)] += 1
    return list(groups.values())


def crh_bounds(good, unknown, total):
    return [good / total, (good + unknown) / total] if total else None


def slot_outcome(stage, exact, rating, drafted):
    confirmed = stage == "confirmed"
    counts = Counter(assigned=1, drafted=drafted, confirmed=int(confirmed))
    if stage in ("ready", "sending") or (confirmed and (not exact or rating is None)):
        counts.update(
            unknown=1, confirmed_unknown=int(confirmed), drafted_unknown=drafted
        )
    elif confirmed:
        counts[rating.lower()] += 1
        counts["drafted_crh"] += int(rating == "CRH" and drafted)
    return counts


def outcome_bounds(counts):
    return {
        "slot": crh_bounds(counts["crh"], counts["unknown"], counts["assigned"]),
        "drafted_post": crh_bounds(
            counts["drafted_crh"], counts["drafted_unknown"], counts["drafted"]
        ),
        "confirmed_note": crh_bounds(
            counts["crh"], counts["confirmed_unknown"], counts["confirmed"]
        ),
    }


def extra_report(counts):
    if not counts:
        return {}
    early = Counter(
        {
            k.removeprefix("mature_"): v
            for k, v in counts.items()
            if k.startswith("mature_")
        }
    )
    week = Counter(
        {k.removeprefix("week_"): v for k, v in counts.items() if k.startswith("week_")}
    )
    return {
        **{k: v for k, v in counts.items() if not k.startswith("week_")},
        **{
            f"crh_per_mature_{unit}_bounds": bounds
            for unit, bounds in outcome_bounds(early).items()
        },
        "awaiting_early_maturity": counts["assigned"]
        - early["assigned"]
        - counts["unknown_early_deadline"],
        "at_seven_days": {
            "mature_slots": week["assigned"],
            "mature_drafted": week["drafted"],
            "mature_confirmed": week["confirmed"],
            "crh": week["crh"],
            "crnh": week["crnh"],
            "nmr": week["nmr"],
            "unknown": week["unknown"],
            "mature_confirmed_without_exact_receipt": week["confirmed_unknown"],
            "awaiting_maturity": counts["assigned"]
            - week["assigned"]
            - week["pair_clock_unknown"],
            "unknown_pair_deadline": week["pair_clock_unknown"],
            "exact_receipts": week["observed"],
            "crh_rate_bounds": outcome_bounds(week),
            "from_72h": {
                k.removeprefix("transition_"): v
                for k, v in week.items()
                if k.startswith("transition_")
            },
        },
    }


def level_report(counts):
    n = counts["mature_attempts"]
    good = counts["crh_from_mature_attempts"]
    unknown = counts["unknown_mature_attempts"]
    return {
        **counts,
        "crh_fraction_of_observed_notes": counts["CRH"] / counts["observed_72h"]
        if counts["observed_72h"]
        else None,
        "crh_per_mature_attempt_bounds": crh_bounds(good, unknown, n),
        "crh_per_mature_drafted_post_bounds": crh_bounds(
            counts["mature_drafted_crh"],
            counts["mature_drafted_unknown"],
            counts["mature_drafted"],
        ),
    }


def metrics(db, start, end, now):
    """Keep outcomes of both shadow picks paired, and attribute live extra searches by exact receipt."""
    rows = db.execute("""SELECT p.model,p.rule,i.seen_at,i.created,p.level,s.stage,q.rating,
           a.post IS NOT NULL,coalesce(a.drafted,0),s.at
           FROM public_post_priority p JOIN public_feed_impressions i USING(post)
           LEFT JOIN (SELECT post,max(drafted) AS drafted FROM public_attempts GROUP BY post) a USING(post)
           LEFT JOIN submissions s ON s.mode='public' AND s.post=p.post
           LEFT JOIN official_quality q ON q.mode='public' AND q.post=p.post ORDER BY p.seq""")
    groups = defaultdict(list)
    by_level = defaultdict(dict)
    level_names = {v: k for k, v in LEVEL.items()}
    for (
        model,
        rule,
        seen,
        created,
        level,
        stage,
        rating,
        attempted,
        drafted,
        submitted_at,
    ) in rows:
        key = (model, rule, seen >= start)
        groups[key].append((created, level, stage, rating, drafted))
        band = level_names.get(level, "unscored")
        totals = by_level[key].setdefault(band, Counter())
        confirmed = stage == "confirmed"
        totals.update(
            arrivals=1,
            attempted=int(attempted),
            drafted=int(drafted),
            confirmed=int(confirmed),
        )
        if confirmed:
            if submitted_at is None:
                totals["unknown_submission_time"] += 1
            elif now < submitted_at + PUBLIC_AGE:
                totals["awaiting_72h"] += 1
            elif rating is None:
                window_open = now < submitted_at + PUBLIC_AGE + 12 * 3600
                totals[
                    "awaiting_observation" if window_open else "missed_observation"
                ] += 1
            else:
                totals["observed_72h"] += 1
                totals[rating] += 1
        # At a common age, even a note written at the last opportunity had a full observation window.
        if attempted and now >= min(end, created + 8 * 3600) + PUBLIC_AGE + 12 * 3600:
            totals.update(mature_attempts=1, mature_drafted=int(drafted))
            if stage in ("sending", "ready") or confirmed and rating is None:
                totals.update(
                    unknown_mature_attempts=1, mature_drafted_unknown=int(drafted)
                )
            elif confirmed and rating == "CRH":
                totals.update(
                    crh_from_mature_attempts=1, mature_drafted_crh=int(drafted)
                )
    shadows = {}
    for (model, rule, scoring), group in groups.items():
        shadow = Counter(
            pairs=len(group) // 2,
            scored_pairs=0,
            choices_differ=0,
            mature_complete_pairs=0,
            missing_mature_pairs=0,
            fifo_crh=0,
            ranked_crh=0,
            fifo_only_crh=0,
            ranked_only_crh=0,
        )

        def value(row):
            _, _, stage, rating, _ = row
            if stage == "confirmed":
                return None if rating is None else rating == "CRH"
            return None if stage in ("sending", "ready") else False

        for a, b in zip(group[::2], group[1::2]):
            if a[1] is None or b[1] is None:
                continue
            pick = b if b[1] > a[1] else a
            shadow.update(
                scored_pairs=1,
                choices_differ=int(pick is b),
                fifo_drafted=int(bool(a[4])),
                ranked_drafted=int(bool(pick[4])),
                fifo_confirmed=int(a[2] == "confirmed"),
                ranked_confirmed=int(pick[2] == "confirmed"),
            )
            if now < min(end, max(a[0], b[0]) + 8 * 3600) + 84 * 3600:
                continue
            x, y = value(a), value(pick)
            if x is None or y is None:
                shadow["missing_mature_pairs"] += 1
                continue
            shadow.update(
                mature_complete_pairs=1,
                fifo_crh=int(x),
                ranked_crh=int(y),
                fifo_only_crh=int(x and not y),
                ranked_only_crh=int(y and not x),
            )
        shadows[model, rule, scoring] = dict(shadow)
    live = defaultdict(Counter)
    reader_groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for (
        arm,
        model,
        rule,
        chosen,
        same,
        verdict,
        created,
        outcome,
        drafted,
        stage,
        exact,
        rating,
        ranked_type,
        ranked_media,
        pair_created,
        early_exact_rating,
        week_rating,
    ) in db.execute("""
        SELECT t.arm,t.model,t.rule,t.at,coalesce(t.quote_control,t.fifo)=t.ranked,t.tie_verdict,i.created,t.outcome,t.drafted,s.stage,
               s.draft_digest=s.receipt_digest,q.rating, forecast.tag, media.has_original, pair.created, e72.rating, w.rating
        FROM public_priority_trials t
        JOIN public_feed_impressions i ON i.post=t.pick LEFT JOIN submissions s ON s.post=t.pick AND s.mode='public'
            AND s.generation=t.generation AND s.arm='post_priority_extra/'||t.arm
        LEFT JOIN official_quality q ON q.mode='public' AND q.post=s.post
        LEFT JOIN public_type_shadow forecast ON forecast.post=t.ranked AND forecast.model=t.model
            AND t.rule='reader-claim-type/'||forecast.fit AND forecast.status='scored' AND forecast.judged<=t.at
        LEFT JOIN public_media_posts media ON media.post=t.ranked AND media.recorded<=t.at
        LEFT JOIN (SELECT p.trial_id,max(i.created) created FROM public_post_priority p
                   JOIN public_feed_impressions i USING(post) WHERE p.trial_id IS NOT NULL
                   GROUP BY p.trial_id HAVING count(*)=2) pair ON pair.trial_id=t.id
        LEFT JOIN public_rating_receipts e72 ON e72.note_id=s.note_id AND e72.post=s.post
                   AND e72.digest=s.draft_digest AND e72.age_hours=72
        LEFT JOIN public_rating_receipts w ON w.note_id=s.note_id AND w.post=s.post
                   AND w.digest=s.draft_digest AND w.age_hours=168"""):
        c = Counter()
        confirmed = stage == "confirmed"
        if verdict:
            c["comparison_" + verdict] += 1
        c.update(
            assigned=1,
            same_choice=int(same),
            attempted=int(outcome not in (None, "expired_before_search")),
            drafted=drafted,
            positive=int(outcome == "positive"),
            confirmed=int(confirmed),
            mature_assigned=0,
            mature_confirmed=0,
            mature_unknown=0,
            mature_crh=0,
            mature_crnh=0,
            mature_nmr=0,
        )
        early_clock = created
        if arm in READER_ARMS:
            early_clock = pair_created
            rating = early_exact_rating
            exact = rating is not None
        if (
            early_clock is not None
            and now >= min(end, early_clock + 8 * 3600) + 84 * 3600
        ):
            c.update(
                {
                    "mature_" + k: v
                    for k, v in slot_outcome(stage, exact, rating, drafted).items()
                }
            )
        elif early_clock is None:
            c["unknown_early_deadline"] += 1
        if confirmed and week_rating:
            c["week_observed"] += 1
        # Apply one maturity deadline to either randomized choice in a pair.
        if pair_created is None:
            c["week_pair_clock_unknown"] += 1
        elif now >= min(end, pair_created + 8 * 3600) + PUBLIC_WEEK + 12 * 3600:
            c.update(
                {
                    "week_" + k: v
                    for k, v in slot_outcome(
                        stage, week_rating is not None, week_rating, drafted
                    ).items()
                }
            )
            if confirmed and week_rating and early_exact_rating:
                c[f"week_transition_{early_exact_rating}_to_{week_rating}"] += 1
        key = (model, rule, chosen >= start)
        live[*key, arm].update(c)
        if arm in ("reader_fifo", "reader_ranked"):
            group = "explicit_claim" if ranked_type else "unknown_type"
            if ranked_type == "no_claim":
                group = (
                    "no_claim/"
                    + {
                        1: "original_attachment",
                        0: "no_original_attachment",
                        None: "unknown_attachment",
                    }[ranked_media]
                )
            reader_groups[key][group][arm].update(c)
    keys = set(shadows) | {key[:3] for key in live}
    return [
        {
            "model": model,
            "rule": rule,
            "period": "scoring_window" if scoring else "before_scoring",
            "arrivals": len(groups[model, rule, scoring]),
            "scored": sum(r[1] is not None for r in groups[model, rule, scoring]),
            "by_priority_level": {
                name: level_report(counts)
                for name, counts in by_level[model, rule, scoring].items()
            },
            "shadow_half_budget": shadows.get((model, rule, scoring), {}),
            "reader_by_ranked_alternative": {
                name: {
                    arm: extra_report(cells[arm])
                    for arm in ("reader_fifo", "reader_ranked")
                }
                for name, cells in reader_groups[model, rule, scoring].items()
            },
            "extra_search": {
                arm: extra_report(live[model, rule, scoring, arm])
                for arm in (
                    "fifo",
                    "ranked",
                    "tie_fifo",
                    "tie_ranked",
                    "quote_original",
                    "quote_context",
                    "reader_fifo",
                    "reader_ranked",
                    *GAP_ARMS,
                    *MIXED_ARMS,
                )
            },
        }
        for model, rule, scoring in sorted(keys)
    ]
