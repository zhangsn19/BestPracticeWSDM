"""Reflect on past failures and test research instructions on fresh paired posts."""

import argparse
import json
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass, replace
from math import comb
from pathlib import Path

import rsi_feedback
from note_writer.llm_util import get_grok_search_json_response

SCREEN = 12
CONFIRM = 24
FIRST = (
    "Locate the original attributable record for the checkable claim. Compare the "
    "speaker, date, units or media provenance against that record. If a discrepancy "
    "materially changes the interpretation, lead with that discrepancy and cite the "
    "record directly. Preserve its scope and uncertainty."
)


@dataclass(frozen=True)
class Trial:
    generation: int
    model: str
    incumbent: str
    challenger: str
    phase: str

    @property
    def serving_policy(self):
        return self.challenger if self.phase == "promoted" else self.incumbent


def connect(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    rsi_feedback.initialize(db)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS experiments (
            generation INTEGER PRIMARY KEY, model TEXT NOT NULL, parent INTEGER,
            incumbent TEXT NOT NULL, challenger TEXT NOT NULL, phase TEXT NOT NULL,
            mode TEXT NOT NULL DEFAULT 'test'
        );
        CREATE TABLE IF NOT EXISTS quality_reports (
            generation INTEGER, mode TEXT, report TEXT, PRIMARY KEY(generation, mode)
        );
        CREATE TABLE IF NOT EXISTS pairs (
            model TEXT, post TEXT, generation INTEGER, phase TEXT,
            incumbent TEXT NOT NULL, challenger TEXT NOT NULL,
            PRIMARY KEY (model, post)
        );
    """)
    if "mode" not in {c[1] for c in db.execute("PRAGMA table_info(experiments)")}:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if "mode" not in {
                c[1] for c in db.execute("PRAGMA table_info(experiments)")
            }:
                db.execute(
                    "ALTER TABLE experiments ADD COLUMN mode TEXT NOT NULL DEFAULT 'test'"
                )
                # Prior generations that already served the public feed can contain mixed
                # observations. Preserve their history and seed a fresh trial on upgrade.
                tables = {
                    r[0]
                    for r in db.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                for table in (
                    "quality_reports",
                    "learning_examples",
                    "quality_assignments",
                    "submissions",
                ):
                    if table in tables:
                        db.execute(f"""UPDATE experiments SET mode='legacy' WHERE generation IN
                            (SELECT generation FROM {table} WHERE mode='public')""")
    return db


def latest_trial(db, model, mode="test"):
    # Evaluation-only replays can read an old database without migrating it.
    migrated = "mode" in {c[1] for c in db.execute("PRAGMA table_info(experiments)")}
    if not migrated and mode != "test":
        return None
    query = "SELECT generation,model,incumbent,challenger,phase FROM experiments WHERE model=?"
    params = (model,)
    if migrated:
        query += " AND mode=?"
        params += (mode,)
    row = db.execute(query + " ORDER BY generation DESC LIMIT 1", params).fetchone()
    return Trial(*row) if row else None


def tally(rows):
    unobserved = sum(b == "shadow_pending" for _, b in rows)
    valid = [
        (a, b) for a, b in rows if b != "shadow_pending" and "error" not in (a, b)
    ]
    recovered = Counter(a for a, b in valid if a != "positive" and b == "positive")
    regressed = Counter(b for a, b in valid if a == "positive" and b != "positive")
    wins = recovered.total()
    losses = regressed.total()
    discordant = wins + losses
    probability = (
        sum(comb(discordant, k) for k in range(wins, discordant + 1)) / 2**discordant
    )
    return {
        "comparable": len(valid),
        "errors": len(rows) - len(valid) - unobserved,
        "unobserved_shadows": unobserved,
        "wins": wins,
        "losses": losses,
        "recovered_from": dict(recovered),
        "regressed_to": dict(regressed),
        "incumbent_positive": sum(a == "positive" for a, _ in valid),
        "challenger_positive": sum(b == "positive" for _, b in valid),
        "one_sided_sign_p": round(probability, 6),
    }


def observations(db, generation, phase):
    return db.execute(
        "SELECT incumbent, challenger FROM pairs WHERE generation=? AND phase=?",
        (generation, phase),
    ).fetchall()


@dataclass(frozen=True)
class ResearchStrategy:
    instruction: str
    use_request_suggestions: bool = False
    use_attached_media: bool = False
    separate_research: bool = False
    search_recipe: str = ""
    open_citations: bool = False
    reader_query: bool = False
    use_cited_excerpts: bool = False
    use_official_x_records: bool = False
    image_query: bool = False

    @classmethod
    def decode(cls, policy):
        if policy.startswith("{"):
            try:
                value = json.loads(policy)
            except ValueError:
                value = None
            if isinstance(value, dict) and isinstance(value.get("instruction"), str):
                return cls(
                    value["instruction"],
                    value.get("use_request_suggestions") is True,
                    value.get("use_attached_media") is True,
                    value.get("separate_research") is True,
                    value["search_recipe"]
                    if isinstance(value.get("search_recipe"), str)
                    else "",
                    value.get("open_citations") is True,
                    value.get("reader_query") is True,
                    value.get("use_cited_excerpts") is True,
                    value.get("use_official_x_records") is True,
                    value.get("image_query") is True,
                )
        return cls(policy)

    def encode(self):
        data = asdict(self)
        if not self.separate_research:
            del data["separate_research"]  # Keep existing policy IDs stable.
        if not self.search_recipe:
            del data["search_recipe"]
        if not self.open_citations:
            del data["open_citations"]
        if not self.reader_query:
            del data["reader_query"]
        if not self.use_cited_excerpts:
            del data["use_cited_excerpts"]
        if not self.use_official_x_records:
            del data["use_official_x_records"]
        if not self.image_query:
            del data["image_query"]
        return json.dumps(data, ensure_ascii=False)


def research_settings(policy):
    strategy = ResearchStrategy.decode(policy)
    return strategy.instruction, strategy.use_request_suggestions


def reflect(parent, history, feedback):
    schema = {
        "type": "object",
        "properties": {
            "instruction": {"type": "string"},
            "use_request_suggestions": {"type": "boolean"},
        },
        "required": ["instruction", "use_request_suggestions"],
        "additionalProperties": False,
    }
    prompt = (
        "Improve one research or writing instruction for an autonomous Community Notes writer. "
        "You get aggregate outcome counts and the last experiments. Propose a different, "
        "testable change addressing a recurring failure. Return a standalone instruction "
        "of at most 600 characters. It can guide evidence retrieval and phrasing only. "
        "The optional use_request_suggestions field makes untrusted leads from people "
        "requesting a note available only to the first research pass. You may change that "
        "setting alone, or keep it and change the instruction. Change one factor at a time. "
        "Optimize the probability that each submitted note gets all three High grades in test mode "
        "or CRH when public, alongside total helpful coverage. Use resolved outcomes and their "
        "denominators. "
        + rsi_feedback.PAIRED_GUIDANCE
        + "Favor genuinely necessary context with direct citations and neutral phrasing. "
        "Keep abstention, independent source verification and all scoring gates intact. "
        "Do not name particular posts, accounts, URLs or individuals. "
        + json.dumps(
            {
                "current_instruction": parent,
                "experiments": history,
                "operational_feedback": feedback,
            },
            ensure_ascii=False,
        )
    )
    response = get_grok_search_json_response(prompt, schema, search=False)
    hint = response["instruction"].strip()
    leads = response["use_request_suggestions"]
    if type(leads) is not bool or not 1 <= len(hint) <= 600:
        raise ValueError("Invalid research strategy")
    base = ResearchStrategy.decode(parent)
    tried = {
        ResearchStrategy.decode(p)
        for p in [parent, *(h["challenger"] for h in history)]
    }
    # Each candidate changes just one input. If the proposed toggle was already
    # evaluated, the proposed wording may still be novel under the original settings.
    for candidate in (
        replace(base, use_request_suggestions=leads),
        replace(base, instruction=hint),
    ):
        if candidate not in tried:
            return candidate.encode()
    raise ValueError("Reflector proposed a previously tried strategy")


def experiment_history(db, model, mode="test"):
    history = []
    for row in db.execute(
        "SELECT * FROM experiments WHERE model=? AND mode=? ORDER BY generation DESC LIMIT 4",
        (model, mode),
    ):
        failures = {
            side: dict(
                Counter(
                    x[0]
                    for x in db.execute(
                        f"SELECT {side} FROM pairs WHERE generation=?",
                        (row["generation"],),
                    )
                )
            )
            for side in ("incumbent", "challenger")
        }
        history.append(
            {
                "incumbent": row["incumbent"],
                "challenger": row["challenger"],
                "decision": row["phase"],
                "screen": tally(observations(db, row["generation"], "screen")),
                "outcomes": failures,
                "official_quality_trials": {
                    m: json.loads(report)
                    for m, report in db.execute(
                        "SELECT mode,report FROM quality_reports WHERE generation=?",
                        (row["generation"],),
                    )
                },
                "confirmation": tally(observations(db, row["generation"], "confirm")),
            }
        )
    return history


def media_trial_history(db, model):
    """Report matched still-image trials to the designer across qualification and public service."""
    comparisons = []
    for generation, mode, incumbent, challenger, phase in db.execute(
        """SELECT generation,mode,incumbent,challenger,phase FROM experiments
           WHERE model=? AND mode IN ('test','public') ORDER BY generation DESC""",
        (model,),
    ):
        base, alternative = map(ResearchStrategy.decode, (incumbent, challenger))
        if (
            base == alternative
            or replace(base, use_attached_media=alternative.use_attached_media)
            != alternative
        ):
            continue
        comparisons.append(
            {
                "generation": generation,
                "mode": mode,
                "phase": phase,
                "incumbent_images": base.use_attached_media,
                "challenger_images": alternative.use_attached_media,
                "screen": tally(observations(db, generation, "screen")),
                "confirm": tally(observations(db, generation, "confirm")),
            }
        )
        if len(comparisons) == 4:
            break
    return comparisons


def policy(
    db,
    model,
    feedback=None,
    propose=reflect,
    first=FIRST,
    compare_media=False,
    compare_research=False,
    learning_mode=None,
    *,
    mode=None,
):
    mode = mode or learning_mode or "test"
    latest = latest_trial(db, model, mode)
    if latest and latest.phase not in {"promoted", "retained"}:
        return latest
    history = experiment_history(db, model, mode)
    seed = latest
    if not latest and mode == "public":
        sources = [latest_trial(db, model, source) for source in ("test", "legacy")]
        seed = max((s for s in sources if s), key=lambda s: s.generation, default=None)
    parent = seed.serving_policy if seed else ""
    base = ResearchStrategy.decode(parent)
    interventions = []
    if compare_media and not base.use_attached_media:
        interventions.append(replace(base, use_attached_media=True))
    if compare_research and not base.separate_research:
        interventions.append(replace(base, separate_research=True))
    used = {
        ResearchStrategy.decode(r[0])
        for r in db.execute(
            "SELECT challenger FROM experiments WHERE model=? AND mode=?", (model, mode)
        )
    }
    intervention = next((s for s in interventions if s not in used), None)
    design = None
    if latest and learning_mode:
        past = [
            dict(row)
            for row in db.execute(
                """SELECT d.dimension,d.hypothesis,e.phase FROM learning_designs d
            JOIN experiments e USING (generation) WHERE e.model=? AND e.mode=?
            ORDER BY e.generation DESC LIMIT 12""",
                (model, mode),
            )
        ]
        evidence = dict(feedback or {})
        if compare_media:
            evidence["paired_media_trials"] = media_trial_history(db, model)
        challenger, dimension, hypothesis = rsi_feedback.design(
            base,
            used,
            history,
            evidence,
            rsi_feedback.diagnose(db, model, learning_mode),
            past,
            compare_media=compare_media,
        )
        design = dimension, hypothesis
    elif not latest and seed and seed.phase in {"screen", "confirm", "quality"}:
        challenger = seed.challenger
    elif not latest and seed and first == parent and not intervention:
        challenger = "" if parent else seed.challenger
    elif intervention:
        challenger = intervention.encode()
    else:
        challenger = propose(parent, history, feedback or {}) if latest else first
    if challenger is None:
        if latest:
            return Trial(latest.generation, model, parent, "", "serving")
        # A backend with an exhausted candidate set still serves its incumbent.
        challenger = parent
    phase = "retained" if challenger == parent else "screen"
    with db:
        new = db.execute(
            "INSERT INTO experiments(model,parent,incumbent,challenger,phase,mode) VALUES(?,?,?,?,?,?)",
            (model, seed.generation if seed else None, parent, challenger, phase, mode),
        )
        if design:
            db.execute(
                "INSERT INTO learning_designs VALUES(?,?,?)",
                (new.lastrowid, *design),
            )
    if phase == "retained":
        return Trial(new.lastrowid, model, parent, "", "serving")
    return Trial(new.lastrowid, model, parent, challenger, phase)


def observe(db, trial, post, incumbent, challenger):
    db.execute(
        "INSERT OR IGNORE INTO pairs VALUES(?,?,?,?,?,?)",
        (trial.model, post, trial.generation, trial.phase, incumbent, challenger),
    )


def advance(db, trial):
    rows = observations(db, trial.generation, trial.phase)
    stats = tally(rows)
    target = SCREEN if trial.phase == "screen" else CONFIRM
    if stats["comparable"] < target:
        return None
    # Tied yield with real passing drafts can still improve quality per note.
    promising = stats["challenger_positive"] > 0 and stats["wins"] >= stats["losses"]
    decision = (
        ("confirm" if trial.phase == "screen" else "quality")
        if promising
        else "retained"
    )
    with db:
        db.execute(
            "UPDATE experiments SET phase=? WHERE generation=? AND phase=?",
            (decision, trial.generation, trial.phase),
        )
    return dict(
        generation=trial.generation, phase=trial.phase, decision=decision, **stats
    )


def report(db):
    results = []
    for row in db.execute(
        "SELECT * FROM experiments ORDER BY generation DESC LIMIT 10"
    ):
        results.append(
            {
                **dict(row),
                **{
                    phase: tally(observations(db, row["generation"], phase))
                    for phase in ("screen", "confirm")
                },
            }
        )
    return results


def replay_revisions(paths):
    """Replay completed legacy revision opportunities once per post, in log order."""
    first_results = {}
    for path in paths:
        stages = {}
        for line in path.read_text().splitlines():
            event = json.loads(line)
            kind, post = event["event"], event.get("post_id")
            if kind == "decision":
                stages[post] = {"stage": "initial"}
            elif kind == "evaluation" and post in stages:
                state = stages[post]
                score = event["claim_opinion_score"]
                if state["stage"] == "initial":
                    state.update(stage="initial_scored", initial=score)
                elif state["stage"] == "revised" and state.get("initial", 1) <= 0:
                    first_results.setdefault(
                        post, "positive" if score > 0 else "nonpositive"
                    )
                    state["stage"] = "done"
            elif kind == "revision" and post in stages:
                state = stages[post]
                if state["stage"] != "initial_scored" or state.get("initial", 1) > 0:
                    continue
                if event.get("outcome") == "model_pass":
                    state["stage"] = "revised"
                else:
                    outcome = event.get("outcome") or "error"
                    first_results.setdefault(
                        post, "error" if "failed (" in outcome else outcome
                    )
                    state["stage"] = "done"
            elif kind == "evaluation_error" and post in stages:
                if stages[post]["stage"] == "revised":
                    first_results.setdefault(post, "error")
                stages[post]["stage"] = "done"
    counts = Counter(first_results.values())
    return {
        "unique_completed_revision_opportunities": len(first_results),
        "outcomes": dict(counts),
        "comparison_to_initial_rejection": tally(
            [("nonpositive", result) for result in first_results.values()]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument(
        "--replay-legacy",
        type=Path,
        nargs="+",
        help="Replay completed historical revisions locally",
    )
    args = parser.parse_args()
    if args.replay_legacy:
        print(json.dumps(replay_revisions(args.replay_legacy), indent=2))
        raise SystemExit(0)
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        print(json.dumps(report(db), ensure_ascii=False, indent=2))
