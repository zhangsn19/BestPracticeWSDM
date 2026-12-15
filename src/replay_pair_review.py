"""Read-only diagnostic of resolved public notes. Does not invoke the writer or submit."""

import json
import os
from concurrent.futures import ThreadPoolExecutor

from check_scores import get_notes_written
from cnapi.get_api_eligible_posts import get_original_for_review
from data_models import ProposedMisleadingNote
from note_writer import pair_review
from public_source_review import verify_positive
from quality import rating_label, receipt_status
from quota_selection import intact, source_gap


def replay(info, model):
    post = get_original_for_review(str(info["post_id"]))
    if not post or not intact(post):
        return {"result": "original_unavailable"}
    note = ProposedMisleadingNote(post_id=post.post.post_id, note_text=info["text"],
                                   misleading_tags=info["misleading_tags"],
                                   trustworthy_sources=info["trustworthy_sources"])
    audit = {}
    if not verify_positive(post, note, (), model=model, audit=audit, final=True):
        return {"result": "unverified", "reason": source_gap(audit) or audit.get("citation_mismatch")
                or audit.get("claim_verdict") or audit.get("reason") or audit.get("relation") or "material_check",
                "material": {k: audit[k] for k in ("target_claim", "cited_finding", "relation",
                    "all_citations_checked", "citation_capture", "supported") if k in audit}}
    pair_review.grade(post, note, audit, model)
    return {"result": "graded", "challenge": audit.get("counterexample_review"),
            "blind_question": audit.get("blind_question"), "blind_answer": audit.get("blind_answer"),
            "implication": audit.get("implication_review"), **audit["pair_review"]}


def resolved(notes):
    return {str(n["id"]): n for n in notes if rating_label(receipt_status(n)) in ("CRH", "CRNH")}


if __name__ == "__main__":
    model = os.environ["NOTE_MODEL_NAME"]
    rows = resolved(get_notes_written(test_mode=False))
    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = {nid: workers.submit(replay, n["info"], model) for nid, n in rows.items()}
        for nid, job in jobs.items():
            try:
                result = job.result()
            except Exception as exc:
                result = {"result": "error", "error": type(exc).__name__}
            print(json.dumps(dict(note_id=nid, status=rating_label(receipt_status(rows[nid])), **result),
                             ensure_ascii=False), flush=True)
