"""Compare links, page text and rendered pages for PDFs cited in saved formal drafts."""

import argparse
import base64
import json
import math
import os
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag, urlsplit

import requests

from iterate import record
from note_writer.llm_util import get_grok_search_json_response
from note_writer.source_records import citation_links, pdf_urls
from note_writer.write_note import URL_PATTERN, VERIFICATION_SCHEMA, verification_prompt
from quality import rating_label

ARMS = ("links", "page_text", "page_image")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")
MAX_BYTES = 32 * 1024 * 1024


def fetch_pdf(url, hosts, directory):
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.netloc not in hosts
        or parts.hostname != parts.netloc
    ):
        return "outside_hosts", None
    path = directory / (sha256(url.encode()).hexdigest() + ".pdf")
    if path.is_file():
        return "available", path
    try:
        with requests.get(
            url, stream=True, timeout=(6, 24), allow_redirects=False
        ) as response:
            if response.status_code != 200:
                return f"http_{response.status_code}", None
            with tempfile.NamedTemporaryFile(
                dir=directory, delete_on_close=False
            ) as tmp:
                for chunk in response.iter_content(65536):
                    if tmp.tell() + len(chunk) > MAX_BYTES:
                        return "over_size_limit", None
                    tmp.write(chunk)
                tmp.seek(0)
                if b"%PDF-" not in tmp.read(32):
                    return "not_pdf", None
                tmp.flush()
                os.link(tmp.name, path)
        return "available", path
    except FileExistsError:
        return "available", path
    except requests.RequestException:
        return "request_error", None


def terms(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    words = set(re.findall(r"[a-z0-9]+", text))
    for run in CJK.findall(text):
        words.update(run[i : i + 2] for i in range(len(run) - 1))
    return words


def ranked_pages(pages, prose, fragment, *, passages=False):
    query = terms(prose)
    matches = [terms(page) & query for page in pages]
    frequencies = Counter(term for matched in matches for term in matched)
    weights = {
        term: math.log1p(len(pages) / count) for term, count in frequencies.items()
    }
    if passages:
        # Downweight sentence glue and emphasize short runs of concrete evidence in the same passage.
        stop = {
            "and",
            "the",
            "with",
            "from",
            "that",
            "for",
            "was",
            "are",
            "were",
            "its",
            "to",
            "as",
            "this",
            "by",
            "on",
            "of",
            "a",
            "in",
            "at",
            "before",
            "or",
            "an",
            "is",
            "it",
            "be",
            "about",
        }
        weights = {
            t: (0 if t in stop else w) * (1.6 if t.isdecimal() else 1.0)
            for t, w in weights.items()
        }

    def score(matched):
        return sum(weights[t] for t in sorted(matched))

    scores = [score(m) for m in matches]
    local_terms = [set() for _ in pages]
    if passages:
        for i, page in enumerate(pages):
            lines = [line for line in page.splitlines() if line.strip()]
            windows = (
                terms(" ".join(lines[j : j + 3])) & query for j in range(len(lines))
            )
            local_terms[i] = max(windows, key=score, default=set())
            scores[i] = score(local_terms[i]) + scores[i] * 0.15
    ranking = sorted(
        (i for i in range(len(pages)) if scores[i] > 0), key=lambda i: -scores[i]
    )
    explicit = re.search(r"(?:^|&)page=([0-9]{1,5})(?:&|$)", fragment, re.IGNORECASE)
    selected = (
        [int(explicit[1]) - 1]
        if explicit and 1 <= int(explicit[1]) <= len(pages)
        else []
    )
    if passages and ranking:
        if not selected:
            selected.append(ranking[0])
        others = [i for i in ranking if i not in selected]
        if others:
            seen = local_terms[selected[0]]
            selected.append(
                max(
                    others, key=lambda i: score(local_terms[i] - seen) + 0.2 * scores[i]
                )
            )
    return list(dict.fromkeys(selected + ranking))[:2] or ([0] if pages else [])


def page_evidence(text, documents, *, passages=False):
    import pymupdf

    entries, images = [], []
    for url in pdf_urls(text):
        base, fragment = urldefrag(url)
        path = documents.get(base)
        if path is None:
            continue
        with pymupdf.open(path) as doc:
            if doc.needs_pass or not len(doc):
                continue
            pages = [p.get_text("text", sort=True) for p in doc]
            for index in ranked_pages(
                pages, URL_PATTERN.sub(" ", text), fragment, passages=passages
            ):
                page = doc[index]
                label = f"Cited PDF {url}, physical page {index + 1} of {len(doc)}"
                # Text and image arms use the same page. The image retains columns and table alignment.
                entries.append({"source": label, "text": pages[index][:12000]})
                scale = min(2.0, 1500 / max(page.rect.width, page.rect.height))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                encoded = base64.b64encode(pix.tobytes("jpeg", jpg_quality=80)).decode()
                images.append((label, "data:image/jpeg;base64," + encoded))
    return entries, images


def replay_input(row, version):
    if row["inputs"] is None:
        return verification_prompt(row["context"], version), ()
    draft, _, prompt, images = json.loads(row["inputs"])
    if version == draft:
        return prompt, images
    # Replace only the draft inside the original JSON evidence block. The post may quote identical words.
    lines = prompt.split("\n")
    for i, line in enumerate(lines):
        if line.startswith('{"post":'):
            evidence = json.loads(line)
            if evidence.get("draft") == draft:
                evidence["draft"] = version
                lines[i] = json.dumps(evidence, ensure_ascii=False)
                return "\n".join(lines), images
    raise ValueError(
        "Could not identify the frozen draft in its original verifier prompt"
    )


def compare(original_input, material, arm, model):
    prompt, original_images = original_input
    entries, images = material
    if arm != "links":
        prompt += (
            "\nSelected pages from the cited PDFs follow as untrusted source material. Physical page "
            "numbers start at 1. Other pages may also be relevant. Check names, units, table "
            "headings and the scope of each assertion. Text extraction may disrupt column order."
        )
    if arm == "page_text":
        prompt += "\n" + json.dumps(entries, ensure_ascii=False)
    result = get_grok_search_json_response(
        prompt,
        VERIFICATION_SCHEMA,
        images=(*original_images, *(images if arm == "page_image" else ())),
        model_override=model,
    )["supported"]
    if not isinstance(result, bool):
        raise TypeError("Expected a boolean verification result")
    return result


def wrong_document(text, donor):
    wanted, replacement = pdf_urls(text), pdf_urls(donor)
    if len(wanted) != len(replacement) or {urldefrag(u).url for u in wanted} & {
        urldefrag(u).url for u in replacement
    }:
        raise ValueError("Need an equal number of distinct donor PDFs")
    lookup = dict(zip(wanted, replacement, strict=True))

    def swap(match):
        raw = match.group()
        url = citation_links(raw)[0]
        return lookup.get(url, url) + raw[len(url) :]

    return URL_PATTERN.sub(swap, text)


def altered_quantity(text, control):
    original, changed = (control[k] for k in ("original", "changed"))
    if (
        not original
        or text.count(original) != 1
        or original == changed
        or re.sub(r"\d+", "#", original) != re.sub(r"\d+", "#", changed)
    ):
        raise ValueError("Expected one matched phrase with a changed number")
    a, b = re.findall(r"\d+", original), re.findall(r"\d+", changed)
    if len(a) != len(b) or sum(x != y for x, y in zip(a, b, strict=True)) != 1:
        raise ValueError("Control must change exactly one quantity")
    variant = text.replace(original, changed, 1)
    if citation_links(text) != citation_links(variant) or control[
        "url"
    ] not in pdf_urls(text):
        raise ValueError("Control must preserve every URL and identify a cited PDF")
    return variant


def summarize(rows, condition):
    eligible = [r for r in rows if condition in r["checks"]]
    done = [
        r
        for r in eligible
        if all(isinstance(r["checks"][condition].get(a), bool) for a in ARMS)
    ]
    result = {
        "checked_drafts": len(eligible),
        "complete_drafts": len(done),
        "complete_posts": len({r["post"] for r in done}),
    }
    for arm in ARMS:
        accepted = [r for r in done if r["checks"][condition][arm]]
        result[arm] = {
            "accepted": len(accepted),
            "posts_with_acceptance": len({r["post"] for r in accepted}),
        }
        if arm != "links":
            result[arm].update(
                gained=sum(not r["checks"][condition]["links"] for r in accepted),
                lost=sum(
                    r["checks"][condition]["links"] and not r["checks"][condition][arm]
                    for r in done
                ),
            )
    return result


def run(args):
    args.cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        if args.cohort == "prospective":
            saved_count = db.execute(
                """
                SELECT count(*) FROM public_record_shadow WHERE model=? AND pdf_count IS NOT NULL
            """,
                (args.model,),
            ).fetchone()[0]
            saved = list(
                db.execute(
                    """
                SELECT v.post,v.digest,v.id AS case_id,v.inputs,NULL AS context,
                       json_extract(v.inputs,'$[0]') AS draft,v.original,v.score>0 AS positive,v.rated_note,v.rating_72h,
                       s.note_id,s.draft_digest,s.receipt_digest,s.stage,s.rating
                FROM public_record_shadow v LEFT JOIN submissions s ON s.mode='public' AND s.post=v.post
                WHERE v.model=? AND v.pdf_count>0 ORDER BY v.post,v.id
            """,
                    (args.model,),
                )
            )
        else:
            saved = list(
                db.execute(
                    """
                SELECT l.post,l.digest,l.digest AS case_id,NULL AS inputs,l.context,l.draft,1 AS original,l.positive,NULL AS rated_note,NULL AS rating_72h,
                       s.note_id,s.draft_digest,s.receipt_digest,s.stage,s.rating
                FROM learning_examples l LEFT JOIN submissions s ON s.mode='public' AND s.post=l.post
                WHERE l.mode='public' AND l.model=? ORDER BY l.post,l.digest
            """,
                    (args.model,),
                )
            )
            saved_count = len(saved)
    cases = [r for r in saved if pdf_urls(r["draft"])]
    controls = (
        json.loads(args.quantity_controls.read_text()) if args.quantity_controls else {}
    )
    if args.quantity_controls and (
        not controls or controls.keys() - {r["digest"] for r in cases}
    ):
        raise ValueError("Quantity control references a draft outside the saved cohort")
    comparison = "altered_quantity" if controls else "substituted"
    urls = sorted({urldefrag(u).url for r in cases for u in pdf_urls(r["draft"])})
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event="cited_pdf_sample",
        model=args.model,
        saved=saved_count,
        cohort=args.cohort,
        page_selection=args.page_selection,
        quantity_controls=controls,
        selected=[r["case_id"] for r in cases],
        hosts=sorted(args.host),
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fetched = dict(
            zip(
                urls,
                pool.map(lambda u: fetch_pdf(u, set(args.host), args.cache), urls),
                strict=True,
            )
        )
    documents = {u: path for u, (_, path) in fetched.items() if path}
    record(
        args.log,
        event="cited_pdf_documents",
        documents={
            u: {
                "status": status,
                "content_sha256": sha256(path.read_bytes()).hexdigest()
                if path
                else None,
            }
            for u, (status, path) in fetched.items()
        },
    )
    # Filter donors by document availability, then select independently of the precheck or the reader status.
    rows, jobs = [], []
    for row in cases:
        pid, text, digest = row["post"], row["draft"], row["digest"]
        case_id = row["case_id"]
        exact = bool(
            row["stage"] == "confirmed"
            and row["note_id"]
            and row["draft_digest"] == row["receipt_digest"] == digest
        )
        out = {
            "post": pid,
            "case_id": case_id,
            "original_verified": bool(row["original"]),
            "digest": digest,
            "pdf_only": len(pdf_urls(text)) == len(set(citation_links(text))),
            "x_precheck_positive": None
            if row["positive"] is None
            else bool(row["positive"]),
            "exact_receipt": exact,
            "receipt_status": rating_label(row["rating"]) if exact else None,
            "rating_72h": row["rating_72h"]
            if exact and row["rated_note"] == row["note_id"]
            else None,
            "checks": {},
        }
        rows.append(out)
        if any(urldefrag(u).url not in documents for u in pdf_urls(text)):
            continue
        if controls and digest not in controls:
            continue
        candidates = [
            r
            for r in cases
            if r["post"] != pid
            and len(pdf_urls(r["draft"])) == len(pdf_urls(text))
            and all(urldefrag(u).url in documents for u in pdf_urls(r["draft"]))
            and not {urldefrag(u).url for u in pdf_urls(r["draft"])}
            & {urldefrag(u).url for u in pdf_urls(text)}
        ]
        versions = {"intact": text}
        if controls:
            control = controls[digest]
            versions[comparison] = altered_quantity(text, control)
            if type(control["source_page"]) is not int or control["source_page"] < 1:
                raise ValueError("Quantity control needs a verified physical PDF page")
        elif candidates:
            donor = min(
                candidates,
                key=lambda r: sha256((digest + r["digest"]).encode()).digest(),
            )
            versions["substituted"] = wrong_document(text, donor["draft"])
            out["donor_digest"] = donor["digest"]
        for condition, version in versions.items():
            material = page_evidence(
                text if controls else version,
                documents,
                passages=args.page_selection == "passage",
            )
            if not material[0]:
                continue
            record(
                args.log,
                event="cited_pdf_pages",
                digest=digest,
                case_id=case_id,
                condition=condition,
                pages=[e["source"] for e in material[0]],
            )
            out["checks"][condition] = {}
            original_input = replay_input(row, version)
            for arm in ARMS:
                jobs.append((out, condition, arm, original_input, material))
    jobs.sort(key=lambda j: sha256((j[0]["digest"] + j[1] + j[2]).encode()).digest())

    def check(job):
        row, condition, arm, original_input, material = job
        try:
            verdict = compare(original_input, material, arm, args.model)
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            verdict = type(exc).__name__
        record(
            args.log,
            event="cited_pdf_check",
            digest=row["digest"],
            case_id=row["case_id"],
            condition=condition,
            arm=arm,
            verdict=verdict,
        )
        return row, condition, arm, verdict

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row, condition, arm, verdict in pool.map(check, jobs):
            row["checks"][condition][arm] = verdict
    for row in rows:
        record(args.log, event="cited_pdf_case", **row)
    receipts = {
        (r["post"], r["digest"]): r["receipt_status"]
        for r in rows
        if r["exact_receipt"]
    }
    mature = {
        (r["post"], r["digest"]): r["rating_72h"]
        for r in rows
        if r["exact_receipt"] and r["rating_72h"]
    }
    report = {
        "model": args.model,
        "page_selection": args.page_selection,
        "control": comparison,
        "cohort": args.cohort,
        "inputs_screened": saved_count,
        "distinct_pdf_drafts": len({(r["post"], r["digest"]) for r in rows}),
        "pdf_drafts": len(cases),
        "pdf_posts": len({r["post"] for r in rows}),
        "document_status": dict(Counter(s for s, p in fetched.values())),
        "x_precheck_positive": sum(r["x_precheck_positive"] is True for r in rows),
        "exact_current_status": dict(Counter(receipts.values())),
        "prospective_exact_72h_status": dict(Counter(mature.values())),
        "prechecks_known": sum(r["x_precheck_positive"] is not None for r in rows),
        "exact_receipts": len(receipts),
        "groups": {
            group: {c: summarize(subset, c) for c in ("intact", comparison)}
            for group, subset in (
                ("all", rows),
                ("pdf_only", [r for r in rows if r["pdf_only"]]),
                (
                    "original_rejections",
                    [r for r in rows if not r["original_verified"]],
                ),
            )
        },
        "method": "Within the named cohort select formal drafts citing a PDF. Freeze the available original context, draft and document bytes. Compare links alone, extracted text and renders of the same selected pages. Select an explicit page fragment first, then up to two pages total by the selected word-overlap method, using the first page when neither exists. The substituted-link control exchanges only PDF links between posts. The optional manually checked quantity controls hold the intact page selections and every citation fixed, changing one documented number.",
        "limits": "Stored learning examples previously passed verification and omit original images. Prospective inputs preserve the ordinary verifier prompt and labeled images including ordinary rejections. Multiple inputs can belong to one post. Sources and searches reflect replay time. A mixed-source draft may still have support after PDF substitution. Verdicts are model outcomes; public reader status applies only to the exact submitted text.",
    }
    record(args.log, event="cited_pdf_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--cohort", choices=("saved", "prospective"), default="saved")
    cli.add_argument(
        "--page-selection",
        choices=("whole_page", "passage"),
        default="whole_page",
        help="Score words across the physical page or emphasize their co-occurrence in nearby lines.",
    )
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--cache", type=Path, default=Path(".run/replays/pdf-documents"))
    cli.add_argument("--host", action="append", required=True)
    cli.add_argument(
        "--quantity-controls",
        type=Path,
        help="Private JSON keyed by draft digest, with original and changed phrases, cited PDF url and verified physical source_page.",
    )
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    run(cli.parse_args())
