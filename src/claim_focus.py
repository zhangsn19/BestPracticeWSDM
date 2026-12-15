"""Spot concrete premises embedded in reactions. These are search tasks, never verdicts."""

import re

_GROUP = re.compile(r"\b(team|squad|lineup|roster|club|equipo|plantilla|selección|conjunto)\b")
_COUNT_TITLE = re.compile(
    r"\b(?:\d{1,2}|two|three|four|five|dos|tres|cuatro|cinco)\s+(?:former |ex[ -]?)?"
    r"(?:challengers?|masters?|grandmasters?|champions?|campeon(?:es|as)?|medallists?|"
    r"medalists?|medallistas?|all[- ]stars?|top[- ]?\d+)\b"
)
_LIST = re.compile(r"(?m)^[ \t]*(?:[•●▪-]|\d{1,2}[.)])[ \t]*\S")
_ACCESS = re.compile(r"\b(gets?|receive[sd]?|entitled|qualif\w+|eligible|claimants?|reciben|obtienen|derecho)\b")
_BENEFIT = re.compile(r"\b(free|discount\w*|benefits?|subsid\w+|payments?|gr[aá]tis|descuentos?|ayudas?)\b")
_LANGUAGE = re.compile(r"\b(words?|palabras?|terms?|términos?|traduc\w*|translat\w*|equivalen\w*)\b")
_ABSENCE = re.compile(
    r"\b(?:(?:no|without)\s+(?:\w+ ){0,2}(?:word|term|translation|equivalent)\s+(?:for|of|in)\b|"
    r"(?:ningun[oa]?|nada)\s+para\b|no (?:existe|tenemos|hay|tiene)\b|(?:cannot|can't) translate\b)"
)

_MATCH = re.compile(r"\b(?:against|versus|vs|beat|lost|defeated|won|contra|venció|derrotó|ganó|perdió)\b", re.IGNORECASE)
_ENTITY = re.compile(r"\b(?:[A-ZÁÉÍÓÚÑ]{2,}|[A-ZÁÉÍÓÚÑ]\w+\s+[A-ZÁÉÍÓÚÑ]\w+)\b|@\w{2,}")
_GROUP_RULE = re.compile(
    r"\b(?:people (?:on|receiving)|recipients of|claimants of|beneficiarios de|quienes reciben)\s+\w+"
    r"|\b\w+\s+(?:recipients|claimants|beneficiaries)\b", re.IGNORECASE
)
_TERM = re.compile(r"""["'“‘«]([\w-]+(?: [\w-]+){0,3})["'”’»]""")
_LANG_SCOPE = re.compile(
    r"\b(?:english|spanish|french|german|italian|portuguese|japanese|chinese|inglés|español|francés|"
    r"alemán|italiano|portugués|japonés|chino|idioma|language)\b", re.IGNORECASE
)

# Research priority only. A topic match by itself cannot reach this threshold.
HIGH_PRIORITY = 85

TASKS = {
    "roster": (
        "Isolate the headcount and competitive status from the taunt. Identify the event from the "
        "participants and date. Compare its official roster entry by entry. Keep listed status distinct "
        "from career peak, and abstain if the team, date or intended meaning is ambiguous."
    ),
    "eligibility": (
        "Separate the fairness opinion from the list. Extract one unqualified named entitlement with "
        "a clear independent qualifying rule, rather than a hedged discount. Read the heading and item "
        "together. A mostly accurate list can still imply a material entitlement. Check the administering authority's exact "
        "eligibility rule. Does belonging to this group alone confer it? Identify the additional condition "
        "without implying the groups cannot overlap. Do not generalize one exception to the full list."
    ),
    "language": (
        "Test the asserted absence separately from jokes or rhetorical numbers. Look up the exact sense "
        "in an authoritative bilingual dictionary. Distinguish a single word from a phrase. Give a "
        "documented equivalent if it answers the claim. Dictionary headwords cannot bound language size."
    ),
}


def detect(text):
    text = re.sub(r"https?://\S+", "", text[:4000], flags=re.IGNORECASE).casefold()
    if _GROUP.search(text) and _COUNT_TITLE.search(text):
        return "roster"
    if _ACCESS.search(text) and _BENEFIT.search(text) and len(_LIST.findall(text)) >= 2:
        return "eligibility"
    if _LANGUAGE.search(text) and _ABSENCE.search(text):
        return "language"
    return None


def task(text):
    return TASKS.get(detect(text), "")


def precheck(text, age_seconds, *, complete):
    """Score the cost-effectiveness of checking a concrete premise, never its truth or X verdict."""
    kind = detect(text)
    if not kind or not complete or not 0 <= age_seconds < 86400:
        return None
    clean = re.sub(r"https?://\S+", "", text[:4000], flags=re.IGNORECASE)
    if kind == "roster":
        target = _ENTITY.search(clean)
        scope = _MATCH.search(clean)
    elif kind == "eligibility":
        heading = clean[:_LIST.search(clean).start()]
        target = _GROUP_RULE.search(heading)
        scope = any(_ENTITY.search(line) or re.search(r"\d+\s*%|[$£€]\d", line)
                    for line in list_checks(clean).values())
    else:
        target = _TERM.search(clean)
        scope = _LANG_SCOPE.search(clean)
    # The first 25 points require a supported search task; complete context contributes 15.
    freshness = 15 * (1 - age_seconds / 86400)
    score = round(25 + 15 + 25 * bool(target) + 20 * bool(scope) + freshness, 2)
    return {"kind": kind, "score": score, "target": bool(target), "scope": bool(scope),
            "freshness": round(freshness, 2)}


def list_checks(text):
    """Bound the per-item research cost. The full text is still used to judge the claim."""
    if detect(text) != "eligibility":
        return {}
    items = [line.strip()[:220] for line in text[:4000].splitlines() if _LIST.match(line)]
    return {f"item_{i}": line for i, line in enumerate(items[:3], 1)}


def writing_rule(text):
    return {
        "eligibility": "Name one specific benefit and the qualifying rule. Lead with who actually qualifies "
                       "or which allowance pays for it. State the distinction from the group in the post only "
                       "if the eligibility record supports it. Avoid broad denials and lists of exceptions.",
        "roster": "Name the event and state exactly what its roster lists. Avoid conclusions about career ranks "
                  "or the players' ability.",
        "language": "Give the documented word in the intended sense, with attribution. Leave unrelated estimates "
                    "of vocabulary size out of a correction about a translation.",
    }.get(detect(text), "")


def reserve(ordered, limit, slots, get_post):
    """Cover distinct checks within the existing budget, retaining order among candidates."""
    if len(ordered) <= limit:
        return ordered
    covered = set()
    indexes = set()
    for i, row in enumerate(ordered):
        kind = detect(get_post(row).post.text)
        if kind and kind not in covered:
            indexes.add(i)
            covered.add(kind)
            if len(covered) == min(slots, limit):
                break
    for i in range(limit):
        if len(indexes) == limit:
            break
        indexes.add(i)
    return [ordered[i] for i in sorted(indexes)]
