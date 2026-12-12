"""Read the WSDM organizer's published standings for one exact team name."""

import csv
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from io import StringIO
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import requests

SOURCE = "https://noteagents.org/data/leaderboard.json"
PAGE = "https://noteagents.org/leaderboard.html"
TEAMS = "https://noteagents.org/data/teams.csv"
ROUND_FILES = "https://ton.twimg.com/birdwatch-public-data/wsdm2027/"


def standings(data, team):
    if type(data.get("demo")) is not bool:
        raise ValueError("Missing organizer preview flag")
    rounds = {}
    for window in data["windows"]:
        rows = window["rows"]
        matches = [row for row in rows if row["name"] == team]
        ranked = [row for row in rows if row.get("status", "ranked") == "ranked"]
        if any(type(row.get(k)) is not int or row[k] < 0 for row in ranked for k in ("crh", "total")):
            raise ValueError("Invalid ranked counts")
        row = matches[0] if len(matches) == 1 else {}
        status = row.get("status", "ranked") if row else None
        position = None
        tie_count = None
        if ranked and not data["demo"]:
            if status == "ranked":
                key = (-row["crh"], row["total"])
                scores = [(-r["crh"], r["total"]) for r in ranked]
                position = 1 + sum(score < key for score in scores)
                tie_count = scores.count(key)
            elif status == "admitted":
                position = 1 + len(ranked)
                tie_count = sum(r.get("status") == "admitted" for r in rows)
        rounds[window["id"]] = {
            "start": window.get("start"), "end": window.get("end"),
            "ranked_teams": len(ranked), "matching_rows": len(matches),
            "row_status": status, "writer_alias": row.get("alias"),
            "displayed_rank": position, "teams_at_rank": tie_count,
            "crh": row.get("crh"), "crnh": row.get("crnh"), "total": row.get("total"),
        }
    return {
        "source": SOURCE, "team_name_lookup": team, "demo": data["demo"],
        "generated_at": data["generatedAt"], "release_date": data.get("dataDate"),
        "data_through": data.get("dataThrough"), "data_through_utc": data.get("dataThroughUtc"),
        "rounds": rounds,
    }


def read_table(text, delimiter, required):
    reader = csv.DictReader(StringIO(text), delimiter=delimiter)
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Unexpected organizer table header")
    return list(reader)


def round_file(round_id, minute):
    # Use the same minute-dependent URL spelling as the organizer's leaderboard page.
    letters = []
    bit = -1
    for letter in round_id + "_leaderboard":
        if letter == "_":
            letters.append(letter)
            continue
        encode = bit < 0 or minute >> bit & 1
        letters.append(f"%{ord(letter):02X}" if encode else letter)
        bit += 1
    url = ROUND_FILES + "".join(letters) + ".tsv"
    try:
        with urlopen(url, timeout=15) as response:
            modified = response.headers.get("Last-Modified")
            rows = read_table(response.read().decode("utf-8-sig"), "\t",
                              {"participant_id", "rank", "alias", "crh_notes", "crnh_notes", "total_notes"})
    except HTTPError as exc:
        if exc.code in (403, 404):
            return [], None, False
        raise requests.HTTPError(f"X round table HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise requests.ConnectionError("Could not read X round table") from exc
    updated = parsedate_to_datetime(modified).astimezone(UTC).isoformat() if modified else None
    return rows, updated, True


def live_standings(teams, files, team):
    matches = [t for t in teams if t["name"].strip() == team]
    member = matches[0] if len(matches) == 1 else None
    def is_qualified(t):
        return t["qualified"].strip().lower() in {"1", "y", "yes", "true"}

    qualified = {t["participant_id"].strip().upper() for t in teams if is_qualified(t)} - {""}
    participant = member["participant_id"].strip().upper() if member else None
    aliases = {r["participant_id"].strip().upper(): r["alias"].strip()
               for rows, _, _ in files.values() for r in rows if r["alias"].strip()}
    rounds = {}
    for round_id, (rows, modified, available) in files.items():
        ranked = {}
        for r in sorted(rows, key=lambda r: int(r["rank"])):
            pid = r["participant_id"].strip().upper()
            if pid in qualified and int(r["total_notes"]) > 0 and pid not in ranked:
                ranked[pid] = (len(ranked) + 1, r)
        rank, row = ranked.get(participant, (None, {}))
        status = "ranked" if row else None
        if status is None and member and round_id == "qualifying":
            status = "qualified" if is_qualified(member) else "unqualified"
        counts = {key: int(row[col]) if row else 0 if status == "qualified" else None
                  for key, col in (("crh", "crh_notes"), ("crnh", "crnh_notes"), ("total", "total_notes"))}
        rounds[round_id] = {
            "start": "2026-12-12" if round_id == "scoring" else None,
            "end": "2027-02-05" if round_id == "scoring" else "2026-12-11",
            "ranked_teams": len(ranked), "matching_rows": int(status is not None),
            "row_status": status, "writer_alias": aliases.get(participant) if participant in qualified else None,
            "displayed_rank": rank, "teams_at_rank": 1 if rank is not None else None,
            "file_available": available, "file_updated_utc": modified, **counts,
        }
    updated = max((stamp for _, stamp, _ in files.values() if stamp), default=None)
    return {"source": PAGE, "team_name_lookup": team, "team_mapping_matches": len(matches),
            "participant_id": participant, "demo": False, "release_date": None,
            "generated_at": None, "file_updated_utc": updated,
            "data_through": None, "data_through_utc": None, "rounds": rounds}


def fetch(team):
    now = datetime.now(UTC)
    response = requests.get(TEAMS, timeout=(5, 15))
    response.raise_for_status()
    teams = read_table(response.content.decode("utf-8-sig"), ",", {"name", "participant_id", "qualified"})
    files = {key: round_file(key, int(now.timestamp()) // 60) for key in ("scoring", "qualifying")}
    return {**live_standings(teams, files, team), "checked_at": now.isoformat(timespec="seconds")}
