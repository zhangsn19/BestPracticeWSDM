"""Read the WSDM organizer's published standings for one exact team name."""

from datetime import UTC, datetime

import requests

SOURCE = "https://noteagents.org/data/leaderboard.json"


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


def fetch(team):
    response = requests.get(SOURCE, timeout=(5, 15))
    response.raise_for_status()
    return {**standings(response.json(), team), "checked_at": datetime.now(UTC).isoformat(timespec="seconds")}
