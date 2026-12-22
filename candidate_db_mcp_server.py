"""Candidate database MCP server (bonus): remembers past screenings in SQLite.

Tools      save_screening, get_candidate_history
Resources  screenings://recent
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

DB_PATH = Path(os.environ.get("CANDIDATE_DB_PATH") or Path(__file__).resolve().parent / "screenings.db")

mcp = FastMCP("candidate_db", log_level="WARNING")


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS screenings (
        id INTEGER PRIMARY KEY,
        screened_at TEXT NOT NULL,
        job_title TEXT NOT NULL,
        candidate_name TEXT NOT NULL,
        match_score INTEGER NOT NULL,
        recommendation TEXT NOT NULL
    )""")
    return db


@mcp.tool()
def save_screening(job_title: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Save one screening round.

    Args:
        job_title: The role the candidates were screened for.
        candidates: Objects with candidate_name, match_score and recommendation.
    """
    now = datetime.now().isoformat(timespec="seconds")
    try:
        rows = [(now, job_title, c["candidate_name"], int(c["match_score"]), c["recommendation"])
                for c in candidates]
    except (KeyError, TypeError, ValueError) as e:
        raise ToolError(f"Each candidate needs candidate_name, match_score and recommendation ({e!r})") from e
    with closing(connect()) as db, db:
        db.executemany(
            "INSERT INTO screenings (screened_at, job_title, candidate_name, match_score, recommendation) "
            "VALUES (?, ?, ?, ?, ?)", rows)
    return {"success": True, "saved": len(rows)}


@mcp.tool()
def get_candidate_history(candidate_names: list[str]) -> dict[str, Any]:
    """Return earlier screenings for each named candidate, newest first."""
    history = {}
    with closing(connect()) as db:
        for name in candidate_names:
            rows = db.execute(
                "SELECT screened_at, job_title, match_score, recommendation FROM screenings "
                "WHERE candidate_name = ? ORDER BY id DESC LIMIT 10", (name,))
            history[name] = [dict(r) for r in rows]
    return {"success": True, "history": history}


@mcp.resource("screenings://recent", mime_type="application/json")
def recent_screenings() -> str:
    """The 50 most recent screening results, as JSON."""
    with closing(connect()) as db:
        return json.dumps([dict(r) for r in db.execute("SELECT * FROM screenings ORDER BY id DESC LIMIT 50")])


if __name__ == "__main__":
    mcp.run(transport="stdio")
