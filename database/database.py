"""SQLite storage. One short-lived connection per call keeps it safe with Flask threads."""
import json, os, sqlite3, datetime
import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    original_filename TEXT,
    stored_filename TEXT,
    status TEXT NOT NULL DEFAULT 'queued',      -- queued | processing | completed | failed
    stage TEXT DEFAULT '',
    progress INTEGER DEFAULT 0,
    error_message TEXT,
    options_json TEXT,
    movement_category TEXT,
    detected_movement TEXT,
    performance_result TEXT,
    reaction_time_ms INTEGER,
    reaction_time_source TEXT,
    result_json TEXT
);
"""


def _conn():
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    c = sqlite3.connect(config.DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with _conn() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)


def create_analysis(original_filename, stored_filename, options):
    with _conn() as c:
        cur = c.execute("INSERT INTO analyses (created_at, original_filename, stored_filename, status, options_json) VALUES (?,?,?,?,?)",
                        (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), original_filename, stored_filename, "queued", json.dumps(options)))
        return cur.lastrowid


def update(analysis_id, **fields):
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    with _conn() as c:
        c.execute(f"UPDATE analyses SET {cols} WHERE id=?", (*fields.values(), analysis_id))


def get(analysis_id):
    with _conn() as c:
        row = c.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    return dict(row) if row else None


def list_all(limit=200):
    with _conn() as c:
        rows = c.execute("SELECT id, created_at, original_filename, status, movement_category, detected_movement, "
                         "performance_result, reaction_time_ms, reaction_time_source, error_message FROM analyses "
                         "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def delete(analysis_id):
    with _conn() as c:
        row = c.execute("SELECT stored_filename FROM analyses WHERE id=?", (analysis_id,)).fetchone()
        c.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))
    return row["stored_filename"] if row else None


def mark_stale_as_failed():
    """If the server was stopped mid-analysis, those rows would stay 'processing' forever."""
    with _conn() as c:
        c.execute("UPDATE analyses SET status='failed', error_message='The server was restarted during processing. Please upload the video again.' "
                  "WHERE status IN ('queued','processing')")
