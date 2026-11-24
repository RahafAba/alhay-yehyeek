import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tracking_no TEXT UNIQUE,
    status TEXT NOT NULL,              -- draft, submitted
    transcript TEXT NOT NULL,
    summary TEXT,
    summary_en TEXT,
    predicted_category TEXT NOT NULL,
    final_category TEXT,
    corrected INTEGER DEFAULT 0,       -- 1 when the citizen changed the predicted category
    confidence REAL,
    method TEXT,
    lat REAL,
    lng REAL,
    municipality_id TEXT,
    municipality_name TEXT,
    municipality_name_en TEXT,
    audio_path TEXT,
    photo_path TEXT,
    input_type TEXT NOT NULL,          -- voice, text, photo
    lang TEXT DEFAULT 'ar',            -- interface language the citizen used
    created_at TEXT NOT NULL,
    submitted_at TEXT
);
"""

# Kept apart from SCHEMA, which only describes the reports table (see _add_missing_columns)
TEST_SCHEMA = """
CREATE TABLE IF NOT EXISTS testers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    dialect TEXT NOT NULL,
    age_range TEXT NOT NULL,
    lang TEXT NOT NULL,
    consented_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS test_recordings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tester_id INTEGER NOT NULL REFERENCES testers(id),
    scenario_id INTEGER NOT NULL,
    expected_category TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    report_id INTEGER REFERENCES reports(id),
    status TEXT NOT NULL,              -- queued, done, failed
    error TEXT,
    created_at TEXT NOT NULL,
    processed_at TEXT
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.executescript(TEST_SCHEMA)
        self._add_missing_columns()
        # The test queue writes from its own thread; one lock keeps writes from overlapping
        self.lock = threading.Lock()

    def _add_missing_columns(self):
        """Keep a database made by an older version working: add any column the schema now has."""
        have = {r["name"] for r in self.conn.execute("PRAGMA table_info(reports)")}
        for line in SCHEMA.splitlines():
            parts = line.strip().rstrip(",").split()
            if len(parts) >= 2 and parts[0].islower() and parts[0] not in have and parts[0] != "create":
                col_def = line.strip().rstrip(",").split("--")[0].strip().rstrip(",")
                if "PRIMARY KEY" in col_def or "UNIQUE" in col_def:
                    continue
                self.conn.execute(f"ALTER TABLE reports ADD COLUMN {col_def.replace(' NOT NULL', '')}")
        self.conn.commit()

    def insert_draft(self, **fields) -> int:
        with self.lock:
            return self._insert_draft(**fields)

    def _insert_draft(self, **fields) -> int:
        fields.setdefault("status", "draft")
        fields.setdefault("created_at", now())
        cols = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        cur = self.conn.execute(f"INSERT INTO reports ({cols}) VALUES ({marks})", list(fields.values()))
        self.conn.commit()
        return cur.lastrowid

    def get(self, report_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return dict(row) if row else None

    def submit(self, report_id: int, final_category: str, corrected: bool) -> dict:
        # Six digits, no Latin letters. 7919 and 900000 share no factor, so numbers stay unique up to 900000 reports.
        tracking_no = str((report_id * 7919 + 104729) % 900000 + 100000)
        self.conn.execute(
            "UPDATE reports SET status='submitted', final_category=?, corrected=?, tracking_no=?, submitted_at=? "
            "WHERE id=?",
            (final_category, int(corrected), tracking_no, now(), report_id),
        )
        self.conn.commit()
        return self.get(report_id)

    def list_submitted(self, municipality_id: str | None = None, category: str | None = None) -> list[dict]:
        sql = "SELECT * FROM reports WHERE status='submitted'"
        args = []
        if municipality_id:
            sql += " AND municipality_id = ?"
            args.append(municipality_id)
        if category:
            sql += " AND final_category = ?"
            args.append(category)
        sql += " ORDER BY submitted_at DESC, id DESC"
        return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # ---- testing mode

    def add_tester(self, token: str, name: str, dialect: str, age_range: str, lang: str) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO testers (token, name, dialect, age_range, lang, consented_at) VALUES (?, ?, ?, ?, ?, ?)",
                (token, name, dialect, age_range, lang, now()),
            )
            self.conn.commit()
            return cur.lastrowid

    def tester(self, token: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM testers WHERE token = ?", (token,)).fetchone()
        return dict(row) if row else None

    def add_recording(self, tester_id: int, scenario_id: int, expected: str, audio_path: str) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO test_recordings (tester_id, scenario_id, expected_category, audio_path, status, created_at) "
                "VALUES (?, ?, ?, ?, 'queued', ?)",
                (tester_id, scenario_id, expected, audio_path, now()),
            )
            self.conn.commit()
            return cur.lastrowid

    def finish_recording(self, rec_id: int, report_id: int | None, error: str | None = None):
        with self.lock:
            self.conn.execute(
                "UPDATE test_recordings SET report_id = ?, status = ?, error = ?, processed_at = ? WHERE id = ?",
                (report_id, "failed" if error else "done", error, now(), rec_id),
            )
            self.conn.commit()

    def recordings_of(self, tester_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT scenario_id, status FROM test_recordings WHERE tester_id = ? ORDER BY id", (tester_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def recording(self, rec_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM test_recordings WHERE id = ?", (rec_id,)).fetchone()
        return dict(row) if row else None

    def test_results(self) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT r.id, r.scenario_id, r.expected_category, r.status, r.error, r.created_at,
                   t.name, t.dialect, t.age_range, t.lang,
                   p.transcript, p.summary, p.predicted_category, p.confidence, p.method
            FROM test_recordings r
            JOIN testers t ON t.id = r.tester_id
            LEFT JOIN reports p ON p.id = r.report_id
            ORDER BY r.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
