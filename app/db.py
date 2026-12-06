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
    submitted_at TEXT,
    stage TEXT DEFAULT 'received',     -- received, field, resolved: set by the municipality, shown to the citizen
    stage_at TEXT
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
    consented_at TEXT NOT NULL,
    consent_training INTEGER DEFAULT 0, -- 1 when they also agreed to their voice training a dialect speech model
    gender TEXT                        -- m or f, from how they asked to be addressed
);
CREATE TABLE IF NOT EXISTS test_recordings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tester_id INTEGER NOT NULL REFERENCES testers(id),
    scenario_id INTEGER NOT NULL,
    scenario_text TEXT,                -- the sentence the tester saw, kept in case the scenario is edited later
    client_id TEXT,                    -- made by the phone, so a recording sent twice is only kept once
    expected_category TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    report_id INTEGER REFERENCES reports(id),
    status TEXT NOT NULL,              -- queued, done, failed
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    processed_at TEXT
);
CREATE TABLE IF NOT EXISTS deleted_testers (
    token TEXT PRIMARY KEY,            -- removed at their request; never imported again from the dataset
    deleted_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    retranscribe INTEGER NOT NULL,     -- 1: Whisper hears every recording again; 0: reuse the first transcript
    classifier TEXT,
    whisper TEXT,
    total INTEGER NOT NULL,
    cancelled INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS eval_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES eval_runs(id),
    recording_id INTEGER NOT NULL REFERENCES test_recordings(id),
    status TEXT NOT NULL,              -- queued, done, failed, cancelled
    transcript TEXT,
    summary TEXT,
    predicted_category TEXT,
    confidence REAL,
    method TEXT,
    error TEXT,
    started_at TEXT,
    processed_at TEXT,
    UNIQUE (run_id, recording_id)
);
"""

# Columns added to the testing tables after the first version, for databases made before them
TEST_COLUMNS = {
    "testers": {"consent_training": "INTEGER DEFAULT 0", "gender": "TEXT"},
    "test_recordings": {"scenario_text": "TEXT", "client_id": "TEXT", "started_at": "TEXT"},
}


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
        for table, cols in TEST_COLUMNS.items():
            have = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for col, kind in cols.items():
                if col not in have:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
        self.conn.commit()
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

    def write(self, sql: str, args=()) -> int:
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur.lastrowid

    def rows(self, sql: str, args=()) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def row(self, sql: str, args=()) -> dict | None:
        r = self.conn.execute(sql, args).fetchone()
        return dict(r) if r else None

    def add_tester(self, token: str, name: str, dialect: str, age_range: str, lang: str, training: bool = False,
                   consented_at: str | None = None, gender: str | None = None) -> int:
        return self.write(
            "INSERT INTO testers (token, name, dialect, age_range, lang, consented_at, consent_training, gender) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (token, name, dialect, age_range, lang, consented_at or now(), int(training), gender),
        )

    def tester(self, token: str) -> dict | None:
        return self.row("SELECT * FROM testers WHERE token = ?", (token,))

    def add_recording(self, tester_id: int, scenario_id: int, expected: str, audio_path: str, scenario_text: str = "",
                      client_id: str | None = None, created_at: str | None = None) -> int:
        return self.write(
            "INSERT INTO test_recordings (tester_id, scenario_id, scenario_text, client_id, expected_category, audio_path, "
            "status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)",
            (tester_id, scenario_id, scenario_text, client_id, expected, audio_path, created_at or now()),
        )

    def start_recording(self, rec_id: int):
        self.write("UPDATE test_recordings SET started_at = ? WHERE id = ?", (now(), rec_id))

    def finish_recording(self, rec_id: int, report_id: int | None, error: str | None = None):
        self.write(
            "UPDATE test_recordings SET report_id = ?, status = ?, error = ?, processed_at = ? WHERE id = ?",
            (report_id, "failed" if error else "done", error, now(), rec_id),
        )

    def recordings_of(self, tester_id: int) -> list[dict]:
        return self.rows("SELECT scenario_id, status FROM test_recordings WHERE tester_id = ? ORDER BY id", (tester_id,))

    def recording(self, rec_id: int) -> dict | None:
        return self.row("SELECT * FROM test_recordings WHERE id = ?", (rec_id,))

    def test_results(self) -> list[dict]:
        return self.rows(
            """
            SELECT r.id, r.tester_id, r.scenario_id, r.scenario_text, r.expected_category, r.status, r.error,
                   r.created_at, r.audio_path,
                   t.name, t.dialect, t.age_range, t.lang, t.consent_training, t.gender,
                   p.transcript, p.summary, p.predicted_category, p.confidence, p.method
            FROM test_recordings r
            JOIN testers t ON t.id = r.tester_id
            LEFT JOIN reports p ON p.id = r.report_id
            ORDER BY r.id DESC
            """
        )
