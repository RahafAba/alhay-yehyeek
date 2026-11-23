import sqlite3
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


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._add_missing_columns()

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
