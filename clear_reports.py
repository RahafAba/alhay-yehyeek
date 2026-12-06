"""Delete citizen reports (sent and unsent) with their voice notes and photos.

Recordings from testing mode are kept. A copy of the database is saved to var/backups first.

    python clear_reports.py
"""

import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB = ROOT / "var" / "alhay.db"


def main():
    if not DB.exists():
        print("No database found at", DB)
        return
    backups = ROOT / "var" / "backups"
    backups.mkdir(parents=True, exist_ok=True)
    copy = backups / f"before-clear-{datetime.now().strftime('%Y%m%d-%H%M%S')}.db"
    shutil.copyfile(DB, copy)

    con = sqlite3.connect(DB)
    rows = con.execute("SELECT id, audio_path, photo_path FROM reports WHERE status IN ('draft', 'submitted')").fetchall()
    if not rows:
        print("No citizen reports to delete.")
        return
    answer = input(f"Delete {len(rows)} citizen reports? Testing recordings stay. Type yes: ")
    if answer.strip().lower() != "yes":
        print("Nothing deleted.")
        return
    for _, audio, photo in rows:
        for f in (audio, photo):
            if f:
                Path(f).unlink(missing_ok=True)
    con.execute("DELETE FROM reports WHERE status IN ('draft', 'submitted')")
    con.commit()
    print(f"Deleted {len(rows)} reports. A copy from before is in {copy}")


if __name__ == "__main__":
    main()
