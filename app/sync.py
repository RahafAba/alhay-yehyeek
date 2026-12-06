"""Brings recordings made while the laptop was off into the local database, and sends situation edits back out."""

import hashlib
import json
import shutil
import threading
import time
from pathlib import Path

from .db import now


class Syncer:
    def __init__(self, db, remote, cache_dir: Path, audio_dir: Path, scenarios_path: Path, enqueue):
        self.db, self.remote = db, remote
        self.cache, self.audio_dir, self.scenarios_path = cache_dir, audio_dir, scenarios_path
        self.enqueue = enqueue
        self.lock = threading.Lock()
        self.status = {"remote": remote.label, "last": None, "error": None, "imported": 0, "running": False}
        self.cache.mkdir(parents=True, exist_ok=True)

    def run(self) -> int:
        """Pull, import anything new, push situations if they changed. Returns how many recordings were imported."""
        if not self.lock.acquire(blocking=False):
            return 0
        self.status["running"] = True
        try:
            self.push_scenarios()
            self.remote.pull(self.cache, ["testers/*.json", "recordings/*"])
            n = self.import_new()
            self.status.update(last=now(), error=None, imported=self.status["imported"] + n)
            if n:
                print(f"Pulled {n} new recordings from {self.remote.label}", flush=True)
            return n
        except Exception as exc:
            self.status.update(last=now(), error=f"{type(exc).__name__}: {exc}")
            print(f"Sync failed: {exc}", flush=True)
            return 0
        finally:
            self.status["running"] = False
            self.lock.release()

    def import_new(self) -> int:
        deleted = {r["token"] for r in self.db.rows("SELECT token FROM deleted_testers")}
        for p in sorted((self.cache / "testers").glob("*.json")):
            t = json.loads(p.read_text(encoding="utf-8"))
            if t["token"] in deleted or self.db.tester(t["token"]):
                continue
            self.db.add_tester(t["token"], t["name"], t["dialect"], t["age_range"], t["lang"],
                               bool(t.get("consent_training")), consented_at=t["consented_at"], gender=t.get("gender"))
        n = 0
        for p in sorted((self.cache / "recordings").glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec["token"] in deleted:
                continue
            src = self.cache / rec["audio"]
            tester = self.db.tester(rec["token"])
            if not tester or not src.exists():
                continue  # the audio or the tester file has not arrived yet; next time
            if self.db.row("SELECT id FROM test_recordings WHERE client_id = ?", (rec["client_id"],)):
                continue
            dest = self.audio_dir / f"cloud_{rec['client_id']}{src.suffix}"
            shutil.copyfile(src, dest)
            rec_id = self.db.add_recording(tester["id"], rec["scenario_id"], rec["category_id"], str(dest),
                                           rec.get("scenario_text", ""), rec["client_id"], created_at=rec["created_at"])
            self.enqueue(rec_id)
            n += 1
        return n

    def push_scenarios(self):
        data = self.scenarios_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        mark = self.cache / ".scenarios_pushed"
        if mark.exists() and mark.read_text() == digest:
            return
        self.remote.push({"scenarios.json": self.scenarios_path}, "Update situations")
        mark.write_text(digest)

    def forget(self, token: str, client_ids: list[str]):
        """Remove a tester everywhere: the dataset and the local copy of it."""
        paths = [f"testers/{token}.json"]
        for cid in client_ids:
            paths.append(f"recordings/{cid}.json")
            paths += [p.relative_to(self.cache).as_posix() for p in (self.cache / "recordings").glob(f"{cid}.*")]
        paths = list(dict.fromkeys(paths))
        for rel in paths:
            (self.cache / rel).unlink(missing_ok=True)
        self.remote.delete(paths, "Remove a tester's recordings")

    def loop(self, every: int = 300):
        while True:
            self.run()
            time.sleep(every)
