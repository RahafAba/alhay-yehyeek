"""Testing mode: people you invite record the scenarios, and each recording is scored against its known category.

Testers never wait for Whisper. Their recordings go into a queue that one worker thread works through,
so a laptop running Whisper on its CPU handles one voice note at a time however many people record at once.

An evaluation round sends every recording through the pipeline again, so a change to the prompt, the model
or the keywords can be compared with the round before it. Live recordings always go ahead of a round.

Results, the testers' voices and the scenario editor are only served to the laptop itself, never through the tunnel.
"""

import csv
import io
import itertools
import json
import os
import queue
import secrets
import sqlite3
import threading
import time
import uuid
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .db import now
from .sync import Syncer
from .taxonomy import BY_ID, DATA_DIR

DIALECTS = ["نجدي", "حجازي", "جنوبي", "شمالي", "شرقي", "أخرى"]
AGE_RANGES = ["أقل من 25", "25 إلى 44", "45 إلى 59", "60 وفوق"]

LIVE, ROUND = 0, 1  # queue priorities: lower goes first


def is_local(request: Request) -> bool:
    """True only for a browser on this laptop. The tunnel also connects from 127.0.0.1, but it adds its own headers."""
    host = request.client.host if request.client else ""
    forwarded = any(h in request.headers for h in ("cf-connecting-ip", "x-forwarded-for", "cf-ray"))
    return host in {"127.0.0.1", "::1", "localhost", "testclient"} and not forwarded


def require_local(request: Request):
    if not is_local(request):
        raise HTTPException(404, "Not found")


class Scenarios:
    """The situations testers record, kept in data/scenarios.json so changes can be committed with the code."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.items = json.loads(path.read_text(encoding="utf-8"))
        for s in self.items:
            s.setdefault("active", True)

    def get(self, sid: int) -> dict | None:
        return next((s for s in self.items if s["id"] == sid), None)

    def active(self) -> list[dict]:
        return [s for s in self.items if s["active"]]

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)


class TesterBody(BaseModel):
    name: str
    dialect: str
    age_range: str
    lang: str = "ar"
    consent: bool
    consent_training: bool = False
    gender: str | None = None


class ScenarioBody(BaseModel):
    category_id: str
    ar: str
    en: str = ""
    active: bool = True


class RunBody(BaseModel):
    label: str = ""
    retranscribe: bool = False


class ConsentBody(BaseModel):
    consent_training: bool


def _rate(rows: list[dict]) -> dict:
    done = [r for r in rows if r["status"] == "done"]
    correct = sum(1 for r in done if r["predicted_category"] == r["expected_category"])
    return {"count": len(done), "correct": correct, "accuracy": round(correct / len(done), 3) if done else None}


def _group(rows: list[dict], key) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return [{"group": g} | _rate(rs) for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0]))]


def _method(r: dict) -> str:
    m = r.get("method") or ""
    if "failed" in m:
        return "keywords (LLM failed)"
    return m.split(":")[0] if m else ""


def _confusion(rows: list[dict]) -> list[dict]:
    """Which category the pipeline chose when it was wrong, most frequent first."""
    pairs = Counter(
        (r["expected_category"], r["predicted_category"])
        for r in rows if r["status"] == "done" and r["predicted_category"] != r["expected_category"]
    )
    return [
        {"expected": e, "expected_name": BY_ID[e].name, "predicted": p,
         "predicted_name": BY_ID[p].name if p in BY_ID else p, "count": n}
        for (e, p), n in pairs.most_common()
    ]


def _seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def register(app: FastAPI, db, transcriber, classifier, audio_dir: Path, scenarios_path: Path | None = None,
             remote=None):
    scenarios_path = scenarios_path or DATA_DIR / "scenarios.json"
    scenarios = Scenarios(scenarios_path)
    jobs: "queue.PriorityQueue" = queue.PriorityQueue()
    order = itertools.count()
    current: dict = {}
    model = getattr(classifier, "model", "")
    classifier_label = f"{classifier.name}:{model}" if model else classifier.name
    whisper_label = getattr(transcriber, "model_name", type(transcriber).__name__)

    def put(priority: int, kind: str, item_id: int):
        jobs.put((priority, next(order), kind, item_id))

    def lang_of(tester_id: int) -> str:
        return db.row("SELECT lang FROM testers WHERE id = ?", (tester_id,))["lang"]

    def hear(rec: dict) -> str:
        lang = lang_of(rec["tester_id"])
        transcript = transcriber.transcribe(Path(rec["audio_path"]), "ar" if lang == "ar" else None)
        if not transcript:
            raise ValueError("no speech heard")
        return transcript

    def process_live(rec_id: int):
        rec = db.recording(rec_id)
        if not rec or rec["status"] != "queued":
            return
        db.start_recording(rec_id)
        try:
            transcript = hear(rec)
            result = classifier.classify(transcript)
            report_id = db.insert_draft(
                status="test",  # never shown to staff and never confirmable
                transcript=transcript,
                summary=result.summary,
                summary_en=result.summary_en,
                predicted_category=result.category_id,
                confidence=result.confidence,
                method=result.method,
                audio_path=rec["audio_path"],
                input_type="voice",
                lang=lang_of(rec["tester_id"]),
            )
            db.finish_recording(rec_id, report_id)
            ok = "correct" if result.category_id == rec["expected_category"] else "wrong"
            print(f"Test recording {rec_id} (scenario {rec['scenario_id']}): {ok}", flush=True)
        except Exception as exc:
            db.finish_recording(rec_id, None, f"{type(exc).__name__}: {exc}")
            print(f"Test recording {rec_id} failed: {exc}", flush=True)

    def process_round(res_id: int):
        res = db.row(
            "SELECT e.*, r.retranscribe, r.cancelled FROM eval_results e JOIN eval_runs r ON r.id = e.run_id WHERE e.id = ?",
            (res_id,),
        )
        if not res or res["status"] != "queued" or res["cancelled"]:
            return
        db.write("UPDATE eval_results SET started_at = ? WHERE id = ?", (now(), res_id))
        rec = db.recording(res["recording_id"])
        try:
            if not rec or not Path(rec["audio_path"]).exists():
                raise FileNotFoundError("recording deleted")
            first = db.row("SELECT transcript FROM reports WHERE id = ?", (rec["report_id"],)) if rec["report_id"] else None
            transcript = first["transcript"] if first and not res["retranscribe"] else hear(rec)
            result = classifier.classify(transcript)
            db.write(
                "UPDATE eval_results SET status='done', transcript=?, summary=?, predicted_category=?, confidence=?, "
                "method=?, processed_at=? WHERE id=?",
                (transcript, result.summary, result.category_id, result.confidence, result.method, now(), res_id),
            )
        except Exception as exc:
            db.write("UPDATE eval_results SET status='failed', error=?, processed_at=? WHERE id=?",
                     (f"{type(exc).__name__}: {exc}", now(), res_id))
        left = db.row("SELECT COUNT(*) AS n FROM eval_results WHERE run_id = ? AND status = 'queued'", (res["run_id"],))
        if left["n"] == 0:
            db.write("UPDATE eval_runs SET finished_at = ? WHERE id = ? AND finished_at IS NULL", (now(), res["run_id"]))
            print(f"Round {res['run_id']} finished", flush=True)

    def worker():
        while True:
            _, _, kind, item_id = jobs.get()
            current.update(kind=kind, id=item_id, since=time.time())
            try:
                (process_live if kind == "live" else process_round)(item_id)
            finally:
                current.clear()
                jobs.task_done()

    threading.Thread(target=worker, daemon=True, name="test-queue").start()

    backup_dir = audio_dir.parent / "backups"

    def backup() -> Path:
        """Copy the whole database to var/backups and keep the latest 48 copies."""
        backup_dir.mkdir(parents=True, exist_ok=True)
        dest = backup_dir / f"alhay-{datetime.now().strftime('%Y%m%d-%H%M%S')}.db"
        target = sqlite3.connect(dest)
        with db.lock:
            db.conn.backup(target)
        target.close()
        for old in sorted(backup_dir.glob("alhay-*.db"))[:-48]:
            old.unlink(missing_ok=True)
        return dest

    def backup_loop():
        while True:
            try:
                backup()
            except Exception as exc:
                print(f"Backup failed: {exc}", flush=True)
            time.sleep(3600)

    # Recordings made on the always-on page while this laptop was off
    syncer = Syncer(db, remote, audio_dir.parent / "cloud", audio_dir, scenarios_path, lambda rid: put(LIVE, "live", rid)) if remote else None
    app.state.syncer = syncer
    if syncer and not os.getenv("ALHAY_NO_SYNC_LOOP"):
        threading.Thread(target=syncer.loop, daemon=True, name="sync").start()

    def in_background(fn, *args):
        def go():
            try:
                fn(*args)
            except Exception as exc:
                print(f"{fn.__name__} failed: {exc}", flush=True)
        threading.Thread(target=go, daemon=True).start()

    def scenarios_changed():
        if syncer:
            in_background(syncer.push_scenarios)

    if not os.getenv("ALHAY_NO_BACKUP"):
        threading.Thread(target=backup_loop, daemon=True, name="backup").start()
    app.state.backup = backup
    app.state.test_jobs = jobs
    app.state.scenarios = scenarios

    # Anything left queued when the server last stopped
    for r in db.rows("SELECT id FROM test_recordings WHERE status = 'queued' ORDER BY id"):
        put(LIVE, "live", r["id"])
    for r in db.rows(
        "SELECT e.id FROM eval_results e JOIN eval_runs r ON r.id = e.run_id "
        "WHERE e.status = 'queued' AND r.cancelled = 0 ORDER BY e.id"
    ):
        put(ROUND, "round", r["id"])

    # ---- for testers (reachable through the tunnel)

    @app.get("/api/test/options")
    def options():
        return {"dialects": DIALECTS, "age_ranges": AGE_RANGES}

    @app.get("/api/test/scenarios")
    def scenario_list(lang: str = "ar"):
        lang = "en" if lang == "en" else "ar"
        return [{"id": s["id"], "text": s.get(lang) or s["ar"]} for s in scenarios.active()]

    @app.post("/api/test/testers")
    def new_tester(body: TesterBody):
        if not body.consent:
            raise HTTPException(422, "consent required")
        name = body.name.strip()[:60]
        if not name or body.dialect not in DIALECTS or body.age_range not in AGE_RANGES:
            raise HTTPException(422, "missing details")
        token = secrets.token_urlsafe(12)
        db.add_tester(token, name, body.dialect, body.age_range, "en" if body.lang == "en" else "ar", body.consent_training,
                      gender=body.gender if body.gender in ("m", "f") else None)
        return {"token": token}

    @app.get("/api/test/testers/{token}")
    def tester_progress(token: str):
        t = db.tester(token)
        if not t:
            raise HTTPException(404, "unknown tester")
        recs = db.recordings_of(t["id"])
        return {"name": t["name"], "lang": t["lang"], "gender": t.get("gender"), "recorded": sorted({r["scenario_id"] for r in recs})}

    @app.post("/api/test/recordings")
    async def add_recording(token: str = Form(...), scenario_id: int = Form(...), audio: UploadFile = File(...),
                            client_id: str = Form("")):
        t = db.tester(token)
        if not t:
            raise HTTPException(404, "unknown tester")
        client_id = client_id.strip()[:64] or None
        if client_id:
            # The phone resends anything it isn't sure arrived; keep the first copy only
            same = db.row("SELECT id FROM test_recordings WHERE tester_id = ? AND client_id = ?", (t["id"], client_id))
            if same:
                return {"id": same["id"], "queued": jobs.qsize(), "duplicate": True}
        scenario = scenarios.get(scenario_id)
        if not scenario:
            raise HTTPException(422, "unknown scenario")
        data = await audio.read()
        if len(data) < 1000:
            raise HTTPException(422, "empty recording")
        suffix = Path(audio.filename or "note.webm").suffix or ".webm"
        path = audio_dir / f"test_{uuid.uuid4().hex}{suffix}"
        path.write_bytes(data)
        # The category is copied onto the recording, so editing the scenario later never changes how it is scored
        text = scenario.get(t["lang"]) or scenario["ar"]
        rec_id = db.add_recording(t["id"], scenario_id, scenario["category_id"], str(path), text, client_id)
        put(LIVE, "live", rec_id)
        return {"id": rec_id, "queued": jobs.qsize()}

    # ---- for you, on this laptop only

    def queue_status() -> dict:
        live = db.row("SELECT COUNT(*) AS n FROM test_recordings WHERE status = 'queued'")["n"]
        rounds = db.row(
            "SELECT COUNT(*) AS n FROM eval_results e JOIN eval_runs r ON r.id = e.run_id "
            "WHERE e.status = 'queued' AND r.cancelled = 0"
        )["n"]
        recent = db.rows(
            "SELECT started_at, processed_at FROM test_recordings WHERE started_at IS NOT NULL AND processed_at IS NOT NULL "
            "UNION ALL SELECT started_at, processed_at FROM eval_results WHERE started_at IS NOT NULL AND processed_at IS NOT NULL "
            "ORDER BY processed_at DESC LIMIT 20"
        )
        # A laptop that slept mid-transcription leaves a gap of hours; leave those out, and take the median
        times = sorted(s for s in (_seconds(r["started_at"], r["processed_at"]) for r in recent) if s is not None and s < 600)
        avg = round(times[len(times) // 2], 1) if times else None
        busy = {"kind": current.get("kind"), "id": current.get("id"),
                "seconds": round(time.time() - current["since"]) if current.get("since") else None} if current else None
        return {
            "live": live,
            "rounds": rounds,
            "avg_seconds": avg,
            "eta_seconds": round(avg * (live + rounds)) if avg is not None else None,
            "busy": busy,
        }

    def last_backup() -> str | None:
        copies = sorted(backup_dir.glob("alhay-*.db")) if backup_dir.exists() else []
        return datetime.fromtimestamp(copies[-1].stat().st_mtime).isoformat(timespec="seconds") if copies else None

    def tester_summary() -> list[dict]:
        active = len(scenarios.active())
        out = []
        for t in db.rows("SELECT * FROM testers ORDER BY id DESC"):
            recs = db.rows(
                "SELECT r.scenario_id, r.status, r.expected_category, r.created_at, p.predicted_category "
                "FROM test_recordings r LEFT JOIN reports p ON p.id = r.report_id WHERE r.tester_id = ?",
                (t["id"],),
            )
            out.append({
                "id": t["id"], "name": t["name"], "gender": t["gender"], "dialect": t["dialect"], "age_range": t["age_range"], "lang": t["lang"],
                "consent_training": bool(t["consent_training"]), "joined": t["consented_at"],
                "recorded": len({r["scenario_id"] for r in recs}), "of": active,
                "queued": sum(1 for r in recs if r["status"] == "queued"),
                "failed": sum(1 for r in recs if r["status"] == "failed"),
                "last": max((r["created_at"] for r in recs), default=None),
            } | _rate(recs))
        return out

    @app.get("/api/test/results")
    def results(request: Request):
        require_local(request)
        rows = db.test_results()
        for r in rows:
            r.pop("audio_path", None)
            r["expected_name"] = BY_ID[r["expected_category"]].name
            r["predicted_name"] = BY_ID[r["predicted_category"]].name if r["predicted_category"] in BY_ID else None
            if not r["scenario_text"]:
                r["scenario_text"] = (scenarios.get(r["scenario_id"]) or {}).get("ar", "")
            r["correct"] = r["status"] == "done" and r["predicted_category"] == r["expected_category"]
            r["consent_training"] = bool(r["consent_training"])
        return {
            "overall": _rate(rows),
            "queued": sum(1 for r in rows if r["status"] == "queued"),
            "failed": sum(1 for r in rows if r["status"] == "failed"),
            "queue": queue_status(),
            "last_backup": last_backup(),
            "sync": dict(syncer.status) if syncer else None,
            "testers": tester_summary(),
            "confusion": _confusion(rows),
            "by_dialect": _group(rows, lambda r: r["dialect"]),
            "by_age": _group(rows, lambda r: r["age_range"]),
            "by_gender": _group(rows, lambda r: {"m": "رجال", "f": "نساء"}.get(r["gender"], "ما حدد")),
            "by_method": _group([r for r in rows if r["status"] == "done"], _method),
            "by_scenario": _group(rows, lambda r: r["scenario_id"]),
            "rows": rows,
        }

    @app.get("/api/test/results.csv")
    def results_csv(request: Request):
        require_local(request)
        out = io.StringIO()
        cols = ["id", "created_at", "name", "gender", "dialect", "age_range", "lang", "consent_training", "scenario_id",
                "scenario_text", "expected_category", "predicted_category", "correct", "confidence", "method",
                "transcript", "summary", "status", "error"]
        w = csv.DictWriter(out, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in db.test_results():
            r["correct"] = r["status"] == "done" and r["predicted_category"] == r["expected_category"]
            w.writerow(r)
        # BOM so Excel opens the Arabic text correctly
        return Response("﻿" + out.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=alhay_test_results.csv"})

    @app.get("/api/test/recordings/{rec_id}/audio")
    def recording_audio(rec_id: int, request: Request):
        require_local(request)
        rec = db.recording(rec_id)
        if not rec or not Path(rec["audio_path"]).exists():
            raise HTTPException(404, "Not found")
        return FileResponse(rec["audio_path"], media_type="audio/webm")

    @app.post("/api/test/admin/sync")
    def sync_now(request: Request):
        require_local(request)
        if not syncer:
            raise HTTPException(409, "no dataset set")
        return {"imported": syncer.run(), "status": syncer.status}

    @app.post("/api/test/admin/backup")
    def backup_now(request: Request):
        require_local(request)
        return {"file": backup().name}

    # ---- testers: consent and removal

    @app.put("/api/test/admin/testers/{tester_id}/consent")
    def set_training_consent(tester_id: int, body: ConsentBody, request: Request):
        require_local(request)
        if not db.row("SELECT id FROM testers WHERE id = ?", (tester_id,)):
            raise HTTPException(404, "Not found")
        db.write("UPDATE testers SET consent_training = ? WHERE id = ?", (int(body.consent_training), tester_id))
        return {"ok": True}

    @app.delete("/api/test/admin/testers/{tester_id}")
    def delete_tester(tester_id: int, request: Request):
        """For anyone who asks for their recordings to be removed: deletes the audio files and every result from them."""
        require_local(request)
        tester = db.row("SELECT token FROM testers WHERE id = ?", (tester_id,))
        if not tester:
            raise HTTPException(404, "Not found")
        recs = db.rows("SELECT id, audio_path, report_id, client_id FROM test_recordings WHERE tester_id = ?", (tester_id,))
        db.write("INSERT OR REPLACE INTO deleted_testers (token, deleted_at) VALUES (?, ?)", (tester["token"], now()))
        if syncer:
            in_background(syncer.forget, tester["token"], [r["client_id"] for r in recs if r["client_id"]])
        for r in recs:
            Path(r["audio_path"]).unlink(missing_ok=True)
            db.write("DELETE FROM eval_results WHERE recording_id = ?", (r["id"],))
            if r["report_id"]:
                db.write("DELETE FROM reports WHERE id = ? AND status = 'test'", (r["report_id"],))
        db.write("DELETE FROM test_recordings WHERE tester_id = ?", (tester_id,))
        db.write("DELETE FROM testers WHERE id = ?", (tester_id,))
        return {"deleted": len(recs)}

    @app.get("/api/test/admin/training.zip")
    def training_export(request: Request):
        """Recordings from people who agreed to training only, without names."""
        require_local(request)
        rows = db.rows(
            "SELECT r.id, r.tester_id, r.scenario_id, r.expected_category, r.audio_path, t.dialect, t.age_range, t.lang, t.gender, "
            "p.transcript FROM test_recordings r JOIN testers t ON t.id = r.tester_id "
            "LEFT JOIN reports p ON p.id = r.report_id WHERE t.consent_training = 1 ORDER BY r.id"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            out = io.StringIO()
            cols = ["file", "speaker", "gender", "dialect", "age_range", "lang", "scenario_id", "category", "whisper_transcript"]
            w = csv.writer(out)
            w.writerow(cols)
            for r in rows:
                src = Path(r["audio_path"])
                if not src.exists():
                    continue
                name = f"audio/{r['id']}{src.suffix}"
                z.write(src, name)
                w.writerow([name, r["tester_id"], r["gender"] or "", r["dialect"], r["age_range"], r["lang"], r["scenario_id"],
                            r["expected_category"], r["transcript"] or ""])
            z.writestr("manifest.csv", "﻿" + out.getvalue())
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": "attachment; filename=alhay_training_recordings.zip"})

    # ---- evaluation rounds

    def outcomes(source: str) -> dict[int, dict]:
        """Result per recording, either from when it was first recorded ("live") or from a round."""
        if source == "live":
            rows = db.rows(
                "SELECT r.id AS recording_id, r.status, r.expected_category, p.predicted_category, p.transcript, p.confidence "
                "FROM test_recordings r LEFT JOIN reports p ON p.id = r.report_id"
            )
        else:
            rows = db.rows(
                "SELECT e.recording_id, e.status, r.expected_category, e.predicted_category, e.transcript, e.confidence "
                "FROM eval_results e JOIN test_recordings r ON r.id = e.recording_id WHERE e.run_id = ?",
                (int(source),),
            )
        return {r["recording_id"]: r for r in rows}

    def changes(a: dict[int, dict], b: dict[int, dict]) -> dict:
        both = [i for i in b if i in a and a[i]["status"] == "done" and b[i]["status"] == "done"]
        right = lambda r: r["predicted_category"] == r["expected_category"]
        return {
            "compared": len(both),
            "fixed": sum(1 for i in both if not right(a[i]) and right(b[i])),
            "broken": sum(1 for i in both if right(a[i]) and not right(b[i])),
        }

    def describe_run(run: dict, previous: str) -> dict:
        res = list(outcomes(str(run["id"])).values())
        info = dict(run) | _rate(res)
        info["retranscribe"] = bool(run["retranscribe"])
        info["cancelled"] = bool(run["cancelled"])
        info["queued"] = sum(1 for r in res if r["status"] == "queued")
        info["failed"] = sum(1 for r in res if r["status"] == "failed")
        info["vs_previous"] = changes(outcomes(previous), outcomes(str(run["id"])))
        info["previous"] = previous
        dialect_of = {r["id"]: r["dialect"] for r in db.rows(
            "SELECT r.id, t.dialect FROM test_recordings r JOIN testers t ON t.id = r.tester_id")}
        info["by_dialect"] = _group(res, lambda r: dialect_of.get(r["recording_id"], ""))
        return info

    @app.get("/api/test/runs")
    def runs(request: Request):
        require_local(request)
        live_rows = list(outcomes("live").values())
        out = [{"id": "live", "label": "أول ما سجّلوا", "total": len(live_rows)} | _rate(live_rows)]
        previous = "live"
        for run in db.rows("SELECT * FROM eval_runs ORDER BY id"):
            out.append(describe_run(run, previous))
            previous = str(run["id"])
        return {"runs": out, "classifier": classifier_label, "whisper": whisper_label}

    @app.post("/api/test/runs")
    def new_run(body: RunBody, request: Request):
        require_local(request)
        recs = db.rows("SELECT id FROM test_recordings WHERE status IN ('done', 'failed') ORDER BY id")
        if not recs:
            raise HTTPException(422, "no recordings yet")
        n = db.row("SELECT COUNT(*) AS n FROM eval_runs")["n"]
        label = body.label.strip()[:80] or f"الجولة {n + 1}"
        run_id = db.write(
            "INSERT INTO eval_runs (label, retranscribe, classifier, whisper, total, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (label, int(body.retranscribe), classifier_label, whisper_label if body.retranscribe else None, len(recs), now()),
        )
        for r in recs:
            res_id = db.write("INSERT INTO eval_results (run_id, recording_id, status) VALUES (?, ?, 'queued')", (run_id, r["id"]))
            put(ROUND, "round", res_id)
        return {"id": run_id, "total": len(recs)}

    @app.post("/api/test/runs/{run_id}/stop")
    def stop_run(run_id: int, request: Request):
        require_local(request)
        db.write("UPDATE eval_runs SET cancelled = 1, finished_at = COALESCE(finished_at, ?) WHERE id = ?", (now(), run_id))
        db.write("UPDATE eval_results SET status = 'cancelled' WHERE run_id = ? AND status = 'queued'", (run_id,))
        return {"ok": True}

    @app.get("/api/test/compare")
    def compare(a: str, b: str, request: Request):
        """Every recording whose result differs between two rounds ("live" is the first pass)."""
        require_local(request)
        first, second = outcomes(a), outcomes(b)
        info = {r["id"]: r for r in db.test_results()}
        rows = []
        for rid, rb in second.items():
            ra = first.get(rid)
            if not ra or ra["status"] != "done" or rb["status"] != "done":
                continue
            if ra["predicted_category"] == rb["predicted_category"] and ra["transcript"] == rb["transcript"]:
                continue
            base = info.get(rid, {})
            rows.append({
                "id": rid, "name": base.get("name"), "dialect": base.get("dialect"),
                "scenario_id": base.get("scenario_id"), "expected_name": BY_ID[rb["expected_category"]].name,
                "a_name": BY_ID[ra["predicted_category"]].name if ra["predicted_category"] in BY_ID else None,
                "b_name": BY_ID[rb["predicted_category"]].name if rb["predicted_category"] in BY_ID else None,
                "a_right": ra["predicted_category"] == ra["expected_category"],
                "b_right": rb["predicted_category"] == rb["expected_category"],
                "a_transcript": ra["transcript"], "b_transcript": rb["transcript"],
            })
        rows.sort(key=lambda r: (r["a_right"] == r["b_right"], r["b_right"]))
        return {"summary": changes(first, second), "rows": rows,
                "confusion_a": _confusion(list(first.values())), "confusion_b": _confusion(list(second.values()))}

    # ---- scenario editor

    def counts() -> Counter:
        return Counter(r["scenario_id"] for r in db.rows("SELECT scenario_id FROM test_recordings"))

    def checked(body: ScenarioBody) -> dict:
        if body.category_id not in BY_ID:
            raise HTTPException(422, "unknown category")
        ar = body.ar.strip()
        if not ar:
            raise HTTPException(422, "the Arabic sentence is required")
        return {"category_id": body.category_id, "ar": ar[:300], "en": body.en.strip()[:300], "active": body.active}

    @app.get("/api/test/admin/scenarios")
    def admin_scenarios(request: Request):
        require_local(request)
        n = counts()
        return {
            "scenarios": [s | {"recordings": n.get(s["id"], 0)} for s in scenarios.items],
            "categories": [{"id": c, "name": BY_ID[c].name} for c in BY_ID],
        }

    @app.post("/api/test/admin/scenarios")
    def add_scenario(body: ScenarioBody, request: Request):
        require_local(request)
        fields = checked(body)
        with scenarios.lock:
            sid = max((s["id"] for s in scenarios.items), default=0) + 1
            scenarios.items.append({"id": sid} | fields)
            scenarios.save()
        scenarios_changed()
        return {"id": sid}

    @app.put("/api/test/admin/scenarios/{sid}")
    def edit_scenario(sid: int, body: ScenarioBody, request: Request):
        require_local(request)
        fields = checked(body)
        with scenarios.lock:
            s = scenarios.get(sid)
            if not s:
                raise HTTPException(404, "Not found")
            s.update(fields)
            scenarios.save()
        scenarios_changed()
        return {"ok": True}

    @app.delete("/api/test/admin/scenarios/{sid}")
    def delete_scenario(sid: int, request: Request):
        require_local(request)
        if counts().get(sid):
            raise HTTPException(409, "this scenario has recordings; hide it instead")
        with scenarios.lock:
            if not scenarios.get(sid):
                raise HTTPException(404, "Not found")
            scenarios.items = [s for s in scenarios.items if s["id"] != sid]
            scenarios.save()
        scenarios_changed()
        return {"ok": True}
