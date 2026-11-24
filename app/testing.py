"""Testing mode: people you invite record the scenarios, and each recording is scored against its known category.

Testers never wait for Whisper. Their recordings go into a queue that one worker thread works through,
so a laptop running Whisper on its CPU handles one voice note at a time however many people record at once.

Results and the testers' voices are only served to the laptop itself, never through the tunnel.
"""

import csv
import io
import json
import queue
import secrets
import threading
import uuid
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .taxonomy import BY_ID, DATA_DIR

SCENARIOS = json.loads((DATA_DIR / "scenarios.json").read_text(encoding="utf-8"))
SCENARIO_BY_ID = {s["id"]: s for s in SCENARIOS}

DIALECTS = ["نجدي", "حجازي", "جنوبي", "شمالي", "شرقي", "أخرى"]
AGE_RANGES = ["أقل من 25", "25 إلى 44", "45 إلى 59", "60 وفوق"]


def is_local(request: Request) -> bool:
    """True only for a browser on this laptop. The tunnel also connects from 127.0.0.1, but it adds its own headers."""
    host = request.client.host if request.client else ""
    forwarded = any(h in request.headers for h in ("cf-connecting-ip", "x-forwarded-for", "cf-ray"))
    return host in {"127.0.0.1", "::1", "localhost", "testclient"} and not forwarded


def require_local(request: Request):
    if not is_local(request):
        raise HTTPException(404, "Not found")


class TesterBody(BaseModel):
    name: str
    dialect: str
    age_range: str
    lang: str = "ar"
    consent: bool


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


def register(app: FastAPI, db, transcriber, classifier, audio_dir: Path):
    jobs: "queue.Queue[int]" = queue.Queue()

    def process(rec_id: int):
        rec = db.recording(rec_id)
        tester = db.conn.execute("SELECT * FROM testers WHERE id = ?", (rec["tester_id"],)).fetchone()
        lang = tester["lang"]
        try:
            transcript = transcriber.transcribe(Path(rec["audio_path"]), "ar" if lang == "ar" else None)
            if not transcript:
                raise ValueError("no speech heard")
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
                lang=lang,
            )
            db.finish_recording(rec_id, report_id)
            ok = "correct" if result.category_id == rec["expected_category"] else "wrong"
            print(f"Test recording {rec_id} (scenario {rec['scenario_id']}): {ok}", flush=True)
        except Exception as exc:
            db.finish_recording(rec_id, None, f"{type(exc).__name__}: {exc}")
            print(f"Test recording {rec_id} failed: {exc}", flush=True)

    def worker():
        while True:
            rec_id = jobs.get()
            try:
                process(rec_id)
            finally:
                jobs.task_done()

    threading.Thread(target=worker, daemon=True, name="test-queue").start()
    app.state.test_jobs = jobs

    # Anything left queued when the server last stopped
    for row in db.conn.execute("SELECT id FROM test_recordings WHERE status = 'queued' ORDER BY id").fetchall():
        jobs.put(row["id"])

    # ---- for testers (reachable through the tunnel)

    @app.get("/api/test/options")
    def options():
        return {"dialects": DIALECTS, "age_ranges": AGE_RANGES}

    @app.get("/api/test/scenarios")
    def scenarios(lang: str = "ar"):
        lang = "en" if lang == "en" else "ar"
        return [{"id": s["id"], "text": s[lang]} for s in SCENARIOS]

    @app.post("/api/test/testers")
    def new_tester(body: TesterBody):
        if not body.consent:
            raise HTTPException(422, "consent required")
        name = body.name.strip()[:60]
        if not name or body.dialect not in DIALECTS or body.age_range not in AGE_RANGES:
            raise HTTPException(422, "missing details")
        token = secrets.token_urlsafe(12)
        db.add_tester(token, name, body.dialect, body.age_range, "en" if body.lang == "en" else "ar")
        return {"token": token}

    @app.get("/api/test/testers/{token}")
    def tester_progress(token: str):
        t = db.tester(token)
        if not t:
            raise HTTPException(404, "unknown tester")
        recs = db.recordings_of(t["id"])
        return {"name": t["name"], "lang": t["lang"], "recorded": sorted({r["scenario_id"] for r in recs})}

    @app.post("/api/test/recordings")
    async def add_recording(token: str = Form(...), scenario_id: int = Form(...), audio: UploadFile = File(...)):
        t = db.tester(token)
        if not t:
            raise HTTPException(404, "unknown tester")
        scenario = SCENARIO_BY_ID.get(scenario_id)
        if not scenario:
            raise HTTPException(422, "unknown scenario")
        data = await audio.read()
        if len(data) < 1000:
            raise HTTPException(422, "empty recording")
        suffix = Path(audio.filename or "note.webm").suffix or ".webm"
        path = audio_dir / f"test_{uuid.uuid4().hex}{suffix}"
        path.write_bytes(data)
        rec_id = db.add_recording(t["id"], scenario_id, scenario["category_id"], str(path))
        jobs.put(rec_id)
        return {"id": rec_id, "queued": jobs.qsize()}

    # ---- for you, on this laptop only

    @app.get("/api/test/results")
    def results(request: Request):
        require_local(request)
        rows = db.test_results()
        for r in rows:
            r["expected_name"] = BY_ID[r["expected_category"]].name
            r["predicted_name"] = BY_ID[r["predicted_category"]].name if r["predicted_category"] in BY_ID else None
            r["scenario_text"] = SCENARIO_BY_ID.get(r["scenario_id"], {}).get("ar", "")
            r["correct"] = r["status"] == "done" and r["predicted_category"] == r["expected_category"]
        return {
            "overall": _rate(rows),
            "queued": sum(1 for r in rows if r["status"] == "queued"),
            "failed": sum(1 for r in rows if r["status"] == "failed"),
            "by_dialect": _group(rows, lambda r: r["dialect"]),
            "by_age": _group(rows, lambda r: r["age_range"]),
            "by_method": _group([r for r in rows if r["status"] == "done"], _method),
            "by_scenario": _group(rows, lambda r: r["scenario_id"]),
            "rows": rows,
        }

    @app.get("/api/test/results.csv")
    def results_csv(request: Request):
        require_local(request)
        out = io.StringIO()
        cols = ["id", "created_at", "name", "dialect", "age_range", "lang", "scenario_id", "expected_category",
                "predicted_category", "correct", "confidence", "method", "transcript", "summary", "status", "error"]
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
        if not rec:
            raise HTTPException(404, "Not found")
        return FileResponse(rec["audio_path"], media_type="audio/webm")
