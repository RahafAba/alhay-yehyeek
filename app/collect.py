"""The always-on part: serves the tester page and keeps every recording in the private dataset.

It runs on a Hugging Face Space, so people can record at any hour with the laptop off. It does no
transcription or classification; the laptop pulls the recordings and does that when it is on.

Each recording is written to local disk first and the tester gets an answer straight away.
A background thread then pushes waiting files to the dataset, several at a time, retrying until it works.
"""

import json
import os
import queue
import secrets
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse

from .cloud import remote_from_env
from .db import now
from .taxonomy import DATA_DIR
from .testing import AGE_RANGES, DIALECTS, Scenarios, TesterBody

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"


def create_collector(data_dir: Path, remote=None, refresh_seconds: int = 300) -> FastAPI:
    app = FastAPI(title="Alhay Yehyeek recordings")
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "testers").mkdir(exist_ok=True)
    (data_dir / "recordings").mkdir(exist_ok=True)

    def pull_state():
        if remote:
            remote.pull(data_dir, ["scenarios.json", "testers/*.json", "recordings/*.json"])

    try:
        pull_state()
    except Exception as exc:
        print(f"Could not read the dataset at start: {exc}", flush=True)

    scen_path = data_dir / "scenarios.json"
    if not scen_path.exists():
        scen_path.write_text((DATA_DIR / "scenarios.json").read_text(encoding="utf-8"), encoding="utf-8")
    state = {"scenarios": Scenarios(scen_path)}

    testers = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (data_dir / "testers").glob("*.json")}
    recordings: dict[str, dict] = {}
    for p in (data_dir / "recordings").glob("*.json"):
        rec = json.loads(p.read_text(encoding="utf-8"))
        recordings[rec["client_id"]] = rec
    lock = threading.Lock()

    # ---- pushing to the dataset

    waiting: "queue.Queue[str]" = queue.Queue()
    pending: set[str] = set()

    def send(rel: str):
        pending.add(rel)
        waiting.put(rel)

    def uploader():
        while True:
            batch = [waiting.get()]
            time.sleep(2)  # let a few arrive together, so one commit carries them
            while not waiting.empty() and len(batch) < 50:
                batch.append(waiting.get_nowait())
            files = {rel: data_dir / rel for rel in dict.fromkeys(batch)}
            delay = 5
            while True:
                try:
                    remote.push(files, f"Add {len(files)} files")
                    break
                except Exception as exc:
                    print(f"Upload failed, trying again in {delay}s: {exc}", flush=True)
                    time.sleep(delay)
                    delay = min(delay * 2, 300)
            pending.difference_update(files)

    def refresher():
        # Picks up situations edited on the laptop
        while True:
            time.sleep(refresh_seconds)
            try:
                remote.pull(data_dir, ["scenarios.json"])
                state["scenarios"] = Scenarios(scen_path)
            except Exception as exc:
                print(f"Could not refresh situations: {exc}", flush=True)

    if remote:
        threading.Thread(target=uploader, daemon=True, name="uploader").start()
        threading.Thread(target=refresher, daemon=True, name="refresher").start()
    else:
        print("No dataset set (ALHAY_DATASET and HF_TOKEN): recordings stay on this machine only", flush=True)

    def write_json(rel: str, obj: dict):
        path = data_dir / rel
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    # ---- the same endpoints the tester page uses on the laptop

    @app.get("/")
    def home():
        return RedirectResponse("/test.html")

    @app.get("/test.html")
    def page():
        return FileResponse(STATIC / "test.html")

    @app.get("/base.css")
    def css():
        return FileResponse(STATIC / "base.css")

    @app.get("/api/test/options")
    def options():
        return {"dialects": DIALECTS, "age_ranges": AGE_RANGES}

    @app.get("/api/test/scenarios")
    def scenario_list(lang: str = "ar"):
        lang = "en" if lang == "en" else "ar"
        return [{"id": s["id"], "text": s.get(lang) or s["ar"]} for s in state["scenarios"].active()]

    @app.post("/api/test/testers")
    def new_tester(body: TesterBody):
        if not body.consent:
            raise HTTPException(422, "consent required")
        name = body.name.strip()[:60]
        if not name or body.dialect not in DIALECTS or body.age_range not in AGE_RANGES:
            raise HTTPException(422, "missing details")
        token = secrets.token_urlsafe(12)
        t = {"token": token, "name": name, "dialect": body.dialect, "age_range": body.age_range,
             "lang": "en" if body.lang == "en" else "ar", "consent_training": body.consent_training, "consented_at": now(),
             "gender": body.gender if body.gender in ("m", "f") else None}
        with lock:
            testers[token] = t
            write_json(f"testers/{token}.json", t)
        send(f"testers/{token}.json")
        return {"token": token}

    @app.get("/api/test/testers/{token}")
    def tester_progress(token: str):
        t = testers.get(token)
        if not t:
            raise HTTPException(404, "unknown tester")
        done = sorted({r["scenario_id"] for r in recordings.values() if r["token"] == token})
        return {"name": t["name"], "lang": t["lang"], "gender": t.get("gender"), "recorded": done}

    @app.post("/api/test/recordings")
    async def add_recording(token: str = Form(...), scenario_id: int = Form(...), audio: UploadFile = File(...),
                            client_id: str = Form("")):
        t = testers.get(token)
        if not t:
            raise HTTPException(404, "unknown tester")
        scenario = state["scenarios"].get(scenario_id)
        if not scenario:
            raise HTTPException(422, "unknown scenario")
        cid = "".join(c for c in client_id if c.isalnum() or c == "-")[:64] or uuid.uuid4().hex
        if cid in recordings:
            return {"id": cid, "duplicate": True}
        data = await audio.read()
        if len(data) < 1000:
            raise HTTPException(422, "empty recording")
        suffix = Path(audio.filename or "note.webm").suffix or ".webm"
        rec = {
            "client_id": cid, "token": token, "scenario_id": scenario_id,
            "category_id": scenario["category_id"],  # copied, so a later edit to the situation does not change scoring
            "scenario_text": scenario.get(t["lang"]) or scenario["ar"],
            "audio": f"recordings/{cid}{suffix}", "created_at": now(),
        }
        with lock:
            (data_dir / rec["audio"]).write_bytes(data)
            write_json(f"recordings/{cid}.json", rec)
            recordings[cid] = rec
        send(rec["audio"])
        send(f"recordings/{cid}.json")
        return {"id": cid}

    @app.get("/api/collect/status")
    def status():
        return {"recordings": len(recordings), "waiting_upload": len(pending), "dataset": bool(remote)}

    app.state.pending = pending
    return app


app = None if os.getenv("ALHAY_NO_AUTOAPP") else create_collector(Path(os.getenv("ALHAY_DATA", "/tmp/alhay")), remote_from_env())
