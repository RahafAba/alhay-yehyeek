import mimetypes
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import geo, testing
from .cloud import remote_from_env
from .classify import get_classifier
from .db import DB, now
from .taxonomy import BY_ID, CATEGORIES
from .transcribe import FixedTranscriber, WhisperTranscriber

ROOT = Path(__file__).resolve().parent.parent

PHOTO_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
AUDIO_TYPES = {".webm": "audio/webm", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".m4a": "audio/mp4",
               ".mp4": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav"}

# Errors go back in both languages; the screen shows the one the citizen picked.
ERRORS = {
    "empty": ("سجّل صوتك او صوّر المشكلة او اكتبها", "Record your voice, take a photo or type the problem"),
    "no_speech": (
        "ما قدرنا نسمع التسجيل. جرّب تسجّل مرة ثانية في مكان أهدأ",
        "We couldn't hear the recording. Try again somewhere quieter",
    ),
    "not_found": ("ما لقينا البلاغ", "We couldn't find this report"),
    "already_sent": ("هذا البلاغ انرسل من قبل", "This report was already sent"),
    "bad_category": ("النوع هذا مو موجود عندنا", "We don't have this type"),
    "no_audio": ("ما فيه تسجيل لهذا البلاغ", "This report has no recording"),
    "bad_audio": (
        "التسجيل وصل ناقص أو فاضي. جرّب تسجّل مرة ثانية، وتكلّم بعد ما يتغير لون الزر",
        "The recording arrived empty or cut off. Try again, and start speaking once the button changes colour",
    ),
    "no_photo": ("ما فيه صورة لهذا البلاغ", "This report has no photo"),
    "bad_photo": ("الملف هذا مو صورة", "This file is not a photo"),
    "bad_stage": ("المرحلة هذي مو موجودة", "Unknown stage"),
}


def error(status: int, code: str) -> HTTPException:
    ar, en = ERRORS[code]
    return HTTPException(status, {"code": code, "ar": ar, "en": en})


class StageBody(BaseModel):
    stage: str


class ConfirmBody(BaseModel):
    category_id: str
    lat: float | None = None   # sent when the citizen moved the pin on the review screen
    lng: float | None = None


def _category_payload(cat_id: str) -> dict:
    c = BY_ID[cat_id]
    return {
        "id": c.id,
        "name": c.name,
        "name_en": c.name_en,
        "owner": c.owner,
        "external_owner": c.external_owner,
        "external_owner_en": c.external_owner_en,
    }


def _public(report: dict) -> dict:
    cat_id = report["final_category"] or report["predicted_category"]
    return {
        "id": report["id"],
        "tracking_no": report["tracking_no"],
        "status": report["status"],
        "transcript": report["transcript"],
        "summary": report["summary"],
        "summary_en": report["summary_en"],
        "category": _category_payload(cat_id),
        "predicted_category": report["predicted_category"],
        "corrected": bool(report["corrected"]),
        "confidence": report["confidence"],
        "method": report["method"],
        "lat": report["lat"],
        "lng": report["lng"],
        "municipality": {
            "id": report["municipality_id"],
            "name": report["municipality_name"],
            "name_en": report["municipality_name_en"],
        },
        "has_audio": bool(report["audio_path"]),
        "has_photo": bool(report["photo_path"]),
        "input_type": report["input_type"],
        "lang": report["lang"],
        "created_at": report["created_at"],
        "submitted_at": report["submitted_at"],
        "stage": report["stage"] or "received",
        "stage_at": report["stage_at"],
    }

STAGES = ("received", "field", "resolved")


def create_app(db_path: Path | None = None, transcriber=None, classifier=None, scenarios_path: Path | None = None,
               remote=None) -> FastAPI:
    app = FastAPI(title="Alhay Yehyeek")
    db = DB(db_path or ROOT / "var" / "alhay.db")
    audio_dir = (db_path.parent if db_path else ROOT / "var") / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    photo_dir = audio_dir.parent / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)

    if transcriber is None:
        transcriber = FixedTranscriber() if os.getenv("NO_SPEECH_MODEL") else WhisperTranscriber()
    classifier = classifier or get_classifier()
    model = getattr(classifier, "model", "")
    speech = "none (text and photo only)" if os.getenv("NO_SPEECH_MODEL") else os.getenv("WHISPER_MODEL", "large-v3")
    print(f"Classifier: {classifier.name}{' (' + model + ')' if model else ''} | Whisper: {speech}", flush=True)

    remote = remote if remote is not None else (None if db_path else remote_from_env())
    if remote:
        print(f"Recordings from the always-on page: {remote.label} (checked every 5 minutes)", flush=True)
    testing.register(app, db, transcriber, classifier, audio_dir, scenarios_path, remote)

    @app.get("/api/categories")
    def categories():
        return [_category_payload(c.id) | {"description": c.description} for c in CATEGORIES]

    @app.get("/api/municipalities")
    def municipalities():
        return {
            "amana": geo.AMANA,
            "amana_en": geo.AMANA_EN,
            "items": [
                {"id": s["id"], "name": s["name"], "name_en": s["name_en"], "lat": s["lat"], "lng": s["lng"]}
                for s in geo.SUBS
            ],
        }

    @app.post("/api/reports/draft")
    async def draft(
        audio: UploadFile | None = File(None),
        photo: UploadFile | None = File(None),
        text: str | None = Form(None),
        lat: float | None = Form(None),
        lng: float | None = Form(None),
        lang: str = Form("ar"),
    ):
        lang = "en" if lang == "en" else "ar"
        audio_path = photo_path = image = None
        media_type = "image/jpeg"
        if photo is not None:
            media_type = photo.content_type or "image/jpeg"
            if media_type not in PHOTO_TYPES:
                raise error(422, "bad_photo")
            image = await photo.read()
            photo_path = photo_dir / f"{uuid.uuid4().hex}{PHOTO_TYPES[media_type]}"
            photo_path.write_bytes(image)

        if audio is not None:
            suffix = Path(audio.filename or "note.webm").suffix or ".webm"
            audio_path = audio_dir / f"{uuid.uuid4().hex}{suffix}"
            audio_bytes = await audio.read()
            print(f"Voice note received: {len(audio_bytes)} bytes", flush=True)
            if len(audio_bytes) < 1000:
                raise error(422, "bad_audio")
            audio_path.write_bytes(audio_bytes)
            # Arabic screen: force Arabic, which helps with dialect. English screen: let Whisper detect.
            # Runs in a worker thread so a slow transcription (or the first model download) does not freeze the server
            try:
                transcript = await run_in_threadpool(transcriber.transcribe, audio_path, "ar" if lang == "ar" else None)
            except Exception as exc:  # a file the decoder cannot read (cut off, wrong format)
                print(f"Could not read voice note {audio_path.name}: {exc}", flush=True)
                raise error(422, "bad_audio")
            input_type = "voice"
        elif text and text.strip():
            transcript = text.strip()
            input_type = "text"
        elif image is not None:
            transcript = ""
            input_type = "photo"
        else:
            raise error(422, "empty")

        # A photo carries the report on its own, so silence is fine when there is one
        if not transcript and image is None:
            raise error(422, "no_speech")

        result = await run_in_threadpool(classifier.classify, transcript, image, media_type)
        place = geo.route(lat, lng)
        report_id = db.insert_draft(
            transcript=transcript,
            summary=result.summary,
            summary_en=result.summary_en,
            predicted_category=result.category_id,
            confidence=result.confidence,
            method=result.method,
            lat=lat,
            lng=lng,
            municipality_id=place.municipality_id,
            municipality_name=place.municipality_name,
            municipality_name_en=place.municipality_name_en,
            audio_path=str(audio_path) if audio_path else None,
            photo_path=str(photo_path) if photo_path else None,
            input_type=input_type,
            lang=lang,
        )
        return _public(db.get(report_id))

    @app.post("/api/reports/{report_id}/confirm")
    def confirm(report_id: int, body: ConfirmBody):
        report = db.get(report_id)
        if not report:
            raise error(404, "not_found")
        if report["status"] != "draft":
            raise error(409, "already_sent")
        if body.category_id not in BY_ID:
            raise error(422, "bad_category")
        if body.lat is not None and body.lng is not None and -90 <= body.lat <= 90 and -180 <= body.lng <= 180:
            place = geo.route(body.lat, body.lng)
            db.write(
                "UPDATE reports SET lat=?, lng=?, municipality_id=?, municipality_name=?, municipality_name_en=? WHERE id=?",
                (body.lat, body.lng, place.municipality_id, place.municipality_name, place.municipality_name_en, report_id),
            )
        corrected = body.category_id != report["predicted_category"]
        return _public(db.submit(report_id, body.category_id, corrected))

    @app.get("/api/reports")
    def reports(municipality: str | None = None, category: str | None = None):
        return [_public(r) for r in db.list_submitted(municipality, category)]

    @app.post("/api/reports/{report_id}/stage")
    def set_stage(report_id: int, body: StageBody):
        """The municipality moves a report along: with the field team, then resolved."""
        report = db.get(report_id)
        if not report or report["status"] != "submitted":
            raise error(404, "not_found")
        if body.stage not in STAGES:
            raise error(422, "bad_stage")
        db.write("UPDATE reports SET stage = ?, stage_at = ? WHERE id = ?", (body.stage, now(), report_id))
        return _public(db.get(report_id))

    @app.get("/api/reports/stages")
    def stages(refs: str = ""):
        """Where the citizen's own reports are. Each ref is id:tracking_no, so nobody can look up reports by id alone."""
        out = {}
        for ref in refs.split(",")[:50]:
            rid, _, no = ref.partition(":")
            if not rid.isdigit():
                continue
            r = db.get(int(rid))
            if r and r["status"] == "submitted" and r["tracking_no"] == no:
                out[rid] = {"stage": r["stage"] or "received", "stage_at": r["stage_at"]}
        return out

    @app.get("/api/reports/{report_id}/audio")
    def audio(report_id: int, request: Request):
        report = db.get(report_id)
        # A report's voice is public to the staff screen only once it is submitted
        if report and report["status"] != "submitted" and not testing.is_local(request):
            report = None
        if not report or not report["audio_path"]:
            raise error(404, "no_audio")
        # Windows often has no type registered for .webm, and browsers will not play audio sent as text/plain
        path = Path(report["audio_path"])
        return FileResponse(path, media_type=AUDIO_TYPES.get(path.suffix.lower(), "audio/webm"))

    @app.get("/api/reports/{report_id}/photo")
    def photo_file(report_id: int, request: Request):
        report = db.get(report_id)
        if report and report["status"] not in ("submitted", "draft") and not testing.is_local(request):
            report = None
        if not report or not report["photo_path"]:
            raise error(404, "no_photo")
        return FileResponse(report["photo_path"])

    # Windows can map .js to text/plain in its registry, which stops the service worker from loading
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("application/manifest+json", ".webmanifest")
    app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
    return app


app = create_app() if os.getenv("ALHAY_NO_AUTOAPP") is None else None
