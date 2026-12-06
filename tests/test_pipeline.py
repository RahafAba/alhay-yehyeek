import os
import time

os.environ["ALHAY_NO_AUTOAPP"] = "1"

import pytest
from fastapi.testclient import TestClient

from app import geo
from app.classify import ClaudeClassifier, KeywordClassifier, LLMClassifier, parse_json
from app.main import create_app
from app.taxonomy import normalize
from app.transcribe import FixedTranscriber


@pytest.fixture
def client(tmp_path):
    transcriber = FixedTranscriber("فيه حفره كبيره عند الاشاره قدام المسجد والسيارات تنزل فيها")
    app = create_app(db_path=tmp_path / "t.db", transcriber=transcriber, classifier=KeywordClassifier())
    return TestClient(app)


def test_normalize_unifies_spelling():
    assert normalize("حُفرة") == normalize("حفره")
    assert normalize("إنارة") == "اناره"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("العمود اللي عند بيتنا طافي من اسبوع والشارع ظلمه", "street_lighting"),
        ("الحاويه مليانه زباله والريحه طالعه", "waste"),
        ("بعد المطر صار الشارع بحيره", "rainwater"),
        ("فيه ماسوره مكسوره والمويه تطلع من الارض", "water_leak"),
        ("بيت الطين القديم في الديره القديمه بيطيح", "heritage_buildings"),
        ("كلاب ضاله تطارد الاطفال عند المدرسه", "stray_animals"),
        ("الماصورة في الحي ما غير تخرخر مويه", "water_leak"),
        # what Whisper small actually returned for the sentence above
        ("المصورة في الحي مغارد خرخر مويا", "water_leak"),
    ],
)
def test_keyword_classifier(text, expected):
    assert KeywordClassifier().classify(text).category_id == expected


def test_unknown_text_goes_to_other():
    assert KeywordClassifier().classify("ابي اسأل عن شي").category_id == "other"


def test_route_picks_nearest_sub_municipality():
    r = geo.route(24.6655, 46.7335)
    assert r.municipality_id == "malaz"


def test_route_outside_coverage_falls_back_to_amana():
    r = geo.route(21.4858, 39.1925)  # Jeddah
    assert r.municipality_id is None
    assert r.municipality_name == geo.AMANA


def test_parse_json_from_wrapped_output():
    assert parse_json('النتيجة:\n```json\n{"category_id": "waste"}\n```')["category_id"] == "waste"


def test_llm_classifier_falls_back_when_endpoint_down():
    clf = LLMClassifier("http://127.0.0.1:9", "none", timeout=0.5)
    result = clf.classify("الحاويه مليانه زباله")
    assert result.category_id == "waste"
    assert result.method.startswith("keywords")


def test_voice_draft_then_confirm(client):
    r = client.post(
        "/api/reports/draft",
        files={"audio": ("note.webm", b"x" * 5000, "audio/webm")},
        data={"lat": "24.695", "lng": "46.685"},
    )
    assert r.status_code == 200
    draft = r.json()
    assert draft["status"] == "draft"
    assert draft["category"]["id"] == "road_damage"
    assert draft["municipality"]["id"] == "olaya"
    assert draft["input_type"] == "voice"

    # Not visible to staff until confirmed
    assert client.get("/api/reports").json() == []

    r = client.post(f"/api/reports/{draft['id']}/confirm", json={"category_id": "road_damage"})
    done = r.json()
    assert done["status"] == "submitted"
    assert done["tracking_no"].isdigit()
    assert done["corrected"] is False

    listed = client.get("/api/reports", params={"municipality": "olaya"}).json()
    assert [x["id"] for x in listed] == [draft["id"]]
    audio = client.get(f"/api/reports/{draft['id']}/audio")
    assert audio.status_code == 200
    assert audio.headers["content-type"].startswith("audio/webm")


def test_citizen_correction_is_recorded(client):
    draft = client.post("/api/reports/draft", data={"text": "الرصيف مكسور"}).json()
    done = client.post(f"/api/reports/{draft['id']}/confirm", json={"category_id": "visual_distortion"}).json()
    assert done["corrected"] is True
    assert done["predicted_category"] == "sidewalks"
    assert done["category"]["id"] == "visual_distortion"


def test_confirm_twice_is_rejected(client):
    draft = client.post("/api/reports/draft", data={"text": "زباله"}).json()
    client.post(f"/api/reports/{draft['id']}/confirm", json={"category_id": "waste"})
    r = client.post(f"/api/reports/{draft['id']}/confirm", json={"category_id": "waste"})
    assert r.status_code == 409


def test_empty_draft_rejected(client):
    assert client.post("/api/reports/draft", data={"text": "  "}).status_code == 422


def test_external_owner_shown():
    clf = KeywordClassifier()
    assert clf.classify("طفح مجاري في الشارع").category_id == "water_leak"


class RecordingTranscriber:
    def __init__(self, text):
        self.text = text
        self.languages = []

    def transcribe(self, audio_path, language="ar"):
        self.languages.append(language)
        return self.text


@pytest.mark.parametrize(
    "text,expected",
    [
        ("There is a big pothole near the signal", "road_damage"),
        ("The street light outside my building has been off for days", "street_lighting"),
        ("Garbage bin is full and the smell is bad", "waste"),
        ("A pipe burst and water is leaking on the road", "water_leak"),
    ],
)
def test_keyword_classifier_english(text, expected):
    assert KeywordClassifier().classify(text).category_id == expected


def test_english_voice_lets_whisper_detect_language(tmp_path):
    t = RecordingTranscriber("Garbage everywhere near the park entrance")
    c = TestClient(create_app(db_path=tmp_path / "t.db", transcriber=t, classifier=KeywordClassifier()))
    r = c.post("/api/reports/draft", files={"audio": ("n.webm", b"x" * 5000, "audio/webm")}, data={"lang": "en"}).json()
    assert t.languages == [None]
    assert r["lang"] == "en"
    assert r["category"]["name_en"] == "Cleanliness and waste"
    assert r["municipality"]["name_en"] == "Riyadh Region Municipality"


def test_arabic_voice_forces_arabic(tmp_path):
    t = RecordingTranscriber("الحاويه مليانه زباله")
    c = TestClient(create_app(db_path=tmp_path / "t.db", transcriber=t, classifier=KeywordClassifier()))
    c.post("/api/reports/draft", files={"audio": ("n.webm", b"x" * 5000, "audio/webm")})
    assert t.languages == ["ar"]


def test_errors_come_in_both_languages(client):
    detail = client.post("/api/reports/draft", data={"text": " "}).json()["detail"]
    assert detail["code"] == "empty"
    assert detail["ar"] and detail["en"]


def test_claude_classifier_falls_back_when_unreachable():
    clf = ClaudeClassifier("key", base_url="http://127.0.0.1:9", timeout=0.5)
    result = clf.classify("الحاويه مليانه زباله")
    assert result.category_id == "waste"
    assert result.method.startswith("keywords")


def test_claude_classifier_parses_response(monkeypatch):
    import httpx as _httpx

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"content": [{"type": "text", "text": '{"category_id": "waste", "confidence": 0.86, '
                                 '"summary": "الزبالة في الحي منتنة وريحتها قوية", "summary_en": "Rotting garbage"}'}]}

    monkeypatch.setattr(_httpx, "post", lambda *a, **k: Resp())
    r = ClaudeClassifier("key").classify("ازبانة في الحي مخيصة بحيثنا بالريحة")
    assert r.category_id == "waste"
    assert r.summary.startswith("الزبالة")
    assert r.summary_en == "Rotting garbage"
    assert r.method == "claude:claude-haiku-5-5"


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE reports (id INTEGER PRIMARY KEY AUTOINCREMENT, tracking_no TEXT UNIQUE, status TEXT NOT NULL, "
                "transcript TEXT NOT NULL, summary TEXT, predicted_category TEXT NOT NULL, final_category TEXT, corrected INTEGER DEFAULT 0, "
                "confidence REAL, method TEXT, lat REAL, lng REAL, municipality_id TEXT, municipality_name TEXT, audio_path TEXT, "
                "input_type TEXT NOT NULL, created_at TEXT NOT NULL, submitted_at TEXT)")
    con.commit(); con.close()
    c = TestClient(create_app(db_path=path, transcriber=FixedTranscriber("زباله"), classifier=KeywordClassifier()))
    r = c.post("/api/reports/draft", data={"text": "زباله"})
    assert r.status_code == 200
    assert r.json()["summary_en"] is None or r.json()["summary_en"] == ""


JPEG = b"\xff\xd8\xff\xe0" + b"0" * 100


def test_photo_only_report_asks_citizen_to_pick(client):
    r = client.post("/api/reports/draft", files={"photo": ("p.jpg", JPEG, "image/jpeg")}, data={"lat": "24.695", "lng": "46.685"})
    assert r.status_code == 200
    d = r.json()
    assert d["input_type"] == "photo"
    assert d["has_photo"] is True
    assert d["category"]["id"] == "other"  # keywords cannot see the photo
    done = client.post(f"/api/reports/{d['id']}/confirm", json={"category_id": "road_damage"}).json()
    assert done["corrected"] is True
    assert client.get(f"/api/reports/{d['id']}/photo").status_code == 200


def test_photo_with_text_keeps_both(client):
    d = client.post("/api/reports/draft", files={"photo": ("p.jpg", JPEG, "image/jpeg")}, data={"text": "الحاويه مليانه زباله"}).json()
    assert d["input_type"] == "text"
    assert d["has_photo"] is True
    assert d["category"]["id"] == "waste"


def test_non_image_upload_is_refused(client):
    r = client.post("/api/reports/draft", files={"photo": ("x.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "bad_photo"


def test_claude_receives_the_photo(monkeypatch):
    import httpx as _httpx
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"content": [{"type": "text", "text": '{"category_id": "road_damage", "confidence": 0.9, "summary": "حفرة في الشارع", "summary_en": "Pothole"}'}]}

    def fake_post(url, **kw):
        sent.update(kw["json"])
        return Resp()

    monkeypatch.setattr(_httpx, "post", fake_post)
    r = ClaudeClassifier("key").classify("", JPEG, "image/jpeg")
    blocks = sent["messages"][0]["content"]
    assert blocks[0]["type"] == "image" and blocks[0]["source"]["media_type"] == "image/jpeg"
    assert "الصورة بس" in blocks[1]["text"]
    assert r.category_id == "road_damage"


def test_empty_voice_note_is_refused(client):
    r = client.post("/api/reports/draft", files={"audio": ("n.webm", b"", "audio/webm")})
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "bad_audio"


def test_unreadable_voice_note_gives_clear_error(tmp_path):
    class Broken:
        def transcribe(self, path, language="ar"):
            raise EOFError("End of file")
    c = TestClient(create_app(db_path=tmp_path / "t.db", transcriber=Broken(), classifier=KeywordClassifier()))
    r = c.post("/api/reports/draft", files={"audio": ("n.webm", b"x" * 5000, "audio/webm")})
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "bad_audio"


def test_claude_request_has_no_temperature(monkeypatch):
    # Current Claude models reject `temperature` with HTTP 400
    import httpx as _httpx
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"content": [{"type": "text", "text": '{"category_id": "waste", "confidence": 0.9, "summary": "x", "summary_en": "x"}'}]}

    monkeypatch.setattr(_httpx, "post", lambda url, **kw: (sent.update(kw["json"]), Resp())[1])
    ClaudeClassifier("key").classify("زباله")
    assert "temperature" not in sent


def test_claude_tool_answer_is_used(monkeypatch):
    import httpx as _httpx
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"content": [{"type": "tool_use", "name": "submit_report", "input": {
                "category_id": "water_leak", "confidence": 0.92,
                "summary": "ماسورة مكسورة والماء يسيل في الحي", "summary_en": "A burst pipe"}}]}

    monkeypatch.setattr(_httpx, "post", lambda url, **kw: (sent.update(kw["json"]), Resp())[1])
    r = ClaudeClassifier("key").classify("الماصورة في الحي مغير تخرخر مويه")
    assert sent["tool_choice"] == {"type": "tool", "name": "submit_report"}
    assert r.category_id == "water_leak" and r.summary.startswith("ماسورة")


def test_claude_prose_answer_retries_then_falls_back(monkeypatch, capsys):
    import httpx as _httpx
    calls = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"content": [{"type": "text", "text": "هذا البلاغ عن تسرب مياه"}]}

    monkeypatch.setattr(_httpx, "post", lambda url, **kw: (calls.append(1), Resp())[1])
    r = ClaudeClassifier("key").classify("الماصورة تخرخر مويه")
    assert len(calls) == 2
    assert r.method == "keywords (claude failed)"
    assert "هذا البلاغ" in capsys.readouterr().out


# ---- testing mode

def _tester(c, lang="ar"):
    r = c.post("/api/test/testers", json={"name": "أبوي", "dialect": "نجدي", "age_range": "60 وفوق", "lang": lang, "consent": True})
    assert r.status_code == 200
    return r.json()["token"]


def test_tester_needs_consent(client):
    r = client.post("/api/test/testers", json={"name": "x", "dialect": "نجدي", "age_range": "60 وفوق", "consent": False})
    assert r.status_code == 422


def test_scenarios_in_both_languages(client):
    ar = client.get("/api/test/scenarios").json()
    en = client.get("/api/test/scenarios", params={"lang": "en"}).json()
    assert len(ar) == len(en) == 22
    assert ar[6]["id"] == 7 and "الماسورة" in ar[6]["text"]
    assert "pipe" in en[6]["text"]


def test_recording_is_queued_scored_and_hidden_from_staff(tmp_path):
    t = FixedTranscriber("الماصوره في الحي مغير تخرخر مويه")
    c = TestClient(create_app(db_path=tmp_path / "t.db", transcriber=t, classifier=KeywordClassifier()))
    token = _tester(c)
    r = c.post("/api/test/recordings", data={"token": token, "scenario_id": "7"},
               files={"audio": ("n.webm", b"x" * 5000, "audio/webm")})
    assert r.status_code == 200
    c.app.state.test_jobs.join()

    res = c.get("/api/test/results").json()
    row = res["rows"][0]
    assert row["status"] == "done"
    assert row["expected_category"] == row["predicted_category"] == "water_leak"
    assert res["overall"] == {"count": 1, "correct": 1, "accuracy": 1.0}
    assert res["by_dialect"][0]["group"] == "نجدي"
    assert c.get(f"/api/test/testers/{token}").json()["recorded"] == [7]

    # test recordings never reach the municipality screen
    assert c.get("/api/reports").json() == []
    csv_text = c.get("/api/test/results.csv").text
    assert "water_leak" in csv_text


def test_results_are_not_served_through_the_tunnel(client):
    assert client.get("/api/test/results", headers={"cf-connecting-ip": "1.2.3.4"}).status_code == 404
    assert client.get("/api/test/results.csv", headers={"x-forwarded-for": "1.2.3.4"}).status_code == 404


def test_failed_transcription_is_recorded(tmp_path):
    class Broken:
        def transcribe(self, path, language="ar"):
            raise EOFError("End of file")
    c = TestClient(create_app(db_path=tmp_path / "t.db", transcriber=Broken(), classifier=KeywordClassifier()))
    token = _tester(c)
    c.post("/api/test/recordings", data={"token": token, "scenario_id": "1"}, files={"audio": ("n.webm", b"x" * 5000, "audio/webm")})
    c.app.state.test_jobs.join()
    res = c.get("/api/test/results").json()
    assert res["failed"] == 1 and res["rows"][0]["status"] == "failed"


def test_unsubmitted_report_audio_not_public(client):
    d = client.post("/api/reports/draft", files={"audio": ("n.webm", b"x" * 5000, "audio/webm")}).json()
    assert client.get(f"/api/reports/{d['id']}/audio", headers={"cf-connecting-ip": "1.2.3.4"}).status_code == 404
    client.post(f"/api/reports/{d['id']}/confirm", json={"category_id": d["category"]["id"]})
    assert client.get(f"/api/reports/{d['id']}/audio", headers={"cf-connecting-ip": "1.2.3.4"}).status_code == 200


# ---- consent, rounds, monitoring, scenario editing

import io
import json
import shutil
import sqlite3
import threading
import zipfile
from pathlib import Path

from app.taxonomy import DATA_DIR


def _app(tmp_path, transcriber=None, classifier=None):
    scen = tmp_path / "scenarios.json"
    if not scen.exists():
        shutil.copy(DATA_DIR / "scenarios.json", scen)
    return TestClient(create_app(db_path=tmp_path / "t.db", transcriber=transcriber or FixedTranscriber("الماصوره تخرخر مويه"),
                                 classifier=classifier or KeywordClassifier(), scenarios_path=scen))


def _record(c, token, scenario_id):
    r = c.post("/api/test/recordings", data={"token": token, "scenario_id": str(scenario_id)},
               files={"audio": ("n.webm", b"x" * 5000, "audio/webm")})
    assert r.status_code == 200
    return r.json()["id"]


def test_training_consent_is_optional_and_stored(tmp_path):
    c = _app(tmp_path)
    base = {"name": "سارة", "dialect": "حجازي", "age_range": "25 إلى 44", "consent": True}
    a = c.post("/api/test/testers", json=base).json()["token"]
    b = c.post("/api/test/testers", json=base | {"consent_training": True}).json()["token"]
    _record(c, a, 7)
    _record(c, b, 7)
    c.app.state.test_jobs.join()
    testers = {t["consent_training"] for t in c.get("/api/test/results").json()["testers"]}
    assert testers == {True, False}
    assert "consent_training" in c.get("/api/test/results.csv").text.splitlines()[0]

    z = zipfile.ZipFile(io.BytesIO(c.get("/api/test/admin/training.zip").content))
    audio = [n for n in z.namelist() if n.startswith("audio/")]
    assert len(audio) == 1  # only the person who agreed to training
    assert "سارة" not in z.read("manifest.csv").decode("utf-8")


def test_old_testers_table_gets_new_columns(tmp_path):
    con = sqlite3.connect(tmp_path / "t.db")
    con.executescript("""
        CREATE TABLE testers (id INTEGER PRIMARY KEY AUTOINCREMENT, token TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
            dialect TEXT NOT NULL, age_range TEXT NOT NULL, lang TEXT NOT NULL, consented_at TEXT NOT NULL);
        CREATE TABLE test_recordings (id INTEGER PRIMARY KEY AUTOINCREMENT, tester_id INTEGER NOT NULL,
            scenario_id INTEGER NOT NULL, expected_category TEXT NOT NULL, audio_path TEXT NOT NULL,
            report_id INTEGER, status TEXT NOT NULL, error TEXT, created_at TEXT NOT NULL, processed_at TEXT);
        INSERT INTO testers (token, name, dialect, age_range, lang, consented_at) VALUES ('old', 'x', 'نجدي', '60 وفوق', 'ar', '2026-11-23');
    """)
    con.commit(); con.close()
    c = _app(tmp_path)
    assert c.get("/api/test/testers/old").status_code == 200
    assert c.get("/api/test/results").json()["testers"][0]["consent_training"] is False


def test_round_reuses_transcripts_and_compares(tmp_path):
    c = _app(tmp_path, transcriber=FixedTranscriber("الحاويه مليانه"))
    token = _tester(c)
    _record(c, token, 7)   # water leak, but the transcript says waste: wrong
    _record(c, token, 4)   # waste: right
    c.app.state.test_jobs.join()

    run = c.post("/api/test/runs", json={"label": "قبل"}).json()
    assert run["total"] == 2
    c.app.state.test_jobs.join()
    runs = c.get("/api/test/runs").json()["runs"]
    assert runs[0]["id"] == "live" and runs[0]["accuracy"] == 0.5
    assert runs[1]["label"] == "قبل" and runs[1]["accuracy"] == 0.5 and runs[1]["finished_at"]
    assert runs[1]["vs_previous"] == {"compared": 2, "fixed": 0, "broken": 0}

    cmp = c.get("/api/test/compare", params={"a": "live", "b": str(run["id"])}).json()
    assert cmp["rows"] == [] and cmp["confusion_a"][0]["expected"] == "water_leak"


def test_round_with_new_classifier_shows_fixed_and_broken(tmp_path):
    from app.classify import Classification

    class Always:
        name = "always"
        def __init__(self, cat):
            self.cat = cat
        def classify(self, text, image=None, media_type=None):
            return Classification(self.cat, 0.9, text, self.name)

    c = _app(tmp_path, classifier=Always("waste"))
    token = _tester(c)
    _record(c, token, 7)   # expected water_leak
    _record(c, token, 4)   # expected waste
    c.app.state.test_jobs.join()

    # Same database, server restarted with another classifier
    c2 = _app(tmp_path, classifier=Always("water_leak"))
    run = c2.post("/api/test/runs", json={"retranscribe": True}).json()
    c2.app.state.test_jobs.join()
    r = c2.get("/api/test/runs").json()["runs"][-1]
    assert r["label"] == "الجولة 1" and r["retranscribe"] is True
    assert r["vs_previous"] == {"compared": 2, "fixed": 1, "broken": 1}
    cmp = c2.get("/api/test/compare", params={"a": "live", "b": str(run["id"])}).json()
    assert len(cmp["rows"]) == 2


def test_live_recordings_go_before_round_jobs(tmp_path):
    gate = threading.Event()
    heard = []

    class Slow:
        def transcribe(self, path, language="ar"):
            gate.wait(5)
            heard.append(path.name)
            return "الحاويه مليانه"

    c = _app(tmp_path, transcriber=Slow())
    token = _tester(c)
    _record(c, token, 4)
    gate.set(); c.app.state.test_jobs.join(); gate.clear()
    heard.clear()

    c.post("/api/test/runs", json={"retranscribe": True})  # one round job, blocked on the gate
    for _ in range(3):
        c.post("/api/test/runs", json={"retranscribe": True})
    late = _record(c, token, 5)
    q = c.get("/api/test/results").json()["queue"]
    assert q["live"] == 1 and q["rounds"] >= 3
    gate.set(); c.app.state.test_jobs.join()
    # the first round job was already running; the live recording comes straight after it
    rec = sqlite3.connect(tmp_path / "t.db").execute("SELECT audio_path FROM test_recordings WHERE id = ?", (late,)).fetchone()[0]
    assert heard[1] == Path(rec).name


def test_scenario_edits_keep_old_scoring(tmp_path):
    c = _app(tmp_path)
    token = _tester(c)
    _record(c, token, 7)
    c.app.state.test_jobs.join()
    s7 = next(s for s in c.get("/api/test/admin/scenarios").json()["scenarios"] if s["id"] == 7)
    assert s7["recordings"] == 1

    r = c.put("/api/test/admin/scenarios/7", json={"category_id": "waste", "ar": "جملة جديدة", "en": "", "active": True})
    assert r.status_code == 200
    row = c.get("/api/test/results").json()["rows"][0]
    assert row["expected_category"] == "water_leak" and "الماسورة" in row["scenario_text"]
    saved = json.loads((tmp_path / "scenarios.json").read_text(encoding="utf-8"))
    assert next(s for s in saved if s["id"] == 7)["ar"] == "جملة جديدة"

    # hide one, add one; testers only see active ones
    c.put("/api/test/admin/scenarios/1", json={"category_id": "road_damage", "ar": "حفرة", "active": False})
    new = c.post("/api/test/admin/scenarios", json={"category_id": "parks", "ar": "الحديقة مقفلة"}).json()["id"]
    ids = [s["id"] for s in c.get("/api/test/scenarios").json()]
    assert 1 not in ids and new in ids and new == 23

    # a scenario with recordings can be hidden but not deleted
    assert c.delete("/api/test/admin/scenarios/7").status_code == 409
    assert c.delete(f"/api/test/admin/scenarios/{new}").status_code == 200
    assert c.post("/api/test/admin/scenarios", json={"category_id": "nope", "ar": "x"}).status_code == 422


def test_admin_pages_are_local_only(tmp_path):
    c = _app(tmp_path)
    tunnel = {"cf-connecting-ip": "1.2.3.4"}
    assert c.get("/api/test/admin/scenarios", headers=tunnel).status_code == 404
    assert c.put("/api/test/admin/scenarios/1", json={"category_id": "waste", "ar": "x"}, headers=tunnel).status_code == 404
    assert c.post("/api/test/runs", json={}, headers=tunnel).status_code == 404
    assert c.get("/api/test/runs", headers=tunnel).status_code == 404
    assert c.get("/api/test/admin/training.zip", headers=tunnel).status_code == 404
    assert c.delete("/api/test/admin/testers/1", headers=tunnel).status_code == 404


def test_tester_can_be_removed_with_their_audio(tmp_path):
    c = _app(tmp_path)
    token = _tester(c)
    _record(c, token, 7)
    c.app.state.test_jobs.join()
    c.post("/api/test/runs", json={})
    c.app.state.test_jobs.join()
    files = list((tmp_path / "audio").glob("test_*"))
    assert len(files) == 1
    tid = c.get("/api/test/results").json()["testers"][0]["id"]
    assert c.put(f"/api/test/admin/testers/{tid}/consent", json={"consent_training": True}).status_code == 200
    assert c.delete(f"/api/test/admin/testers/{tid}").json() == {"deleted": 1}
    assert not files[0].exists()
    res = c.get("/api/test/results").json()
    assert res["rows"] == [] and res["testers"] == []
    assert c.get(f"/api/test/testers/{token}").status_code == 404


def test_monitor_shows_progress_and_timing(tmp_path):
    c = _app(tmp_path)
    token = _tester(c)
    for sid in (7, 8, 4):
        _record(c, token, sid)
    c.app.state.test_jobs.join()
    res = c.get("/api/test/results").json()
    t = res["testers"][0]
    assert t["recorded"] == 3 and t["of"] == 22 and t["last"]
    assert res["queue"]["live"] == 0 and res["queue"]["avg_seconds"] is not None
    assert res["confusion"][0] == res["confusion"][0] | {"expected": "waste", "predicted": "water_leak", "count": 1}


def test_backup_copies_the_database(tmp_path):
    c = _app(tmp_path)
    token = _tester(c)
    _record(c, token, 7)
    c.app.state.test_jobs.join()
    name = c.post("/api/test/admin/backup").json()["file"]
    copy = sqlite3.connect(tmp_path / "backups" / name)
    assert copy.execute("SELECT COUNT(*) FROM test_recordings").fetchone()[0] == 1
    assert c.get("/api/test/results").json()["last_backup"]
    assert c.post("/api/test/admin/backup", headers={"cf-connecting-ip": "1.2.3.4"}).status_code == 404


def test_resent_recording_is_kept_once(tmp_path):
    c = _app(tmp_path)
    token = _tester(c)
    send = lambda: c.post("/api/test/recordings", data={"token": token, "scenario_id": "7", "client_id": "abc"},
                          files={"audio": ("n.webm", b"x" * 5000, "audio/webm")}).json()
    first, again = send(), send()
    assert again["id"] == first["id"] and again["duplicate"]
    c.app.state.test_jobs.join()
    assert len(c.get("/api/test/results").json()["rows"]) == 1


# ---- always-on page and syncing

from app.cloud import FolderRemote
from app.collect import create_collector


def test_recordings_made_while_laptop_is_off_arrive_later(tmp_path, monkeypatch):
    monkeypatch.setenv("ALHAY_NO_SYNC_LOOP", "1")
    remote = FolderRemote(tmp_path / "dataset")
    space = TestClient(create_collector(tmp_path / "space", remote))
    assert space.get("/").status_code == 200 and "ساعدنا" in space.get("/test.html").text
    assert len(space.get("/api/test/scenarios").json()) == 22

    token = space.post("/api/test/testers", json={"name": "خالي", "dialect": "شمالي", "age_range": "60 وفوق",
                                                  "consent": True, "consent_training": True, "gender": "m"}).json()["token"]
    for sid, cid in ((7, "a1"), (4, "a2")):
        r = space.post("/api/test/recordings", data={"token": token, "scenario_id": str(sid), "client_id": cid},
                       files={"audio": ("n.webm", b"x" * 5000, "audio/webm")})
        assert r.status_code == 200
    again = space.post("/api/test/recordings", data={"token": token, "scenario_id": "7", "client_id": "a1"},
                       files={"audio": ("n.webm", b"x" * 5000, "audio/webm")}).json()
    assert again["duplicate"]
    assert space.get(f"/api/test/testers/{token}").json()["recorded"] == [4, 7]

    for _ in range(100):  # the uploader works in the background
        if not space.app.state.pending and (tmp_path / "dataset" / "recordings" / "a2.json").exists():
            break
        time.sleep(0.1)
    assert (tmp_path / "dataset" / "recordings" / "a1.webm").exists()

    # the Space restarts: it remembers who recorded what from the dataset
    space2 = TestClient(create_collector(tmp_path / "space2", remote))
    assert space2.get(f"/api/test/testers/{token}").json()["recorded"] == [4, 7]

    # the laptop comes on and pulls them in
    (tmp_path / "laptop").mkdir()
    shutil.copy(DATA_DIR / "scenarios.json", tmp_path / "laptop" / "scenarios.json")
    laptop = TestClient(create_app(db_path=tmp_path / "laptop" / "t.db", transcriber=FixedTranscriber("الماصوره تخرخر مويه"),
                                   classifier=KeywordClassifier(), scenarios_path=tmp_path / "laptop" / "scenarios.json",
                                   remote=remote))
    assert laptop.post("/api/test/admin/sync").json()["imported"] == 2
    assert laptop.post("/api/test/admin/sync").json()["imported"] == 0
    laptop.app.state.test_jobs.join()
    res = laptop.get("/api/test/results").json()
    assert len(res["rows"]) == 2 and res["testers"][0]["consent_training"] is True
    assert res["testers"][0]["gender"] == "m" and res["by_gender"][0]["group"] == "رجال"
    assert res["sync"]["error"] is None and res["sync"]["imported"] == 2

    # an edited situation reaches the Space
    laptop.put("/api/test/admin/scenarios/1", json={"category_id": "road_damage", "ar": "حفرة", "active": False})
    for _ in range(50):
        if json.loads((tmp_path / "dataset" / "scenarios.json").read_text(encoding="utf-8"))[0].get("active") is False:
            break
        time.sleep(0.1)
    space3 = TestClient(create_collector(tmp_path / "space3", remote))
    assert 1 not in [s["id"] for s in space3.get("/api/test/scenarios").json()]

    # removing the person deletes them from the dataset too, and they are not pulled back in
    laptop.delete(f"/api/test/admin/testers/{res['testers'][0]['id']}")
    for _ in range(50):
        if not (tmp_path / "dataset" / "recordings" / "a1.webm").exists():
            break
        time.sleep(0.1)
    assert not list((tmp_path / "dataset" / "recordings").iterdir())
    assert not (tmp_path / "dataset" / "testers" / f"{token}.json").exists()
    laptop.post("/api/test/admin/sync")
    assert laptop.get("/api/test/results").json()["rows"] == []


def test_citizen_can_move_the_pin_before_sending(client):
    d = client.post("/api/reports/draft", data={"text": "عمود النور طافي", "lat": "24.69", "lng": "46.68"}).json()
    first = d["municipality"]["id"]
    # far north of Riyadh: routed to a different place, or the Amana
    sent = client.post(f"/api/reports/{d['id']}/confirm", json={"category_id": d["category"]["id"], "lat": 24.95, "lng": 46.70}).json()
    assert sent["lat"] == 24.95 and sent["municipality"]["id"] != first


def test_gender_is_optional_and_grouped(tmp_path):
    c = _app(tmp_path)
    base = {"name": "x", "dialect": "نجدي", "age_range": "60 وفوق", "consent": True}
    a = c.post("/api/test/testers", json=base | {"gender": "f"}).json()["token"]
    b = c.post("/api/test/testers", json=base | {"gender": "nonsense"}).json()["token"]
    assert c.get(f"/api/test/testers/{a}").json()["gender"] == "f"
    assert c.get(f"/api/test/testers/{b}").json()["gender"] is None
    _record(c, a, 7); _record(c, b, 7)
    c.app.state.test_jobs.join()
    groups = {g["group"] for g in c.get("/api/test/results").json()["by_gender"]}
    assert groups == {"نساء", "ما حدد"}


def test_municipality_moves_report_and_citizen_sees_it(client):
    d = client.post("/api/reports/draft", data={"text": "عمود النور طافي"}).json()
    sent = client.post(f"/api/reports/{d['id']}/confirm", json={"category_id": d["category"]["id"]}).json()
    assert sent["stage"] == "received"
    ref = f"{sent['id']}:{sent['tracking_no']}"
    assert client.get("/api/reports/stages", params={"refs": ref}).json()[str(sent["id"])]["stage"] == "received"
    assert client.post(f"/api/reports/{sent['id']}/stage", json={"stage": "field"}).json()["stage"] == "field"
    assert client.get("/api/reports/stages", params={"refs": ref}).json()[str(sent["id"])]["stage"] == "field"
    # a wrong tracking number reveals nothing
    assert client.get("/api/reports/stages", params={"refs": f"{sent['id']}:000000"}).json() == {}
    assert client.post(f"/api/reports/{sent['id']}/stage", json={"stage": "nope"}).status_code == 422
    # drafts can't be moved
    d2 = client.post("/api/reports/draft", data={"text": "حفرة"}).json()
    assert client.post(f"/api/reports/{d2['id']}/stage", json={"stage": "field"}).status_code == 404


def test_app_is_installable(client):
    m = client.get("/manifest.webmanifest")
    assert m.status_code == 200 and "manifest+json" in m.headers["content-type"]
    assert m.json()["display"] == "standalone"
    sw = client.get("/sw.js")
    assert "javascript" in sw.headers["content-type"]
    assert client.get("/icons/icon-512.png").status_code == 200
