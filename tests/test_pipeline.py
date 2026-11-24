import os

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
