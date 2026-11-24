# الحي يحييك

Citizens report municipal problems by voice in their own dialect, in English, or with a photo. The system transcribes the note, picks the report category, routes it to the right sub-municipality from the phone's location, and shows it on the municipality's screen. The citizen confirms or corrects the category before sending, so every correction becomes a labelled example.

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

- Citizen screen: http://localhost:8000
- Municipality screen: http://localhost:8000/staff.html

The microphone needs `localhost` or HTTPS. To demo from a phone, expose the server over HTTPS (for example with ngrok or Cloudflare Tunnel).

## Testing mode

People you invite open `/test.html`, give a first name, dialect and age range, agree to how their recordings are used, and then record each of the 22 situations in `data/scenarios.json` in their own words. The situation text hides while they record so they describe it rather than read it.

Recordings go into a queue that one worker processes in the background, so testers move on without waiting for Whisper. Each one is transcribed, classified and scored against the situation's known category. Test recordings never appear on the municipality screen.

Results are at `/results.html`, with accuracy by dialect, age, classifier and situation, every recording with its audio, and a CSV export. Results and test audio are only served to a browser on the machine running the server, not through a tunnel.

## Configuration

| Variable | Default | Use |
|---|---|---|
| `WHISPER_MODEL` | `large-v3` | `small` or `medium` on a laptop without a GPU, or a local path to the Najdi model |
| `WHISPER_DEVICE` | `auto` | `cuda` or `cpu` |
| `ANTHROPIC_API_KEY` | unset | Classify with Claude through the Anthropic API. Takes priority over `LLM_BASE_URL` |
| `LLM_BASE_URL` | unset | Any OpenAI-compatible endpoint, e.g. `http://localhost:11434/v1` for Ollama |
| `LLM_MODEL` | unset (`claude-haiku-5-5` with Claude) | Model name at that endpoint |
| `LLM_API_KEY` | `none` | Key for hosted endpoints |
| `NO_SPEECH_MODEL` | unset | Set to `1` to skip loading Whisper (text reports only) |

The LLM reads the transcript, works out what was meant where speech recognition misheard the dialect, and returns the category, a confidence and a clean one-line summary in Arabic and English. The citizen sees that summary, not the raw transcript, and below 0.5 confidence is asked to pick the type instead of being shown a guess.

Without an LLM configured, classification uses the keyword baseline. If the LLM call fails, it falls back to the keyword baseline and records that in the report's `method` field.

## Layout

```
app/
  main.py        API and static file serving
  transcribe.py  faster-whisper wrapper
  classify.py    keyword baseline and LLM classifier, same interface
  geo.py         nearest sub-municipality from GPS
  db.py          SQLite storage
  taxonomy.py    categories and Arabic normalisation
data/
  categories.json      14 categories, each owned by the municipality or an external body
  municipalities.json  Riyadh sub-municipality centre points (approximate)
static/          citizen and municipality screens
tests/
```

## API

- `POST /api/reports/draft`: multipart with `audio` or `text`, plus optional `lat`, `lng` and `lang` (`ar` or `en`). Arabic voice notes are transcribed as Arabic; on the English screen Whisper detects the language. Returns the transcript, predicted category, summary and municipality. Not visible to staff yet.
- `POST /api/reports/{id}/confirm`: `{"category_id": "..."}`. Submits the report and records whether the citizen changed the category.
- `GET /api/reports?municipality=&category=`: submitted reports for the staff screen.
- `GET /api/reports/{id}/audio`: the original voice note.
- `GET /api/reports/{id}/photo`: the photo, if one was sent. The draft endpoint takes it as `photo` (JPEG, PNG or WebP), on its own or with audio or text; the screen shrinks it to 1280px before upload.
- `GET /api/categories`, `GET /api/municipalities`

## Status

- The citizen screen is in Arabic and English. The municipality screen is Arabic only. With the LLM classifier, the summary staff see is written in Arabic whatever language the citizen used; the keyword baseline shows the citizen's own words.

- Categories are a working set based on common municipal reports, not the full Balady taxonomy.
- Routing uses the nearest sub-municipality centre point. Real boundaries need the official polygons.
- Roles and permissions, duplicate merging, the map view and the fine-tuned classifier are the next layers.

## Tests

```bash
pytest
```
