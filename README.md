# الحي يحييك

Live app: https://rahafaba-alhay-app.hf.space/ · Municipality screen: https://rahafaba-alhay-app.hf.space/staff.html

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

Testers give two separate consents: one, required, for testing; one, optional, for using their recordings to train a Saudi dialect speech-to-text model. `/api/test/admin/training.zip` exports only the second group, without names.

The tester page keeps each recording on the phone until the server confirms it, so closing the page or losing the connection does not lose it; it is sent the next time the link is opened. The server copies the database to `var/backups` every hour and keeps the latest 48 copies.

An evaluation round (`/results.html`, Rounds) sends every recording through the current pipeline again, either reusing the first transcript or running Whisper again. Rounds are compared by accuracy, accuracy per dialect, and which recordings were fixed or broken. Live recordings always go ahead of round jobs in the queue.

Situations are edited at `/scenarios.html` and saved to `data/scenarios.json`. Each recording keeps the category and sentence it was recorded with, so editing a situation never changes earlier scores. A situation with recordings can be hidden but not deleted.

### Recording while the laptop is off

The recording page can run on its own, always on, while the laptop does the transcription later. `app/collect.py` serves only the tester page and saves each recording to a private Hugging Face dataset; nothing is transcribed there. With `ALHAY_DATASET` and `HF_TOKEN` set on the laptop, the server pulls new recordings from the dataset at start and every five minutes, then transcribes and scores them as usual. Situation edits made on the laptop are pushed to the dataset and picked up by the page within five minutes. Removing a tester on the laptop also removes their files from the dataset.

Hosting: the recording page runs as its own Hugging Face Space (`deploy_space.py`). `render.yaml` can run it on Render's free plan instead.

### Citizen screen

The home screen shows the neighbourhood on a map (MapLibre, bundled in `static/vendor`, with the free OpenFreeMap tiles; without internet the map area stays plain). Citizens see the model's clean sentence, never the raw transcript. Before sending they can move the pin, and the report is routed again from the new spot. Sent reports are kept on the phone and listed under "Your reports"; there are no accounts. Arabic wording follows the person's choice of being addressed as a man or a woman, asked once and kept on the phone.

## Deploying the full app

`deploy_app.py` puts the citizen app and the municipality screen on a Docker Hugging Face Space (`space_app/`). It needs `HF_TOKEN` and `ANTHROPIC_API_KEY` in the shell; the key is stored as a Space secret, never in the repository. Reports on the Space are not persistent and are cleared when it restarts.

## Results

23 people from four regions recorded 401 reports of 22 neighbourhood situations, in Najdi, Hijazi, Southern and Northern dialects; half of the recordings are Najdi.

| Measure | Accuracy |
|---|---|
| Before tuning | 85% |
| After adding dialect words and common transcription errors | 96% |
| 117 new recordings from 9 people not seen during tuning | 94% (95% CI 88 to 97%) |
| Speakers aged 60 and over | 91% |

Of the 19 remaining errors, 13 had low confidence, so the app asked the citizen to confirm instead of guessing. No change was kept before it was measured on every recording.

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
  main.py          API and static file serving
  transcribe.py    faster-whisper wrapper
  classify.py      keyword baseline and LLM classifier, same interface
  geo.py           nearest sub-municipality from GPS
  db.py            SQLite storage
  taxonomy.py      categories and Arabic normalisation
  testing.py       testing mode: tester queue, scoring and evaluation rounds
  collect.py       always-on tester page that saves recordings to a private dataset
  cloud.py         reads and writes that dataset on Hugging Face
  sync.py          pulls recordings from the dataset into the local database
data/
  categories.json      14 categories, each owned by the municipality or an external body
  municipalities.json  Riyadh sub-municipality centre points (approximate)
  scenarios.json       the 22 situations testers record
static/
  index.html       citizen screen
  staff.html       municipality screen
  test.html        tester page
  results.html     test results and evaluation rounds
  scenarios.html   situation editor
  vendor/          MapLibre and the plugin that shapes Arabic street names
space/             Docker Space for the tester page
space_app/         Docker Space for the full app
deploy_space.py    deploys the tester page
deploy_app.py      deploys the full app
eval_photos.py     scores photo-only reports
clear_reports.py   deletes citizen reports, keeps test recordings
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
- Roles and permissions, duplicate merging and a speech-to-text model fine-tuned on Saudi dialects are the next steps.

## Tests

```bash
pytest
```
