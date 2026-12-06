"""Check whether the classifier can tell the problem from a photo alone, with no words.

Put photos in folders named after the category they show, under one folder:

    photos/
        road_damage/      pothole1.jpg, pothole2.jpg ...
        waste/            ...
        none/             photos with no municipal problem (a room, food, a car parked normally)

Then run:

    python eval_photos.py photos

Each photo is shrunk the way the app does, sent with no text, and compared with its folder.
A photo in "none" counts as handled when the classifier picks "other" or answers with low confidence,
because the app then asks the citizen instead of guessing. Results go to var/photo_results.csv.
"""

import csv
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.classify import get_classifier  # noqa: E402
from app.taxonomy import BY_ID  # noqa: E402

UNSURE = 0.5  # same threshold as the app's pick screen
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

try:
    from PIL import Image

    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
    except ImportError:
        pass
except ImportError:
    Image = None


def load(path: Path) -> tuple[bytes, str]:
    """Shrink to 1280 px on the long side as JPEG, like the app does before upload."""
    if Image is None:
        if path.suffix.lower() in {".heic", ".heif"}:
            raise ValueError("HEIC needs: pip install pillow pillow-heif")
        types = {".png": "image/png", ".webp": "image/webp"}
        return path.read_bytes(), types.get(path.suffix.lower(), "image/jpeg")
    img = Image.open(path)
    img = img.convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue(), "image/jpeg"


def name(cat: str) -> str:
    return BY_ID[cat].name if cat in BY_ID else "ما فيها مشكلة"


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python eval_photos.py <folder of category folders>")
    base = Path(sys.argv[1])
    folders = [f for f in sorted(base.iterdir()) if f.is_dir()]
    unknown = [f.name for f in folders if f.name != "none" and f.name not in BY_ID]
    if unknown:
        sys.exit(f"These folder names are not categories: {', '.join(unknown)}\nUse: none, {', '.join(BY_ID)}")

    classifier = get_classifier()
    print(f"Classifier: {classifier.name}\n")
    rows = []
    for folder in folders:
        for photo in sorted(folder.iterdir()):
            if photo.suffix.lower() not in SUFFIXES:
                continue
            try:
                image, media_type = load(photo)
                r = classifier.classify("", image, media_type)
            except Exception as exc:
                print(f"  skipped {photo.name}: {exc}")
                continue
            expected = folder.name
            if expected == "none":
                ok = r.category_id == "other" or r.confidence < UNSURE
            else:
                ok = r.category_id == expected
            asks = r.confidence < UNSURE
            rows.append({"file": f"{folder.name}/{photo.name}", "expected": expected, "predicted": r.category_id,
                         "confidence": round(r.confidence, 2), "correct": ok, "asks_citizen": asks,
                         "summary": r.summary, "method": r.method})
            print(f"{'صح ' if ok else 'غلط'}  {folder.name}/{photo.name}  ->  {name(r.category_id)} ({r.confidence:.0%})  {r.summary}")

    if not rows:
        sys.exit("No photos found.")

    problems = [r for r in rows if r["expected"] != "none"]
    nones = [r for r in rows if r["expected"] == "none"]
    print()
    if problems:
        right = sum(r["correct"] for r in problems)
        caught = sum(1 for r in problems if not r["correct"] and r["asks_citizen"])
        print(f"Photos of problems: {right} of {len(problems)} right ({right / len(problems):.0%}).")
        print(f"Of the {len(problems) - right} wrong, {caught} came with low confidence, so the app would ask the citizen.")
    if nones:
        handled = sum(r["correct"] for r in nones)
        print(f"Photos with no problem: {handled} of {len(nones)} handled (marked other or low confidence).")

    print("\nBy category:")
    groups = defaultdict(list)
    for r in rows:
        groups[r["expected"]].append(r)
    for cat, rs in groups.items():
        print(f"  {name(cat)}: {sum(r['correct'] for r in rs)} of {len(rs)}")

    wrong = Counter((r["expected"], r["predicted"]) for r in problems if not r["correct"])
    if wrong:
        print("\nMistaken for:")
        for (e, p), n in wrong.most_common():
            print(f"  {name(e)} -> {name(p)}: {n}")

    out = ROOT / "var" / "photo_results.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
