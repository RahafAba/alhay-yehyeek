import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_TASHKEEL = re.compile(r"[ؗ-ًؚ-ْٰـ]")


def normalize(text: str) -> str:
    """Normalise Arabic spelling so dialect variants match: alef forms, taa marbuta, alef maqsura, diacritics."""
    text = _TASHKEEL.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


@dataclass
class Category:
    id: str
    name: str
    name_en: str
    description: str
    owner: str
    keywords: list[str] = field(default_factory=list)
    keywords_en: list[str] = field(default_factory=list)
    external_owner: str | None = None
    external_owner_en: str | None = None


def load_categories(path: Path | None = None) -> list[Category]:
    raw = json.loads((path or DATA_DIR / "categories.json").read_text(encoding="utf-8"))
    return [Category(**c) for c in raw]


CATEGORIES = load_categories()
BY_ID = {c.id: c for c in CATEGORIES}
