import json
import math
from dataclasses import dataclass

from .taxonomy import DATA_DIR

_data = json.loads((DATA_DIR / "municipalities.json").read_text(encoding="utf-8"))
AMANA = _data["amana"]
AMANA_EN = _data["amana_en"]
SUBS = _data["sub_municipalities"]
MAX_KM = _data["max_distance_km"]


@dataclass
class Route:
    municipality_id: str | None
    municipality_name: str
    municipality_name_en: str
    distance_km: float | None


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def route(lat: float | None, lng: float | None) -> Route:
    """Pick the nearest sub-municipality. Uses centre points, so borders are approximate."""
    if lat is None or lng is None:
        return Route(None, AMANA, AMANA_EN, None)
    best = min(SUBS, key=lambda s: haversine_km(lat, lng, s["lat"], s["lng"]))
    dist = haversine_km(lat, lng, best["lat"], best["lng"])
    if dist > MAX_KM:
        return Route(None, AMANA, AMANA_EN, round(dist, 1))
    return Route(best["id"], best["name"], best["name_en"], round(dist, 1))
