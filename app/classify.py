"""Report classification.

Three classifiers share one interface so they can be compared on the same test set:
- KeywordClassifier: dialect keyword matching. Baseline, runs offline.
- LLMClassifier: any OpenAI-compatible chat endpoint (Ollama, vLLM, hosted APIs).
- ClaudeClassifier: the Anthropic Messages API.

The LLM classifiers also repair the transcript: speech recognition often mishears Saudi dialect
("ازبانة" for "الزبالة"), so the model works out what was meant and writes a clean summary.
That summary is what the citizen sees, not the raw transcript.

A fine-tuned MARBERT classifier is planned for layer 2 and should implement the same `classify` method.
"""

import base64
import json
import os
import re
from dataclasses import dataclass

import httpx

from .taxonomy import BY_ID, CATEGORIES, normalize


@dataclass
class Classification:
    category_id: str
    confidence: float
    summary: str
    method: str
    summary_en: str = ""


class KeywordClassifier:
    name = "keywords"

    def __init__(self):
        self._keywords = {c.id: [normalize(k) for k in c.keywords + c.keywords_en] for c in CATEGORIES}

    def classify(self, text: str, image: bytes | None = None, media_type: str = "image/jpeg") -> Classification:
        # Keywords cannot look at a photo: with no words, it returns "other" and the citizen picks the type
        clean = normalize(text)
        scores = {}
        for cat_id, words in self._keywords.items():
            hits = sum(1 for w in words if w and w in clean)
            if hits:
                scores[cat_id] = hits
        if not scores:
            return Classification("other", 0.2, text.strip()[:120], self.name)
        best = max(scores, key=scores.get)
        total = sum(scores.values())
        confidence = round(min(0.9, 0.4 + 0.5 * scores[best] / total), 2)
        return Classification(best, confidence, text.strip()[:120], self.name)


def build_prompt(text: str, has_image: bool = False) -> str:
    lines = [f"- {c.id}: {c.name}. {c.description}" for c in CATEGORIES]
    return (
        "أنت تستقبل بلاغات المواطنين للبلدية في السعودية. النص مفرغ آليًا من رسالة صوتية، غالبًا بلهجة سعودية "
        "(نجدية أو حجازية أو جنوبية أو غيرها) وأحيانًا بالإنجليزية أو لغة أخرى.\n"
        "التفريغ الآلي يغلط كثيرًا في اللهجة: يبدّل حروف أو يدمج كلمات أو يكتب كلمة قريبة في الصوت. "
        "أمثلة: «ازبانة» تعني «الزبالة»، «المصورة» قد تعني «الماصورة» (الماسورة)، «مغارد» أو «مغير» قد تعني «ما غير»، "
        "«مخيصة» قد تعني «مخيسة» (منتنة)، «الطب» أو «المطابل» قد تعني «المطب»، «تلاب» أو «كلاف» أو «لاب» قد تعني «كلاب»، "
        "«البقارة» أو «بداية» قد تعني «البقالة»، «من تهي صراحيتها» أو «مدى تاريخها» تعني «منتهية الصلاحية»، "
        "«المرجيح» أو «المراجع» قد تعني «المراجيح». استنتج الكلام المقصود من السياق.\n"
        "كلمات من اللهجات تنفهم غلط بسهولة: «قطو» و«قطوة» و«بس» و«بسة» تعني قطة، و«قطو ميت» حيوان ميت مو سيارة. "
        "«البزارين» و«العيال» تعني الأطفال. «البيارة» حفرة الصرف الصحي، وطفحها يتبع تسرب مياه الشبكة. "
        "«الممشى» مسار المشي. «الحوش» فناء البيت. «الديرة» البلد أو الحي القديم.\n\n"
        "التصنيفات المتاحة:\n" + "\n".join(lines) + "\n\n"
        "حدود بين التصنيفات:\n"
        "- إنارة طافية داخل ممشى أو حديقة: parks. إنارة شارع عادي: street_lighting.\n"
        "- موية متجمعة بعد المطر، حتى لو في حفرة: rainwater. حفرة أو هبوط بدون موية: road_damage.\n"
        "- abandoned_vehicles للسيارة المتروكة أيام أو أسابيع فقط. سيارات واقفة وقت مناسبة أو زواج وسادة الطريق: other.\n"
        "- إزعاج وأصوات من ورشة أو محل أو جيران: other، إلا إذا ذكر مخالفة صحية أو تجارية للمحل.\n"
        "- حيوان ميت أو حيوانات ضالة: stray_animals حتى لو ذكر الشارع.\n\n"
        "أرجع الحقول التالية، بنموذج submit_report إذا كان متاح، أو JSON فقط بهذا الشكل:\n"
        '{"category_id": "...", "confidence": 0.0, "summary": "...", "summary_en": "..."}\n'
        "category_id: واحد من التصنيفات أعلاه. إذا البلاغ ما يدخل في أي واحد منها اختر other.\n"
        "confidence: رقم من 0 إلى 1 يعبّر عن ثقتك في التصنيف بعد ما فهمت المقصود. "
        "إذا التفريغ مشوّه لدرجة إنك تخمّن، خلها أقل من 0.5.\n"
        "summary: جملة واحدة قصيرة بعربية بسيطة واضحة تصف المشكلة والمكان إن ذُكر، كما قصدها المواطن. "
        "لا تضيف تفاصيل ما قالها.\n"
        "summary_en: نفس الجملة بالإنجليزية.\n\n"
        + (
            "مع البلاغ صورة صورها المواطن للمشكلة. اعتمد عليها في تحديد النوع، خصوصًا إذا الكلام قليل أو مشوّه. "
            "إذا الصورة ما توضح مشكلة بلدية، خل الثقة أقل من 0.5.\n\n" if has_image else ""
        )
        + (f"النص المفرغ:\n{text}" if text.strip() else "ما فيه كلام، الصورة بس.")
    )


def parse_json(content: str) -> dict:
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in model output")
    return json.loads(match.group(0))


def _why(exc: Exception) -> str:
    """One line on why an LLM call failed, including the API's own message when there is one."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}: {exc.response.text[:300]}"
    return f"{type(exc).__name__}: {exc}"


def to_classification(data: dict, text: str, method: str) -> Classification:
    cat_id = data.get("category_id", "other")
    if cat_id not in BY_ID:
        cat_id = "other"
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
    summary = str(data.get("summary") or text[:120])
    summary_en = str(data.get("summary_en") or "")
    return Classification(cat_id, confidence, summary, method, summary_en)


class LLMClassifier:
    """Any OpenAI-compatible endpoint: Ollama, vLLM, hosted APIs."""

    name = "llm"

    def __init__(self, base_url: str, model: str, api_key: str = "none", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.fallback = KeywordClassifier()

    def classify(self, text: str, image: bytes | None = None, media_type: str = "image/jpeg") -> Classification:
        prompt = build_prompt(text, image is not None)
        content = prompt
        if image is not None:
            data_url = f"data:{media_type};base64,{base64.b64encode(image).decode()}"
            content = [{"type": "image_url", "image_url": {"url": data_url}}, {"type": "text", "text": prompt}]
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": content}],
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = parse_json(resp.json()["choices"][0]["message"]["content"])
            return to_classification(data, text, f"{self.name}:{self.model}")
        except (httpx.HTTPError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            print(f"LLM call failed, using keywords instead. {_why(exc)}", flush=True)
            result = self.fallback.classify(text)
            result.method = "keywords (llm failed)"
            return result


# Claude answers by filling this form, so the reply is always the fields we need, never free text
REPORT_TOOL = {
    "name": "submit_report",
    "description": "Record the classified municipal report.",
    "input_schema": {
        "type": "object",
        "properties": {
            "category_id": {"type": "string", "enum": [c.id for c in CATEGORIES]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "summary": {"type": "string", "description": "One short, clear Arabic sentence describing the problem as the citizen meant it."},
            "summary_en": {"type": "string", "description": "The same sentence in English."},
        },
        "required": ["category_id", "confidence", "summary", "summary_en"],
    },
}


class ClaudeClassifier:
    """The Anthropic Messages API, answering through a forced tool call."""

    name = "claude"

    def __init__(self, api_key: str, model: str = "claude-haiku-5-5", timeout: float = 30.0,
                 base_url: str = "https://api.anthropic.com", attempts: int = 2):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self.attempts = attempts
        self.fallback = KeywordClassifier()

    def _call(self, content: list) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 1024,
                "tools": [REPORT_TOOL],
                "tool_choice": {"type": "tool", "name": REPORT_TOOL["name"]},
                "messages": [{"role": "user", "content": content}],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        blocks = resp.json()["content"]
        for b in blocks:
            if b.get("type") == "tool_use":
                return b["input"]
        # No form filled: fall back to any JSON in the text, and show what came back if there is none
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        try:
            return parse_json(text)
        except ValueError:
            raise ValueError(f"no tool call or JSON in model output: {text[:200]!r}")

    def classify(self, text: str, image: bytes | None = None, media_type: str = "image/jpeg") -> Classification:
        content = [{"type": "text", "text": build_prompt(text, image is not None)}]
        if image is not None:
            content.insert(0, {"type": "image", "source": {
                "type": "base64", "media_type": media_type, "data": base64.b64encode(image).decode()}})
        last = None
        for _ in range(self.attempts):
            try:
                return to_classification(self._call(content), text, f"{self.name}:{self.model}")
            except httpx.HTTPStatusError as exc:
                last = exc
                if exc.response.status_code < 500 and exc.response.status_code != 429:
                    break  # a bad request will not get better on a second try
            except (httpx.HTTPError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                last = exc
        print(f"Claude call failed, using keywords instead. {_why(last)}", flush=True)
        result = self.fallback.classify(text)
        result.method = "keywords (claude failed)"
        return result


def get_classifier():
    if os.getenv("ANTHROPIC_API_KEY"):
        return ClaudeClassifier(os.environ["ANTHROPIC_API_KEY"], os.getenv("LLM_MODEL", "claude-haiku-5-5"))
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL")
    if base_url and model:
        return LLMClassifier(base_url, model, os.getenv("LLM_API_KEY", "none"))
    return KeywordClassifier()
