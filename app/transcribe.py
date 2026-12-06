"""Speech to text.

Default is faster-whisper with large-v3. Set WHISPER_MODEL to a smaller size (e.g. "small") on a laptop
without a GPU, or to a local path when the Najdi fine-tuned model is ready.
"""

import os
from pathlib import Path

DIALECT_PROMPT = (
    "بلاغ للبلدية باللهجة السعودية: الماصورة تخرخر مويه، فيه حفرة في الشارع، "
    "عمود الإنارة طافي، الحاوية مليانة زبالة، الرصيف مكسور، فيه قطو ميت، كلاب ضالة، "
    "المطب انكسر، البيارة طافحة، المراجيح مكسورة، البقالة تبيع أغراض منتهية الصلاحية."
)


class WhisperTranscriber:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("WHISPER_MODEL", "large-v3")
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            device = os.getenv("WHISPER_DEVICE", "auto")
            compute = os.getenv("WHISPER_COMPUTE", "default")
            self._model = WhisperModel(self.model_name, device=device, compute_type=compute)
        return self._model

    def transcribe(self, audio_path: Path, language: str | None = "ar") -> str:
        """language=None lets Whisper detect it, for people speaking English, Urdu, Tagalog and so on."""
        # A short prompt in dialect with municipal words nudges Whisper toward Saudi spelling and vocabulary
        prompt = os.getenv("WHISPER_PROMPT", DIALECT_PROMPT) if language == "ar" else None
        segments, _ = self._load().transcribe(
            str(audio_path), language=language, beam_size=5, vad_filter=True, initial_prompt=prompt
        )
        return " ".join(s.text.strip() for s in segments).strip()


class FixedTranscriber:
    """Returns preset text. Used in tests and when running the demo without a speech model."""

    def __init__(self, text: str = ""):
        self.text = text

    def transcribe(self, audio_path: Path, language: str | None = "ar") -> str:
        return self.text
