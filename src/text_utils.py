import re
import unicodedata


def normalize_transcript(text: str) -> str:
    """Chuẩn hóa cơ bản cho file nhãn .wrd (NFC + gom khoảng trắng)."""
    text = unicodedata.normalize("NFC", str(text))
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_vi_eval(text: str, keep_tones: bool = True) -> str:
    """Chuẩn hóa tiếng Việt để đánh giá CER/WER đồng nhất."""
    text = unicodedata.normalize("NFC", str(text).lower())
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    if not keep_tones:
        text = unicodedata.normalize("NFD", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        text = unicodedata.normalize("NFC", text)
    return text
