"""
webapp/preprocess.py
--------------------
Tiền xử lý văn bản tiếng Việt cho bài toán phân tích cảm xúc.

Các bước:
  1. Chuyển về chữ thường.
  2. Loại bỏ URL, email, số điện thoại.
  3. Chuẩn hoá dấu câu, khoảng trắng.
  4. Tách từ bằng underthesea nếu có, fallback split theo khoảng trắng.

Hàm công khai: clean_text(text) -> str
"""
from __future__ import annotations
import re
import unicodedata

try:  # tokenizer tiếng Việt (không bắt buộc)
    from underthesea import word_tokenize  # type: ignore
    _HAS_UTS = True
except Exception:  # pragma: no cover
    _HAS_UTS = False

# Regex dùng lại
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_PHONE_RE = re.compile(r"\b\d{9,11}\b")
_PUNCT_RE = re.compile(r"[^\wÀ-ỹà-ỹ\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def _normalize_unicode(text: str) -> str:
    """Chuẩn hoá Unicode NFC (các ký tự tiếng Việt về dạng tổ hợp chuẩn)."""
    return unicodedata.normalize("NFC", text)


def clean_text(text: str) -> str:
    """Làm sạch một chuỗi văn bản tiếng Việt."""
    if text is None:
        return ""
    text = str(text)
    text = _normalize_unicode(text)
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    # thay dấu câu bằng khoảng trắng để giữ ranh giới từ
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    if _HAS_UTS and text:
        try:
            text = word_tokenize(text, format="text")
        except Exception:
            pass
    return text


if __name__ == "__main__":  # demo
    samples = [
        "Nội dung cực kỳ bổ ích, cảm ơn bạn rất nhiều!!!",
        "Link xấu: http://spam.com, gọi 0909123456 nhé.",
        "Video này quá tệ 😡 unsub thôi",
    ]
    for s in samples:
        print(f"IN : {s}")
        print(f"OUT: {clean_text(s)}")
        print()
