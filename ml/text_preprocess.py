"""Text preprocessing shared by TRAINING (prepare_datasets.py) and INFERENCE (message_prediction.py).
There is exactly one implementation, so the two can never drift apart. Idempotent: preprocess(preprocess(x)) == preprocess(x).
Design: keeps digits, currency symbols and '!' (OTP/money cues); masks URLs, e-mail addresses and phone numbers (also removes personal data)."""
import html, re

VERSION = "v1"
MAX_CHARS = 5000
URL_RE = re.compile(r"(?i)(?:https?://|www\.)\S+|\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly|rb\.gy|is\.gd|ow\.ly|share\.google|forms\.gle)/\S*")
EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
PHONE_RE = re.compile(r"(?<![\w])\+?\d[\d\s().\-]{8,}\d(?![\w])")
TAG_RE = re.compile(r"<[^>]{0,500}>")
WS_RE = re.compile(r"\s+")
TOKEN_PATTERN = r"(?u)\b\w+\b|[$£€₹!%]"   # used by the TF-IDF vectorizer: words, numbers, currency symbols, '!' and '%'


def preprocess(text):
    t = (text or "")[:MAX_CHARS * 2]
    t = html.unescape(TAG_RE.sub(" ", t))
    t = t[:MAX_CHARS].lower()
    t = URL_RE.sub(" urltoken ", t)
    t = EMAIL_RE.sub(" emailtoken ", t)
    t = PHONE_RE.sub(" phonetoken ", t)
    return WS_RE.sub(" ", t).strip()


def near_key(clean):
    """Key for near-duplicate removal: templated spam that differs only in numbers collapses to one record."""
    return re.sub(r"\d+", "0", clean)
