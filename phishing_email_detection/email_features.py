import re
from urllib.parse import urlparse

URL_PATTERN = re.compile(r"https?://[^\s<>\"]+|www\.[^\s<>\"]+", re.IGNORECASE)

SUSPICIOUS_KEYWORDS = [
    "verify", "urgent", "suspended", "password", "account blocked",
    "claim", "winner", "prize", "payment failed", "confirm your details",
    "click here", "immediately", "bank details", "unlock your account",
    "limited time", "security alert", "unusual activity"
]

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd"}

def extract_urls(text):
    """Return URLs found in an email."""
    return URL_PATTERN.findall(text or "")

def analyze_email(text):
    """Extract simple, explainable indicators from email text and URLs."""
    text = text or ""
    lower_text = text.lower()
    urls = extract_urls(text)

    matched_keywords = [word for word in SUSPICIOUS_KEYWORDS if word in lower_text]
    suspicious_url_count = 0
    http_url_count = 0
    shortened_url_count = 0
    ip_url_count = 0

    for raw_url in urls:
        candidate = raw_url if raw_url.lower().startswith(("http://", "https://")) else "http://" + raw_url
        parsed = urlparse(candidate)
        host = (parsed.hostname or "").lower()

        if parsed.scheme == "http":
            http_url_count += 1
        if host in SHORTENERS:
            shortened_url_count += 1
        if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
            ip_url_count += 1
        if host in SHORTENERS or re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
            suspicious_url_count += 1

    return {
        "urls": urls,
        "url_count": len(urls),
        "matched_keywords": matched_keywords,
        "keyword_count": len(matched_keywords),
        "http_url_count": http_url_count,
        "shortened_url_count": shortened_url_count,
        "ip_url_count": ip_url_count,
        "suspicious_url_count": suspicious_url_count,
    }

def build_model_text(text):
    """Append feature tokens so the text classifier can learn from URL/keyword indicators."""
    info = analyze_email(text)
    tokens = [
        f"URLCOUNT_{min(info['url_count'], 5)}",
        f"KEYWORDCOUNT_{min(info['keyword_count'], 5)}",
        f"HTTPURLCOUNT_{min(info['http_url_count'], 5)}",
        f"SHORTURLCOUNT_{min(info['shortened_url_count'], 3)}",
        f"IPURLCOUNT_{min(info['ip_url_count'], 3)}",
    ]
    tokens.extend("KEYWORD_" + re.sub(r"\s+", "_", k.upper()) for k in info["matched_keywords"])
    return (text or "") + " " + " ".join(tokens)
