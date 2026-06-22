import re
import unicodedata


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def remove_headers_footers(text: str) -> str:
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if re.match(r"^Page\s+\d+\s*(sur|/|de)\s*\d+", stripped, re.IGNORECASE):
            continue
        if re.match(r"^\d+\s*/\s*\d+$", stripped):
            continue
        if len(stripped) < 3 and stripped.isdigit():
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def clean_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_special_chars(text: str) -> str:
    text = re.sub(r"[•●■□▪▸►▶◆◇]", "- ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def preprocess(text: str) -> str:
    text = normalize_unicode(text)
    text = remove_headers_footers(text)
    text = remove_special_chars(text)
    text = clean_whitespace(text)
    return text
