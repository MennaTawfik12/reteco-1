import re

def strip_html(text):
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def identity(text):
    return text

def normalize_whitespace(text):
    return " ".join(str(text).split())