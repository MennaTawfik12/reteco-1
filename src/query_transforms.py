import re

def strip_html(text):
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def identity(text):
    return text

def title_words(text, max_words=20):
    """First sentence of the post (HTML removed), cut to max_words words."""
    text = strip_html(text)
    first = re.split(r"(?<=[?.!])\s", text, maxsplit=1)[0]
    return " ".join(first.split()[:max_words])