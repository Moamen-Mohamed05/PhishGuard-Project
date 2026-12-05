
import re
import html
import unicodedata
from bs4 import BeautifulSoup


HEADER_RE = re.compile(
    r"^\s*date\s*:.*?"
    r"\s+from\s*:.*?"
    r"\s+message-id\s*:.*?\|\s*",
    re.IGNORECASE
)

EMAIL_RE = re.compile(
    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
)

URL_RE = re.compile(
    r'\b(?:https?://|www\.)[^\s<>"\']+',
    re.IGNORECASE
)

NUMBER_RE = re.compile(r'\b\d{5,}\b')

NAKED_DOMAIN_RE = re.compile(
    r'(?<![\w@.-])'
    r'(?:[A-Za-z0-9-]+\.)+'
    r'(?:com|net|org|edu|gov|info|biz|co|uk|eg)\b',
    re.IGNORECASE
)

LINK_INTENT_RE = re.compile(
    r'\b(?:'
    r'visit\s+(?:our|the)\s+(?:site|website|web\s+site)|'
    r'check\s+(?:our|the)\s+(?:site|website)|'
    r'our\s+(?:site|website)|'
    r'go\s+to|click|'
    r'follow\s+(?:this|the)\s+link|'
    r'website\s*:|url\s*:'
    r')\b',
    re.IGNORECASE
)


def replace_naked_urls(text):
    def replace_match(match):
        context = text[max(0, match.start() - 100):match.start()]
        intents = list(LINK_INTENT_RE.finditer(context))

        if not intents:
            return match.group(0)

        trailing = context[intents[-1].end():]

        if re.search(
            r'\bURL\b|\(c\)|©|\bcopyright\b',
            trailing,
            re.IGNORECASE
        ):
            return match.group(0)

        return " URL "

    return NAKED_DOMAIN_RE.sub(replace_match, text)


def clean_text(text, dataset_source=None, max_chars=17041):
    if text is None:
        return ""

    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)

    text = "".join(
        char for char in text
        if unicodedata.category(char) not in ["Cf", "Cs"]
        or char in "\n\t"
    )

    text = re.sub(r'\s+', ' ', text).strip()

    text = BeautifulSoup(
        text,
        "html.parser"
    ).get_text(separator=" ")

    text = re.sub(r'\s+', ' ', text).strip()

    # Match the confirmed header format
    # For training reproduction, pass the original source.
    # For new incoming emails, strict matching is used.
    if dataset_source is None or dataset_source == "SpamAssasin":
        text = HEADER_RE.sub("", text, count=1)

    # Replace emails, URLs, and long numbers
    text = EMAIL_RE.sub(" EMAILADDR ", text)
    text = URL_RE.sub(" URL ", text)
    text = NUMBER_RE.sub(" NUM ", text)

    text = replace_naked_urls(text)

    # Text normalization
    text = text.lower()
    text = re.sub(r"[^\w\s!$%]", " ", text)
    text = re.sub(r"_+", " ", text)
    text = re.sub(r'\s+', ' ', text).strip()

    # Maximum text length
    text = text[:max_chars]

    return text
