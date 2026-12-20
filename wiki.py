"""
wiki.py -- look a topic up on Wikipedia and boil it down to one short answer.

Used by the /learn command in chat.py. Only the standard library is needed.

Steps for one lookup:
    1. Search Wikipedia for the topic you typed (the "search" API) -> a few article titles.
    2. For each title, fetch the article's short summary (the "summary" API).
    3. Skip missing and "disambiguation" pages ("Mercury may refer to...").
    4. Keep only the first sentence, cleaned up so the tiny model can read it:
       no (bracketed asides), no [1] citation marks, plain ASCII, short.

This only ever makes read-only GET requests, one lookup at a time, when you ask.
"""

import json
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

# Wikimedia asks every program to identify itself, and blocks anonymous clients.
# Replace the text in brackets with your own contact (an email or a project URL).
USER_AGENT = "TinySLM-learn/1.0 (educational project; contact: <your email here>)"

SEARCH_URL = "https://en.wikipedia.org/w/api.php"
SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
TIMEOUT_SECONDS = 10

# The model's context window is only 128 characters, so short answers train best.
# Longer first sentences are trimmed at a comma or semicolon (check the preview!).
MAX_ANSWER_CHARS = 200


class WikiError(Exception):
    """Something went wrong during a lookup. The message is safe to show to the user."""


# --------------------------------------------------------------------- network
def _get_json(url):
    """GET a URL and parse the JSON. Returns None for 404 ("no such page")."""
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:            # must come before URLError (it is a subclass)
        if e.code == 404:
            return None
        raise WikiError(f"Wikipedia answered with an error (HTTP {e.code}). Try again later.") from e
    except (urllib.error.URLError, OSError) as e:  # no internet, DNS failure, timeout...
        raise WikiError("Could not reach Wikipedia. Check your internet connection.") from e
    except ValueError as e:                        # bad JSON or bad text encoding
        raise WikiError("Wikipedia sent a reply I could not read.") from e


def search_titles(topic, limit=3):
    """Return up to `limit` article titles that best match `topic`."""
    params = urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": topic,
        "srlimit": limit, "srnamespace": 0, "format": "json",
    })
    data = _get_json(f"{SEARCH_URL}?{params}") or {}
    hits = data.get("query", {}).get("search", [])
    return [hit["title"] for hit in hits if isinstance(hit, dict) and hit.get("title")]


def fetch_summary(title):
    """Return {"type", "title", "extract"} for an article, or None if it does not exist."""
    slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
    data = _get_json(SUMMARY_URL + slug)
    if not isinstance(data, dict):
        return None
    return {
        "type": data.get("type", ""),
        "title": data.get("title", title),
        "extract": data.get("extract", "") or "",
    }


# ---------------------------------------------------------------- text cleanup
_PUNCTUATION = {
    "\u2013": "-", "\u2014": "-", "\u2212": "-",      # en dash, em dash, minus sign
    "\u2018": "'", "\u2019": "'",                     # curly single quotes
    "\u201c": '"', "\u201d": '"',                     # curly double quotes
    "\u2026": "...", "\u00a0": " ",                   # ellipsis, non-breaking space
}

# A sentence ends at . ! or ? after a lowercase letter, digit or closing quote/bracket,
# followed by a space and a capital letter. Requiring that kind of character before the
# full stop avoids splitting "U.S. Army" in the middle.
_SENTENCE_END = re.compile(r"(?<=[a-z0-9\"')][.!?])\s+(?=[A-Z0-9\"'])")


def to_ascii(text):
    """Swap fancy punctuation for plain ASCII and strip accents (u-with-umlaut becomes plain u)."""
    for fancy, plain in _PUNCTUATION.items():
        text = text.replace(fancy, plain)
    text = unicodedata.normalize("NFKD", text)       # splits "u-with-umlaut" into "u" + accent
    return text.encode("ascii", "ignore").decode("ascii")


def strip_brackets(text):
    """Remove (parenthetical asides) and [1] citation marks."""
    previous = None
    while previous != text:                          # repeat so nested brackets disappear too
        previous = text
        text = re.sub(r"\s*\([^()]*\)", "", text)
    return re.sub(r"\s*\[[^\]]*\]", "", text)


def _shorten(sentence, max_chars):
    """Cut a long sentence at a natural pause (a comma or semicolon) before max_chars."""
    cut = sentence[:max_chars]
    for pause in (", ", "; ", " - "):
        i = cut.rfind(pause)
        if i >= max_chars * 0.5:                     # do not cut too early
            return cut[:i].rstrip(" ,;-") + "."
    i = cut.rfind(" ")
    return (cut[:i] if i > 0 else cut).rstrip(" ,;-") + "..."


def first_sentence(text, max_chars=MAX_ANSWER_CHARS):
    """The cleaned-up first sentence of `text`, shortened to at most about max_chars."""
    text = " ".join(to_ascii(strip_brackets(text)).split())
    if not text:
        return ""
    sentence = _SENTENCE_END.split(text, maxsplit=1)[0]
    if len(sentence) > max_chars:
        sentence = _shorten(sentence, max_chars)
    return sentence


# ---------------------------------------------------------------------- lookup
def lookup(topic, max_chars=MAX_ANSWER_CHARS):
    """Search Wikipedia for `topic`. Returns (article_title, one_sentence_answer).

    Raises WikiError with a friendly message if nothing usable is found.
    """
    topic = " ".join(topic.split())
    if not topic:
        raise WikiError("Give me a topic, for example:  /learn black holes")

    titles = search_titles(topic)
    if not titles:
        raise WikiError(f"Wikipedia has no results for '{topic}'.")

    for title in titles:
        page = fetch_summary(title)
        if not page or page["type"] == "disambiguation":
            continue                                  # try the next-best search result
        answer = first_sentence(page["extract"], max_chars)
        if answer:
            return to_ascii(page["title"]), answer

    raise WikiError(f"Found only missing or ambiguous pages for '{topic}'. Try a more specific topic.")
