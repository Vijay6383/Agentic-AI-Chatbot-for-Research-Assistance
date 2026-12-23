"""Searching the web with Tavily, and writing the query for it.

The query leaves this computer. So the model that writes it sees nothing but what the person
typed: no document, and no earlier answer either, because an answer quotes documents.
"""

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import SecretStr

from research_assistant.errors import safe_reason

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 10.0
MAX_RESULTS = 5
MAX_QUERY_CHARS = 300
_MAX_REPLY_BYTES = 2_000_000
_MAX_ADDRESS_CHARS = 2000
# What the model reads to write a query: the newest messages, each of the earlier ones cut.
_MAX_CHAT_CHARS = 6000
_MAX_EARLIER_CHARS = 1000

# Control characters, and those that turn the direction of the text around them.
_INVISIBLE = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff\ud800-\udfff]"
)

QUERY_PROMPT = f"""\
Write a query for a web search engine that finds the answer to the question below. Earlier \
messages of the same person, if there are any, only show what the question is about.
Reply with the query alone: one line, at most {MAX_QUERY_CHARS} characters, in the language of \
the question, without quotation marks and without an explanation. Add no date or year that the \
person did not write."""


class WebSearchFailed(Exception):
    """The web search gave nothing usable. Why stands in the log, without the query or the key."""

    def __init__(self) -> None:
        super().__init__("the web search failed")


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    text: str


class WebSearch:
    """Tavily's search."""

    def __init__(self, key: SecretStr, base_url: str = "https://api.tavily.com") -> None:
        self._key = key
        self._address = f"{base_url}/search"

    def search(self, query: str) -> list[WebResult]:
        """At most five pages with a web address; raises ``WebSearchFailed``."""
        try:
            return _results(json.loads(self._reply(query)))
        except (httpx.HTTPError, ValueError) as error:
            logger.warning("The web search failed (%s)", safe_reason(error))
            raise WebSearchFailed from None

    def _reply(self, query: str) -> bytes:
        ends = time.monotonic() + TIMEOUT_SECONDS
        # The key goes in the header: an address can end up in a log or an error.
        headers = {"Authorization": f"Bearer {self._key.get_secret_value()}"}
        body = {"query": query, "max_results": MAX_RESULTS}
        with (
            httpx.Client(timeout=TIMEOUT_SECONDS, follow_redirects=False) as client,
            client.stream("POST", self._address, headers=headers, json=body) as response,
        ):
            if response.status_code != 200:
                logger.warning("The web search service answered %d", response.status_code)
                raise ValueError("not a good answer")
            reply = b""
            for piece in response.iter_bytes():
                reply += piece
                if len(reply) > _MAX_REPLY_BYTES or time.monotonic() > ends:
                    raise ValueError("too long or too slow")
            return reply


def _results(reply: Any) -> list[WebResult]:
    entries = reply.get("results") if isinstance(reply, dict) else None
    if not isinstance(entries, list):
        raise ValueError("not a list of results")
    found: dict[str, WebResult] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        url, text = entry.get("url"), _clean(entry.get("content"))
        if isinstance(url, str) and _is_web_address(url) and text and url not in found:
            title = " ".join(_clean(entry.get("title")).split())
            found[url] = WebResult(title[:300] or url, url, text)
    return list(found.values())[:MAX_RESULTS]


def _clean(value: object) -> str:
    return _INVISIBLE.sub("", value).strip() if isinstance(value, str) else ""


def _is_web_address(url: str) -> bool:
    if len(url) > _MAX_ADDRESS_CHARS or not url.isprintable() or " " in url:
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(host) and parts.username is None


def write_web_query(llm: BaseChatModel, user_messages: list[str]) -> str:
    """One line for the web search, written from the person's own messages of this chat (the last
    one is the question). Give it nothing else: what it returns is sent to another company."""
    *earlier, question = user_messages
    messages = [question]
    room = _MAX_CHAT_CHARS - len(question)
    for message in reversed(earlier):
        message = message[:_MAX_EARLIER_CHARS]
        room -= len(message)
        if room < 0:
            break
        messages.insert(0, message)
    # Not a numbered list: a model may go on with it instead of writing the query.
    before = "".join(f"- {' '.join(text.split())}\n" for text in messages[:-1])
    chat = f"Question to search for:\n{question}\n\nSearch query:"
    if before:
        chat = f"Earlier messages:\n{before}\n{chat}"
    reply = llm.invoke([SystemMessage(QUERY_PROMPT), HumanMessage(chat)])
    for line in [*reply.text.splitlines(), " ".join(question.split())]:
        query = " ".join(_INVISIBLE.sub("", line).split())
        query = re.sub(r"(?i)^(?:search )?query: ?", "", query).strip("\"'`*“”„«» ")
        if query and not query.endswith(":"):  # that is a heading
            return query[:MAX_QUERY_CHARS].rstrip()
    return question[:MAX_QUERY_CHARS]
