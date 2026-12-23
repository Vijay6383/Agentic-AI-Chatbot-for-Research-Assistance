"""How an answer is drawn: its Markdown as Markdown, and its blocks of code apart from it.

An answer that is ``done``, or still arriving, is the only text of a model that Markdown may read.
The API has made it safe for that (``agent/sanitize.py``): it has no images, no HTML, and no links
but those to web pages that were found. Inside a block of code only images are broken up, so
code never goes to ``st.markdown``: a link in it could be clicked there, and Streamlit draws a
``mermaid`` block as a diagram, which can load a picture from any address. ``st.code`` does
neither. That is also why ``st.write_stream``, which reads all of a text as Markdown, is not used.
"""

import re
from dataclasses import dataclass

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

# ---- a copy of ``split_code`` in agent/sanitize.py -------------------------------------------
# The screen runs without the package. A test holds that both split every text in the same way.

_OPENS = re.compile(r"[ \t]*(?P<mark>`{3,}+|~{3,}+)(?P<name>[^`\n]*)")
_LINE = re.compile(r"[^\n]*\n|[^\n]+")


def _closes(line: str, mark: str) -> bool:
    line = line.strip(" \t")
    return len(line) >= len(mark) and not line.strip(mark[0])


@dataclass(frozen=True)
class Piece:
    raw: str  # as it is written, with its fences
    code: str | None = None  # what stands between the fences; None for ordinary text
    language: str = ""


def split_code(text: str) -> list[Piece]:
    """The text in order, as ordinary text and blocks of code."""
    pieces: list[Piece] = []
    lines: list[str] = []
    opened: re.Match[str] | None = None

    def end_piece(closed: bool = False) -> None:
        raw = "".join(lines)
        if opened is not None:
            code = "".join(lines[1 : -1 if closed else None]).removesuffix("\n")
            pieces.append(Piece(raw, code, (opened["name"].split() or [""])[0]))
        elif lines:
            pieces.append(Piece(raw))
        lines.clear()

    for line in _LINE.findall(text):
        content = line.removesuffix("\n")
        if opened is not None:
            lines.append(line)
            if _closes(content, opened["mark"]):
                end_piece(closed=True)
                opened = None
        elif opens := _OPENS.fullmatch(content):
            end_piece()
            opened = opens
            lines.append(line)
        else:
            lines.append(line)
    end_piece()
    return pieces


# ---- drawing -----------------------------------------------------------------------------------


_NOTHING = Piece("")


class AnswerPlace:
    """The place of one answer on the screen. ``draw`` can be called again and again with more of
    the text: only the pieces that have changed are sent to the browser."""

    def __init__(self) -> None:
        self._area = st.container()
        self._drawn: list[tuple[DeltaGenerator, Piece]] = []

    def draw(self, text: str) -> None:
        # A piece of nothing but line breaks between two blocks of code would only take up room.
        pieces = [p for p in split_code(text) if p.code is not None or p.raw.strip()]
        for number, piece in enumerate(pieces):
            if number == len(self._drawn):
                self._drawn.append((self._area.empty(), _NOTHING))
            place, before = self._drawn[number]
            if piece == before:
                continue
            if piece.code is None:
                place.markdown(piece.raw)
            else:
                place.code(piece.code, language=piece.language or None)
            self._drawn[number] = (place, piece)
        for number in range(len(pieces), len(self._drawn)):
            place, before = self._drawn[number]
            if before != _NOTHING:
                place.empty()
            self._drawn[number] = (place, _NOTHING)
