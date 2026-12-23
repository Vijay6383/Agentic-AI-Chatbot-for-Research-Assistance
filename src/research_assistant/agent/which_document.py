"""Which documents a person means who asks for a summary or a comparison: how the names of files are
told to the model and recognized, what is asked when it is not clear, and what the answer means."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select

from research_assistant.agent.prompts import STILL_PROCESSING, without_marks
from research_assistant.agent.sanitize import sanitize
from research_assistant.agent.whole_document import KINDS
from research_assistant.db.models import Document, DocumentStatus
from research_assistant.db.session import session_scope
from research_assistant.documents.detect import KNOWN_ENDINGS
from research_assistant.summaries.replies import DOCUMENT_DELETED

MAX_COMPARED = 3
MAX_NAMES = 10  # that the model is told, and that a person is shown to choose from
TOLD_CHARS = 60

TOO_MANY = "I can compare at most three documents at once."
WHICH_ONE = "Which document do you mean?"
WHICH_ONES = "Which documents do you mean?"  # for a comparison: the answer is for the model


@dataclass(frozen=True)
class Named:
    """A document that can be meant."""

    id: UUID
    filename: str
    is_ready: bool


def documents_to_choose(user_id: UUID, document_ids: list[UUID] | None) -> list[Named]:
    """The person's documents, or those of them that are ticked, the newest first."""
    statuses = (DocumentStatus.READY, DocumentStatus.QUEUED, DocumentStatus.PROCESSING)
    query = select(Document.id, Document.filename, Document.status).where(
        Document.user_id == user_id, Document.status.in_(statuses)
    )
    if document_ids is not None:
        query = query.where(Document.id.in_(document_ids))
    with session_scope() as session:
        rows = session.execute(query.order_by(Document.created_at.desc(), Document.id)).all()
    return [Named(row.id, row.filename, row.status == DocumentStatus.READY) for row in rows]


def names_to_tell(documents: list[Named]) -> list[str]:
    """What the model is told of them, so that it can name the one that the person describes.
    Those that are not ready can't be summarized yet, so it does not hear of them. A long name is
    cut when what is left still means this document and no other."""
    ready = [document for document in documents if document.is_ready]
    told = []
    for document in ready[:MAX_NAMES]:
        cut = document.filename[:TOLD_CHARS]
        told.append(cut if _fitting(cut, documents) == [document] else document.filename)
    return told


def choose(documents: list[Named], names: list[str]) -> list[Named] | str:
    """The documents that are meant by these names, or what to say when that is not clear. One that
    is still processed can be meant too, and most likely is when it was added a moment ago."""
    names = list(dict.fromkeys(name for name in names if name.strip()))
    if len(names) > MAX_COMPARED:
        return TOO_MANY
    if not any(document.is_ready for document in documents):
        return STILL_PROCESSING if documents else DOCUMENT_DELETED
    chosen: list[Named] = []
    for name in names or [""]:
        fitting = _fitting(name, documents)
        if not fitting and len(documents) == 1 and len(names) < 2:
            fitting = documents
        if len(fitting) != 1:
            return which_one(fitting or documents, WHICH_ONES if len(names) > 1 else WHICH_ONE)
        if not fitting[0].is_ready:
            return STILL_PROCESSING
        chosen += [document for document in fitting if document not in chosen]
    return chosen


def which_one(documents: list[Named], asked: str = WHICH_ONE) -> str:
    """The question which of these documents is meant. ``meant_by`` reads the answer to it."""
    shown = [
        f"- {shown_name(d.filename)}" + (" (still being processed)" if not d.is_ready else "")
        for d in documents[:MAX_NAMES]
    ]
    return "\n".join([asked, "", *shown])


def _fitting(name: str, documents: list[Named]) -> list[Named]:
    """The documents with this name; when there are none, those whose name contains it."""
    return _with_this_name(name, documents) or _containing(name, documents)


def _with_this_name(name: str, documents: list[Named]) -> list[Named]:
    """The documents with this very name, as the model reads it; when there are none, with the
    same name but for case and spaces, then the ending, and then everything but its letters."""
    same: list[Callable[[str], str]] = [without_marks, _plain, _without_ending, _only_letters]
    for form in same:
        if form(name) and (found := [d for d in documents if form(d.filename) == form(name)]):
            return found
    return []


def _containing(name: str, documents: list[Named]) -> list[Named]:
    part, letters = _without_ending(name), _only_letters(name)
    if not part:
        return []
    found = [d for d in documents if part in _plain(d.filename)]
    if not found and letters:  # "library handbook" for "library-handbook.md"
        found = [d for d in documents if letters in _only_letters(d.filename)]
    return found


def _plain(name: str) -> str:
    """Without case and spaces, and with one form for each letter (a Mac writes "é" as two) and
    for every dash."""
    letters = unicodedata.normalize("NFKC", without_marks(name).casefold())
    letters = "".join("-" if unicodedata.category(c) == "Pd" else c for c in letters)
    return "".join(letters.split())


def _without_ending(name: str) -> str:
    plain = _plain(name)
    return next((plain.removesuffix(e) for e in KNOWN_ENDINGS if plain.endswith(e)), plain)


def _only_letters(name: str) -> str:
    """The letters and digits of a name without its ending."""
    return "".join(c for c in _without_ending(name) if c.isalnum())


def shown_name(filename: str) -> str:
    """A file name in an answer. Somebody else may have chosen it, so it stands there as code,
    where nothing is Markdown."""
    return sanitize("`" + " ".join(filename.replace("`", "'").split()) + "`", ())


# ---- the answer to the question ------------------------------------------------------------------

LONGEST_ANSWER = 300  # characters; a file name has at most 200
_LISTED = re.compile(r"^- (`[^`]*`)", re.MULTILINE)
_PUNCTUATION = " \t\n.,;:!?()[]#*-\"'`\u2018\u2019\u201c\u201d\u201e\u00ab\u00bb\u2013\u2014"

# These stand around the name in an answer: "I mean the garden file, please".
_AROUND = frozenset(
    "the this that my our a i mean meant think just its it's is it no yes oh sorry please thanks "
    "document doc file one called named number".split()
)
_KINDS = frozenset(KINDS)  # "the garden report", when it is called garden.md
_MOST_AROUND = 8  # on each side; each one more is a beginning or an end more to look at
# Words of other answers. A name can hold them, but such an answer does not mean it.
_OTHER_ANSWERS = _AROUND | frozenset(
    "all any both each either every everything neither none nothing other another same new newest "
    "latest old oldest recent big small long short ok okay yeah nope not never mind nevermind stop "
    "cancel wait maybe sure hi hello hey you thank what which why who how when where do don't know "
    "idea and or of them".split()
)
_PLACES = {
    word: place
    for place, words in enumerate(
        ("first", "second two", "third three", "fourth four", "fifth five", "sixth six",
         "seventh seven", "eighth eight", "ninth nine", "tenth ten"), start=1,
    )
    for word in words.split()
}  # fmt: skip


def meant_by(answer: str, asked: str, documents: list[Named]) -> list[Named] | None:
    """The documents that a person means who was ``asked`` which one they mean, or None when they
    say anything else than a document. An empty list: the one they mean has gone since."""
    if not asked.startswith(WHICH_ONE) or len(answer) > LONGEST_ANSWER:
        return None
    now = {shown_name(document.filename): document for document in documents}
    gone = UUID(int=0)
    shown = [now.get(n) or Named(gone, n.strip("`"), False) for n in _LISTED.findall(asked)]
    others = [document for document in documents if document not in shown]
    found = _said(_phrases(answer), shown, others)
    return [document for document in found if document.id != gone] if found else None


def _said(phrases: list[str], shown: list[Named], others: list[Named]) -> list[Named]:
    """A whole name comes first, then a place in the list, and then a part of a name."""
    for phrase in phrases:
        if found := _with_this_name(phrase, [*shown, *others]):
            return found
    for phrase in phrases:
        if place := _place(phrase, len(shown)):
            return [shown[place - 1]]
    for documents in (shown, others):
        for phrase in phrases:
            if found := _with_this_part(phrase, documents):
                return found
    return []


def _phrases(answer: str) -> list[str]:
    """What can be the name in this answer: all of it, and then with fewer and fewer of the words
    around it, because these can belong to the name."""
    words = answer.split()
    first = _count_around(words)
    last = len(words) - _count_around(words[::-1])
    parts = [words[i:j] for i in range(first + 1) for j in range(last, len(words) + 1) if i < j]
    parts.sort(key=len, reverse=True)
    texts = [
        text for part in parts for text in (" ".join(part), " ".join(part).strip(_PUNCTUATION))
    ]
    return list(dict.fromkeys(text for text in texts if text))


def _count_around(words: list[str]) -> int:
    """How many of these words, from the first on, can be left out."""
    can_go = [not word or word in _AROUND | _KINDS for word in map(_bare, words[:_MOST_AROUND])]
    return [*can_go, False].index(False)


def _bare(word: str) -> str:
    return word.casefold().replace("\u2019", "'").strip(_PUNCTUATION)


def _place(phrase: str, count: int) -> int | None:
    """The place in a list of so many that these words name, from 1 on."""
    word = _bare(phrase)
    number = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?", word)
    place = count if word == "last" else int(number[1]) if number else _PLACES.get(word, 0)
    return place if 1 <= place <= count else None


def _with_this_part(phrase: str, documents: list[Named]) -> list[Named]:
    """The documents whose name contains the phrase, unless that is an accident: "the article" is
    not in "particles.pdf", nor "to me" in "customer.pdf"."""
    if all(_bare(word) in _OTHER_ANSWERS for word in phrase.split()):
        return []
    said = _words(phrase)
    return [
        document
        for document in _containing(phrase, documents)
        if _is_no_accident(said, _words(document.filename))
    ]


def _is_no_accident(said: list[str], of_name: list[str]) -> bool:
    if len(said) == 1 and len(said[0]) > 3 and said[0] not in _KINDS:
        return True  # "book" for the handbook
    if len(said) == 1:
        return said[0] in of_name
    # "birds 2021" for "birds-2021.pdf", and for "birds2021.pdf"
    return all(_begins(word, of_name) for word in said) or _begins("".join(said), of_name)


def _begins(part: str, of_name: list[str]) -> bool:
    return any(word.startswith(part) for word in of_name)


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
