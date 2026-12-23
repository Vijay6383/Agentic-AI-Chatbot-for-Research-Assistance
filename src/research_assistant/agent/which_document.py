"""Which documents a person means who asks for a summary or a comparison: how the names of files are
told to the model and recognized, what is asked when it is not clear, and what the answer means."""

import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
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

    @cached_property
    def forms(self) -> tuple[str, ...]:
        return _forms(self.filename)

    @cached_property
    def words(self) -> list[str]:
        return _words(self.filename)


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
        f"{place}. {shown_name(d.filename)}" + ("" if d.is_ready else " (still being processed)")
        for place, d in enumerate(documents[:MAX_NAMES], start=1)
    ]
    if more := len(documents) - len(shown):
        shown += ["", f"... and {more} more. You can also write the name."]
    return "\n".join([asked, "", *shown])


def _fitting(name: str, documents: list[Named]) -> list[Named]:
    """The documents with this name; when there are none, those whose name contains it."""
    return _with_this_name(name, documents) or _containing(name, documents)


def _with_this_name(name: str, documents: list[Named]) -> list[Named]:
    for number, form in enumerate(_forms(name)):
        if form and (found := [d for d in documents if d.forms[number] == form]):
            return found
    return []


def _forms(name: str) -> tuple[str, ...]:
    """The name as the model reads it; then without regard to case and spaces, and with one form
    for each letter (a Mac writes "é" as two) and for every dash; then without its ending; and then
    only its letters and digits. Names are the same when one of these is, and the first counts."""
    told = without_marks(name)
    letters = unicodedata.normalize("NFKC", told.casefold())
    letters = "".join("-" if unicodedata.category(c) == "Pd" else c for c in letters)
    plain = "".join(letters.split())
    without_ending = plain.removesuffix(_ending(plain))
    return told, plain, without_ending, "".join(c for c in without_ending if c.isalnum())


def _ending(name: str) -> str:
    return next((ending for ending in KNOWN_ENDINGS if name.casefold().endswith(ending)), "")


def _containing(name: str, documents: list[Named], *, whole: bool = False) -> list[Named]:
    """The documents with this part in their name. "Later" is not in "collateral.pdf": each word
    has to begin where one begins in the name. A number is a whole one, and with ``whole`` the
    last word is too."""
    name = name.strip()
    said = _words(name[: len(name) - len(_ending(name))])
    if not said:
        return []
    part, offsets = "".join(said), list(accumulate(map(len, said[:-1]), initial=0))
    whole = whole or part[-1].isdigit()

    def holds(words: list[str]) -> bool:
        text, begins = "".join(words), set(accumulate(map(len, words), initial=0))
        return any(
            text.startswith(part, at)
            and begins.issuperset(at + offset for offset in offsets)
            and (not whole or at + len(part) in begins)
            for at in begins
        )

    return [document for document in documents if holds(document.words)]


def _words(name: str) -> list[str]:
    """The words and numbers in a name, in small letters: "LibraryHandbook2024" has three. Where a
    script has no spaces between its words, each letter counts as one."""
    text = unicodedata.normalize("NFKC", without_marks(name).replace("(ref. ", "("))
    spaced = []
    for before, letter, after in zip(f" {text}", text, f"{text[1:]} ", strict=False):
        is_new = (
            letter.isdigit() != before.isdigit()
            or (letter.isupper() and (before.islower() or after.islower()))
            or unicodedata.east_asian_width(letter) in "WF"
        )
        spaced.append(" " * is_new + (letter if letter.isalnum() else " "))
    return "".join(spaced).casefold().split()


def shown_name(filename: str) -> str:
    """A file name in an answer. Somebody else may have chosen it, so it stands there as code,
    where nothing is Markdown."""
    return sanitize("`" + " ".join(filename.replace("`", "'").split()) + "`", ())


# ---- the answer to the question ------------------------------------------------------------------

LONGEST_ANSWER = 300  # characters; a file name has at most 200
_LISTED = re.compile(r"^\d+\. (`[^`]*`)", re.MULTILINE)
_PUNCTUATION = " \t\n.,;:!?()[]#*-\"'`\u2018\u2019\u201c\u201d\u201e\u00ab\u00bb\u2013\u2014"

# These stand around the name in an answer: "I mean the garden file, please".
_AROUND = frozenset(
    "the this that my our a i mean meant think just its it's is it no yes oh ok okay sorry maybe "
    "then please thanks document doc file one called named number".split()
)
_KINDS = frozenset(KINDS)  # "the garden report", when it is called garden.md
# Words of other answers. A name can hold them, but such an answer does not mean it.
_OTHER_ANSWERS = _AROUND | frozenset(
    "all any both each either every everything neither none nothing other another same new newest "
    "latest old oldest recent big small long short yeah nope not never mind nevermind stop "
    "cancel wait sure hi hello hey you thank what which why who how when where do don't know "
    "idea and or of them".split()
)
_NUMBERS = {
    word: number
    for number, word in enumerate("one two three four five six seven eight nine ten".split(), 1)
}
_PLACES = {
    word: place
    for place, word in enumerate(
        "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1
    )
}
# "Number one", "no. 1" and "#1". Without that word "one" is no number: "the garden one".
_NUMBERED = re.compile(
    rf"(?:\bnumber\s|#)\s*({'|'.join(_NUMBERS)})\b|\b({'|'.join(list(_NUMBERS)[1:])})\b"
    r"|(?:\bnumber\b|\bn[or]\b\.?|#)\s*(\d+)",
    re.IGNORECASE,
)
_IN_THE_LIST = re.compile(r"\d{1,2}[.)]")  # "2. garden.md", copied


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
    """The longest phrase that means something decides: in "paper 1" the number belongs to the
    name. It can be a whole name, a place in the list, or a part of a name. When there is a part
    of one name and in it another whole name, it can be both: "the thesis"."""
    every = [*shown, *others]
    for number, phrase in enumerate(phrases):
        if found := _with_this_name(phrase, every):
            return found
        if place := _place(phrase, len(shown)):
            return [shown[place - 1]]
        if found := _with_this_part(phrase, shown) or _with_this_part(phrase, others):
            shorter = (_with_this_name(phrase, every) for phrase in phrases[number:])
            whole = next(filter(None, shorter), [])
            return [*found, *(document for document in whole if document not in found)]
    return []


def _phrases(answer: str) -> list[str]:
    """What can be the name in this answer: all of it, and then with fewer and fewer of the words
    around it, because these can belong to the name."""
    words = answer.split()
    first = _count_around(words)
    if not first and words and _IN_THE_LIST.fullmatch(words[0]):
        first = 1
    last = len(words) - _count_around(words[::-1])
    parts = [words[i:j] for i in range(first + 1) for j in range(last, len(words) + 1) if i < j]
    parts.sort(key=len, reverse=True)
    phrases = []
    for part in parts:
        text = " ".join(part)
        phrases += [text, text.strip(_PUNCTUATION), _NUMBERED.sub(_as_digits, text)]
    return list(dict.fromkeys(phrase for phrase in phrases if phrase))


def _as_digits(number: re.Match[str]) -> str:
    said = number[number.lastindex or 0]
    return str(_NUMBERS.get(said.casefold(), said))


def _count_around(words: list[str]) -> int:
    """How many of these words, from the first on, can be left out."""
    can_go = [not word or word in _AROUND | _KINDS for word in map(_bare, words)]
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
    """The documents whose name contains the phrase. Alone, a short word has to be a whole one, and
    "text" does not mean the textbook."""
    words = [_bare(word) for word in phrase.split()]
    if all(word in _OTHER_ANSWERS for word in words):
        return []
    whole = len(words) == 1 and (len(words[0]) <= 3 or words[0] in _KINDS)
    return _containing(phrase, documents, whole=whole)
