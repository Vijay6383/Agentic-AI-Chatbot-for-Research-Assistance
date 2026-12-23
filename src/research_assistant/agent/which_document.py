"""Which documents a person means who asks for a summary or a comparison: how the names of files are
told to the model and recognized, what is asked when it is not clear, and what the answer means."""

import re
import unicodedata
from collections.abc import Collection, Mapping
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
_AND_MORE = "... and "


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
        return _words(self.filename, capitals=True)

    @cached_property
    def numbers(self) -> list[int]:
        """The number that each word of the name is, also "One", "first" and "III"; 0 for others."""
        words = _words(_without_ending(self.filename), capitals=True)
        return [_number(word, _NUMBERS_IN_A_NAME) for word in words]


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
        shown += ["", f"{_AND_MORE}{more} more. You can also write the name."]
    return "\n".join([asked, "", *shown])


def shown_name(filename: str) -> str:
    """A file name in an answer. Somebody else may have chosen it, so it stands there as code,
    where nothing is Markdown."""
    return sanitize("`" + " ".join(filename.replace("`", "'").split()) + "`", ())


# ---- names, and the words and numbers in them ----------------------------------------------------

_PUNCTUATION = " \t\n.,;:!?()[]#*-\"'`\u2018\u2019\u201c\u201d\u201e\u00ab\u00bb\u2013\u2014"
_ARTICLES = ("the", "a", "an")
_LIKE_ARTICLES = (*_ARTICLES, "this", "that", "my", "our")


def _counted(words: str) -> dict[str, int]:
    return {word: number for number, word in enumerate(words.split(), start=1)}


_ONE_TO_TEN = _counted("one two three four five six seven eight nine ten")
_TWO_TO_TEN = _ONE_TO_TEN.keys() - {"one"}  # "the garden one" has no number
_PLACES = _counted("first second third fourth fifth sixth seventh eighth ninth tenth")
_NUMBERS_IN_A_NAME = _ONE_TO_TEN | _PLACES | _counted("i ii iii iv v vi vii viii ix x")


def _fitting(name: str, documents: list[Named]) -> list[Named]:
    """The documents with this name; when there are none, those whose name contains it."""
    return _with_this_name(name, documents) or _containing(name, documents)


def _with_this_name(name: str, documents: list[Named]) -> list[Named]:
    """When one is called "The garden.pdf", "the garden" can mean "garden.pdf" too: an article
    does not decide. With its ending it is the name of a file, and means no other. The same when
    it is a name letter for letter."""
    if same := [document for document in documents if document.forms[0] == without_marks(name)]:
        return same
    found = _called(name, documents)
    if found and not _ending(name):
        found += _called(_without_first(_ARTICLES, name), documents)
    return _each_once(found)


def _called(name: str, documents: list[Named]) -> list[Named]:
    for number, form in enumerate(_forms(name)):
        if form and (found := [d for d in documents if d.forms[number] == form]):
            return found
    return []


def _forms(name: str) -> tuple[str, ...]:
    """The name as the model reads it; then without regard to case and spaces, and with one form
    for each letter (a Mac writes "é" as two) and for every dash; then without its ending; and then
    only its words and numbers. Names are the same when one of these is, and the first counts."""
    told = without_marks(name)
    letters = unicodedata.normalize("NFKC", told.casefold())
    letters = "".join("-" if unicodedata.category(c) == "Pd" else c for c in letters)
    plain = "".join(letters.split())
    return told, plain, _without_ending(plain), "".join(_words(_without_ending(name)))


def _each_once(documents: list[Named]) -> list[Named]:
    return list(dict.fromkeys(documents))


def _ending(name: str) -> str:
    name = name.strip().casefold()
    return next((ending for ending in KNOWN_ENDINGS if name.endswith(ending)), "")


def _without_ending(name: str) -> str:
    name = name.strip()
    return name[: len(name) - len(_ending(name))]


def _without_first(words: Collection[str], name: str) -> str:
    """The name without its first word, when that is one of these and not all there is."""
    first, _, others = name.strip(_PUNCTUATION).partition(" ")
    return others if others and first.casefold() in words else name


def _containing(name: str, documents: list[Named], *, whole: bool = False) -> list[Named]:
    """The documents with this part in their name. When "the garden" is in one of them, all with
    "garden" can be meant: an article does not decide. With ``whole`` the last word is a whole one,
    and otherwise it can be the beginning of one."""

    def holding(part: str) -> list[Named]:
        said = _words(_without_ending(part))
        return [d for d in documents if said and _holds(d.words, said, whole)]

    return holding(_without_first(_LIKE_ARTICLES, name)) if holding(name) else []


def _holds(words: list[str], said: list[str], whole: bool) -> bool:
    """Whether what is said stands in these words. "Later" is not in "collateral.pdf": each word
    has to begin where one of them begins."""
    text, part = "".join(words), "".join(said)
    begins = set(accumulate(map(len, words), initial=0))
    offsets = list(accumulate(map(len, said[:-1]), initial=0))
    return any(
        text.startswith(part, at)
        and begins.issuperset(at + offset for offset in offsets)
        and (not whole or at + len(part) in begins)
        for at in begins
    )


def _words(text: str, *, capitals: bool = False) -> list[str]:
    """The words and numbers in a text, in small letters. Where a script has no spaces between its
    words, each letter counts as one. With ``capitals``, for the name of a file, a capital inside
    a word begins a new one: "LibraryHandbook2024" has three. What a person writes is not divided
    there, or "PostgreSQL" would not be found in "postgresql-manual.pdf"."""
    text = unicodedata.normalize("NFKC", without_marks(text).replace("(ref. ", "("))
    spaced = []
    for before, letter, after in zip(f" {text}", text, f"{text[1:]} ", strict=False):
        is_new = (
            letter.isdecimal() != before.isdecimal()
            or (capitals and letter.isupper() and (before.islower() or after.islower()))
            or unicodedata.east_asian_width(letter) in "WF"
        )
        spaced.append(" " * is_new + (letter if letter.isalnum() else " "))
    return _with_numbers_in_one_form("".join(spaced).casefold().split())


def _with_numbers_in_one_form(words: list[str]) -> list[str]:
    """ "01", "No. 1", "number one" and "1st" are all "1.": a number is the same however it is
    written. Because of the full stop it is not the beginning of "10."."""
    result = [""]
    for word in words:
        before = result[-1]
        if word.isdecimal() or word in _TWO_TO_TEN or (word == "one" and before == "number"):
            if before in ("number", "no", "nr"):
                result.pop()
            digits = str(_ONE_TO_TEN.get(word, word)).lstrip("0")
            result.append(f"{digits or 0}.")
        elif not (before.endswith(".") and word in ("st", "nd", "rd", "th")):
            result.append(word)
    return result[1:]


def _number(word: str, others: Mapping[str, int]) -> int:
    """The number that one of the ``_words`` is: written with digits, or one of the ``others``."""
    return int(word[:-1]) if word.endswith(".") else others.get(word, 0)


# ---- the answer to the question ------------------------------------------------------------------

LONGEST_ANSWER = 300  # characters; a file name has at most 200
_LISTED = re.compile(r"^\d+\. (`[^`]*`)", re.MULTILINE)

# These stand around the name in an answer: "I mean the garden file, please".
_AROUND = frozenset(_LIKE_ARTICLES) | frozenset(
    "i mean meant think just its it's is it no yes oh ok okay sorry maybe then please thanks "
    "document doc file one called named number".split()
)
_KINDS = frozenset(KINDS)  # "the garden report", when it is called garden.md
_ANY_KIND = frozenset(("document", "doc", "file"))  # as the question itself calls all of them
# Words of other answers. A name can hold them, but such an answer does not mean it.
_OTHER_ANSWERS = _AROUND | frozenset(
    "all any both each either every everything neither none nothing other another same new newest "
    "latest old oldest recent big small long short yeah nope not never mind nevermind stop "
    "cancel wait sure hi hello hey you thank what which why who how when where do don't know "
    "idea and or of them last".split()
)
_NUMBER_ONE = re.compile(r"(?<!\w)(number\s+|#)one\b", re.IGNORECASE)
_IN_THE_LIST = re.compile(r"\d{1,2}[.)]")  # "2. garden.md", copied


def meant_by(answer: str, asked: str, documents: list[Named]) -> list[Named] | None:
    """The documents that a person can mean who was ``asked`` which one they mean, or None when
    they say anything else than a document. An empty list: one that they can mean has gone since.

    One document is only given when the answer can't mean another one just as well. To ask again
    costs a line, and the summary of the wrong document minutes."""
    if not asked.startswith(WHICH_ONE) or len(answer) > LONGEST_ANSWER:
        return None
    now = {shown_name(document.filename): document for document in documents}
    gone = UUID(int=0)
    shown = [now.get(n) or Named(gone, n.strip("`"), False) for n in _LISTED.findall(asked)]
    listed = [*shown, *(document for document in documents if document not in shown)]
    # The others were left out of the list, or are new. A long list does not show all it has.
    count = len(listed) if _AND_MORE in asked else len(shown)
    listed, others = listed[:count], listed[count:]
    phrases = _phrases(answer)
    said = _words(phrases[-1]) if phrases else []
    number = _number(said[0], _PLACES) if len(said) == 1 else 0
    if 1 <= number <= len(shown):
        found = _numbered(number, phrases, shown, listed, others)
    elif said == ["last"]:
        found = _last(phrases, shown, listed, others)
    else:
        found = _named(phrases, listed, others)
    return [] if any(document.id == gone for document in found) else found or None


def _numbered(
    number: int, phrases: list[str], shown: list[Named], listed: list[Named], others: list[Named]
) -> list[Named]:
    """What a number means that is a place in the list: "1", "the first one", "paper 1". With a
    word for a document it can belong to a name, and a name with both comes first."""
    nothing_else = [document for document in listed if document.numbers == [number]]
    if found := _named(_with_a_kind(phrases), listed, others):
        return _each_once(found + nothing_else)
    has_it = [document for document in listed if number in document.numbers]
    if re.search(r"(?<!\d)0\d", phrases[-1]):  # nobody writes "001" for the line "1."
        in_digits = [d for d in has_it if number in map(int, re.findall(r"\d+", d.filename))]
        if in_digits:
            return in_digits
    kinds = _kinds_in(phrases[0])
    if not kinds:
        has_it = nothing_else
    elif kinds <= _ANY_KIND:  # "document 1" is a place, also when there are dates with a 1
        has_it = nothing_else + [d for d in has_it if _ANY_KIND.intersection(d.words)]
    # The place comes last, so that "paper 1" is the first of these when it is said again.
    return _each_once(has_it + _at_place(number - 1, kinds, shown, listed))


def _last(
    phrases: list[str], shown: list[Named], listed: list[Named], others: list[Named]
) -> list[Named]:
    """What "the last one" means, or "the last report". A name can hold these words too."""
    kinds = _kinds_in(phrases[0])
    if not kinds:
        return _named(phrases, listed, others) or shown[-1:]
    called_last = _with_this_name("last", [*listed, *others])
    return _named(_with_a_kind(phrases), listed, others) or _each_once(
        called_last + _at_place(-1, kinds, shown, listed)
    )


def _at_place(
    place: int, kinds: frozenset[str], shown: list[Named], listed: list[Named]
) -> list[Named]:
    """What "the first report" means when it only counts, with 0 for the first and -1 for the
    last: the first of all, and the first of those that are called a report. When there are too
    few of these, and the one at the place is none, it can be any of them."""
    kinds -= _ANY_KIND
    here = shown[place]
    called_so = [document for document in shown if kinds.issubset(document.words)]
    found = called_so[place:][:1]
    if not found and here not in called_so:
        found = [document for kind in sorted(kinds) for document in _containing(kind, listed)]
    return [*found, here]


def _named(phrases: list[str], listed: list[Named], others: list[Named]) -> list[Named]:
    """The documents whose name the longest of these phrases is, or is a part of. When there is a
    part of one name and in it another whole name, it can be both: "the thesis"."""
    found: list[Named] = []
    for phrase in phrases:
        if whole := _with_this_name(phrase, [*listed, *others]):
            return _each_once(found + whole)
        found = found or _with_this_part(phrase, listed) or _with_this_part(phrase, others)
    return found


def _phrases(answer: str) -> list[str]:
    """What can be the name in this answer: all of it, and then with fewer and fewer of the words
    around it, because these can belong to the name. The last one has none of them."""
    words = _NUMBER_ONE.sub(r"\g<1>1", answer).split()
    first = _count_around(words)
    if first == len(words) and _bare(answer).startswith("one") and not _kinds_in(answer):
        words[0], first = "1", 0  # "One, please"
    if not first and words and _IN_THE_LIST.fullmatch(words[0]):
        first = 1
    last = len(words) - _count_around(words[::-1])
    parts = [words[i:j] for i in range(first + 1) for j in range(last, len(words) + 1) if i < j]
    parts.sort(key=len, reverse=True)
    phrases = []
    for part in parts:
        text = " ".join(part)
        phrases += [text, text.strip(_PUNCTUATION)]
    return list(dict.fromkeys(phrase for phrase in phrases if phrase))


def _count_around(words: list[str]) -> int:
    """How many of these words, from the first on, can be left out."""
    can_go = [not word or word in _AROUND | _KINDS for word in map(_bare, words)]
    return [*can_go, False].index(False)


def _with_a_kind(phrases: list[str]) -> list[str]:
    """Those with a word for a document, but "the 2nd pdf" is not in "Chapter 2.pdf"."""
    return [p for p in phrases if _kinds_in(p) and _bare(p.split()[-1]) != "pdf"]


def _kinds_in(phrase: str) -> frozenset[str]:
    return _KINDS.intersection(map(_bare, phrase.split()))


def _bare(word: str) -> str:
    return word.casefold().replace("\u2019", "'").strip(_PUNCTUATION)


def _with_this_part(phrase: str, documents: list[Named]) -> list[Named]:
    """The documents whose name contains the phrase. A short word has to be a whole one, and
    "text" does not mean the textbook."""
    words = [_bare(word) for word in phrase.split()]
    if all(word in _OTHER_ANSWERS for word in words):
        return []
    is_a_kind = words[-1] in _KINDS and all(word in _LIKE_ARTICLES for word in words[:-1])
    return _containing(phrase, documents, whole=is_a_kind or len(words[-1]) <= 3)
