"""Requests about a whole document that do not say which one: "What is this document about?",
"Give me a short summary, please."

A small model often searches for the words of such a question, or compares all documents. So the
program recognizes it, and knows then that the person has to be asked which document they mean, or
that there is only one. It has to be the whole question: with any other word in it ("Summarize the
report's section on costs") the model decides.
"""

import re
import unicodedata

LONGEST = 200  # characters; such a request is short

_POLITE = r"(?:hi|hello|hey|there|ok|okay|please|kindly|(?:can|could|would|will) you)"
KINDS = ("document", "doc", "file", "text", "paper", "pdf", "report", "article")
_KIND = "|".join(KINDS)
_DOCUMENT = (
    r"(?:this|that|the|my|our) "
    r"(?:(?:whole|entire|full|uploaded|attached|research|pdf|word|text) ){0,2}"
    rf"(?:{_KIND})"
)
_IT = rf"(?:{_DOCUMENT}|this|that|it)"
_SIZE = r"(?:(?:short|brief|quick|concise|small|general|rough|complete|full|detailed) ){0,2}"
_SUMMARY = rf"{_SIZE}(?:summary|overview|synopsis|recap|tl ?dr)"
_WANT = (
    r"(?:(?:give|write|make|show|get|create|prepare)(?: me| us)?"
    r"|i (?:want|need|would like)|(?:can|could|may) i (?:have|get)|let me have)"
)
_LENGTH = (
    r"in (?:short|brief|(?:a few|one|two|three|four|five|ten|\d{1,3}) "
    r"(?:words?|sentences?|lines?|paragraphs?|(?:bullet )?points))"
)
_REQUEST = "|".join(
    [
        rf"what is {_DOCUMENT} (?:all )?about",
        rf"(?:tell me |explain )?what {_DOCUMENT} is (?:all )?about",
        rf"tell me about {_DOCUMENT}",
        rf"what does {_DOCUMENT} (?:cover|contain|say|deal with|talk about)",
        rf"what is in {_DOCUMENT}",
        rf"(?:explain|describe) {_DOCUMENT}(?: to me)?",
        rf"(?:summari[sz]e|sum up)(?: {_IT})?",
        rf"sum {_IT} up",
        rf"(?:{_WANT} )?(?:(?:a|an|the) )?{_SUMMARY}(?: (?:of|for|about) {_IT})?",
        rf"what (?:is|are) the (?:{_SUMMARY}|gist|(?:main|key) (?:points?|ideas?)) of {_DOCUMENT}",
    ]
)
# Where a chat begins these can only be about a document; later about anything that was spoken of.
_FIRST_REQUEST = (
    r"what is (?:this|it) (?:all )?about|(?:tell me |explain )?what (?:this|it) is (?:all )?about"
)


def _whole(request: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:{_POLITE} )*(?:{request})(?: (?:please|thanks|thank you|for me|briefly|{_LENGTH}))*"
    )


_WHOLE_QUESTION, _FIRST_QUESTION = _whole(_REQUEST), _whole(_FIRST_REQUEST)


def asks_about_unnamed(question: str, *, is_first: bool) -> bool:
    """Whether the question is such a request. ``is_first``: the chat begins with it."""
    if len(question) > LONGEST:
        return False
    words = _words(question)
    if is_first and _FIRST_QUESTION.fullmatch(words):
        return True
    return _WHOLE_QUESTION.fullmatch(words) is not None


def _words(question: str) -> str:
    """The question in small letters and without punctuation."""
    text = unicodedata.normalize("NFKC", question).casefold().replace("\u2019", "'")
    text = re.sub(r"\bwhat'?s\b", "what is", text)
    text = re.sub(r"\bi'd\b", "i would", text)
    text = re.sub(r"[^\w']|(?<!\w)'|'(?!\w)", " ", text)
    return " ".join(text.split())
