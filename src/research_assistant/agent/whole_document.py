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
_KIND = "document|doc|file|text|paper|pdf|report|article"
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
        rf"what does {_DOCUMENT} (?:cover|deal with|talk about)",
        rf"(?:summari[sz]e|sum up)(?: {_IT})?",
        rf"sum {_IT} up",
        rf"(?:{_WANT} )?(?:(?:a|an|the) )?{_SUMMARY}(?: (?:of|for|about) {_IT})?",
        rf"what (?:is|are) the (?:{_SUMMARY}|gist|(?:main|key) (?:points?|ideas?)) of {_DOCUMENT}",
    ]
)
_WHOLE_QUESTION = re.compile(
    rf"(?:{_POLITE} )*(?:{_REQUEST})(?: (?:please|thanks|thank you|for me|briefly|{_LENGTH}))*"
)
# "The report" can be the one document that has "report" in its name; "this report" is any.
_CALLED = re.compile(r"\b(?:the|my|our) (?:\w+ ){0,2}(paper|pdf|report|article)\b(?! file)")


def asks_about_unnamed(question: str) -> list[str] | None:
    """None when the question is anything else. Otherwise what to look for among the names of the
    documents: what the person calls the document, or nothing."""
    if len(question) > LONGEST:
        return None
    words = _words(question)
    if _WHOLE_QUESTION.fullmatch(words) is None:
        return None
    return _CALLED.findall(words)


def _words(question: str) -> str:
    """The question in small letters and without punctuation."""
    text = unicodedata.normalize("NFKC", question).casefold().replace("\u2019", "'")
    text = re.sub(r"\bwhat'?s\b", "what is", text)
    text = re.sub(r"\bi'd\b", "i would", text)
    text = re.sub(r"[^\w']|(?<!\w)'|'(?!\w)", " ", text)
    return " ".join(text.split())
