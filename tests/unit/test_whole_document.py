import time

import pytest

from research_assistant.agent.whole_document import asks_about_unnamed


@pytest.mark.parametrize(
    "question",
    [
        "What is this document about?",
        "what's this document about",
        "What’s the file about?",
        "What is my paper all about?",
        "Hi! What is the PDF about, please?",
        "Can you tell me what this article is about?",
        "What does this report cover?",
        "Tell me about this document.",
        "Summarize this.",
        "Please summarise it",
        "Summarize the text for me.",
        "Could you please sum up my paper?",
        "Sum this up.",
        "Can you summarize the attached PDF file in three sentences?",
        "Give me a summary.",
        "Give me a short summary, please.",
        "Write an overview of this document",
        "I want a brief overview of the report.",
        "I'd like a summary of it.",
        "Can I have a quick summary?",
        "A short summary of my document, thanks!",
        "Summary please",
        "tl;dr",
        "TL;DR of this paper?",
        "What are the main points of this document?",
        "Hello there, can you give me an overview of the whole document in 5 bullet points?",
    ],
)
def test_nothing_but_a_request_about_a_document_without_its_name(question: str):
    assert asks_about_unnamed(question) is not None


@pytest.mark.parametrize(
    "question",
    [
        "Summarize the report's section on costs",
        "What is this document about dropout?",
        "What does this document say about dropout?",
        "What is the handbook about?",
        "Summarize the library handbook.",
        "Summarize buoys.pdf",
        "Summarize the paper by Smith.",
        "Summarize the second document.",
        "Summarize chapter 2 of this document.",
        "Summarize the rules for borrowing board games.",
        "Give me a summary of the meeting in March.",
        "Give me a summary of the costs.",
        "Give me an overview of the buoys in this report.",
        "I want a summary of what the report says about costs.",
        "What are my documents about?",
        "Summarize the documents.",
        "Summarize this and the other document.",
        "Compare this document with the handbook.",
        "What do these documents have in common?",
        "What is the file size of this document?",
        "What is this?",
        "What is it about?",  # in a chat this can be anything that was spoken of
        "What is a summary?",
        "What is an overview?",
        "Is this document about birds?",
        "Who wrote this paper?",
        "When was the report written?",
        "What is the text about birds about?",
        "Summarize this: the bridge was built in 1912.",
        "Summarize this document and list its tables.",
        "Summarize your last answer.",
        "Write a summary in French.",
        "Tell me about this document's author.",
        "Hi there!",
        "Thanks, please.",
        "",
        "???",
    ],
)
def test_a_question_with_any_other_word_in_it_is_for_the_model(question: str):
    assert asks_about_unnamed(question) is None


@pytest.mark.parametrize(
    ("question", "names"),
    [
        ("Summarize the report.", ["report"]),  # there may be exactly one with this in its name
        ("What is my research paper about?", ["paper"]),
        ("Summarize this report.", []),
        ("Summarize the document.", []),
        ("What is the text file about?", []),
        ("Give me a summary.", []),
    ],
)
def test_what_the_document_is_called_can_be_part_of_its_name(question: str, names: list[str]):
    assert asks_about_unnamed(question) == names


def test_a_long_question_takes_no_time():
    started = time.perf_counter()
    for words in ("please ", "can you ", "the pdf text ", "in 3 words ", "a short "):
        assert asks_about_unnamed(words * 1000) is None
        assert asks_about_unnamed("summarize this " + words * 12 + "x") is None
    assert time.perf_counter() - started < 1
