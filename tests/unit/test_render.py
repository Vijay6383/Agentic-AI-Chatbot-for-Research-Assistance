"""How an answer is divided for drawing. How it looks on the screen is in ``test_ui_app.py``."""

import random

import render
from test_sanitize import BLOCKS, mixture

from research_assistant.agent import sanitize


def test_the_screen_divides_every_text_as_the_api_does():
    """The API leaves links in code as they are and relies on the screen to see the same code.
    The screen has its own copy of the rule, because it runs without the package."""
    dice = random.Random(14)
    texts = [text for text, _ in BLOCKS] + [mixture(dice) for _ in range(8000)]
    code = 0
    for text in texts:
        ours = [(p.raw, p.code, p.language) for p in render.split_code(text)]
        assert ours == [(p.raw, p.code, p.language) for p in sanitize.split_code(text)], text
        code += sum(piece[1] is not None for piece in ours)
    assert code > 1000  # the mixtures have enough of it
