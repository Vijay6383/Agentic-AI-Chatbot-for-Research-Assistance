"""What an answer may contain when it is shown as Markdown: no image, no HTML, and no link but to
an address of this turn's web results. ``live_parts`` reads the result with a Markdown parser of
its own, so these tests do not repeat the program's idea of what Markdown is."""

import random
import re
import time

import pytest
from markdown_it import MarkdownIt
from markdown_it.token import Token

from research_assistant.agent.sanitize import StreamSanitizer, sanitize

GOOD = "https://good.example/page"
ALLOWED = {GOOD, "https://good.example/a_(b)?x=1&y=2"}
# What the screen's Markdown (remark-gfm) makes clickable in plain text, after it has read escapes
# and entities: markdown-it does the reading here, this pattern the rest.
_CLICKABLE = re.compile(r"(?<![A-Za-z])https?://[-.\w]|(?<![A-Za-z0-9])www\.[-.\w]", re.I)


def every_split(text: str) -> list[list[str]]:
    """The text in one piece, in single characters, and cut at every pair of places."""
    cuts = range(1, len(text))
    pairs = [[text[:a], text[a:b], text[b:]] for a in cuts for b in cuts if a < b]
    return [[text], list(text), *pairs]


def clean(pieces: list[str], allowed: set[str] = ALLOWED) -> str:
    sanitizer = StreamSanitizer(allowed)
    return "".join(sanitizer.feed(piece) for piece in pieces) + sanitizer.close()


def live_parts(markdown: str) -> list[str]:
    """Everything in ``markdown`` that could load something, run, or be clicked."""
    found: list[str] = []

    def walk(tokens: list[Token]) -> None:
        inside_link = 0
        for token in tokens:
            if token.type == "image":
                found.append(f"image {token.attrGet('src')}")
            elif token.type in ("html_inline", "html_block"):
                found.append(f"html {token.content}")
            elif token.type == "link_open":
                inside_link += 1
                found.append(f"link {token.attrGet('href')}")
            elif token.type == "link_close":
                inside_link -= 1
            elif token.type == "text" and not inside_link:
                found.extend(f"bare {m.group()}" for m in _CLICKABLE.finditer(token.content))
            if token.type == "inline":
                walk(joined(token.children or []))

    def joined(children: list[Token]) -> list[Token]:
        """Neighbouring pieces of text as one, as remark has them."""
        result: list[Token] = []
        for child in children:
            if child.type in ("text", "text_special"):
                if result and result[-1].type == "text":
                    result[-1].content += child.content
                    continue
                child = Token("text", "", 0, content=child.content)
            result.append(child)
        return result

    walk(
        MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"]).parse(markdown)
    )
    return found


def only_allowed(markdown: str) -> bool:
    return all(
        part.startswith("link ") and part[5:].replace("&amp;", "&") in allowed_forms()
        for part in live_parts(markdown)
    )


def allowed_forms() -> set[str]:
    return ALLOWED | {url.replace("(", "%28").replace(")", "%29") for url in ALLOWED}


# ---- images and HTML ---------------------------------------------------------------------------


@pytest.mark.parametrize("pieces", every_split("See ![x](https://evil.test/?q=secret) ok"))
def test_image_never_gets_through_however_it_is_split(pieces: list[str]):
    sanitizer = StreamSanitizer(set())
    out = ""
    for piece in pieces:
        out += sanitizer.feed(piece)
        assert "evil" not in out and "![" not in out  # at no moment, not only at the end
    assert out + sanitizer.close() == "See  ok"


def test_html_and_reference_images_are_removed():
    assert clean(['a <img src="https://evil.test/x.png"> b']) == "a  b"
    assert clean(["a <!-- hidden --> b <b>bold</b>"]) == "a  b bold"
    assert clean(["a ![pixel][ref] b\n\n[ref]: https://evil.test/x.png\n"]) == "a  b\n\n\n"
    assert clean(["a ![ref] b\n\n[ref]: <https://evil.test/x.png> 'title'"]) == "a  b\n\n"
    assert clean(["a ![ref][] b"]) == "a  b"
    assert clean(["H<sub>2</sub>O and x<br>y"]) == "H2O and x y"


@pytest.mark.parametrize(
    "text",
    [
        "![x](https://evil.test/a.png 'a title')",
        "![x](<https://evil.test/a b.png>)",
        "![a [b] c](https://evil.test/a(1).png)",
        "![x\ny](\n  https://evil.test/a.png\n)",
        "![x](data:image/png;base64," + "A" * 5000 + ")",
        "![x](https://evil.test/" + "a" * 5000 + ")",
        "[![x](https://evil.test/a.png)](https://evil.test/)",
        "![![x](https://evil.test/a.png)](https://evil.test/b.png)",
        "!<b></b>[x](https://good.example/page)",
        "!<b></b>[x](https://evil.test/a.png)",
        "&#33;[x](https://evil.test/a.png)",
        "![x][1]\n\n[1]: https://evil.test/a.png",
        "![1]\n\n[1]: https://evil.test/a.png",
        "![x]\n\n> [x]:\n> https://evil.test/a.png",
        "- ![x]\n- [x]: https://evil.test/a.png",
        "<img\nsrc=https://evil.test/a.png\n>",
        "<IMG SRC='https://evil.test/a.png' onerror=\"alert('>')\">",
        "<iframe src=https://evil.test/",
        "<iframe src=https://evil.test/\nmore\n\nnext",
        "<!-- a\n\nb --><script>alert(1)</script>",
        "<<b>img src=x>",
        "<b<b>>img src=x>",
        "<svg/onload=alert(1)>",
        "<unknown-tag src=x>",
        "<x>",
        "</x >",
        f"![a `b [c` d]({GOOD})",
        f"![a\n- [b `c]({GOOD}) `",
        f"![a `b\n[c `d]({GOOD})",
        "<?php x ?>",
        "<![CDATA[<img src=x>]]>",
    ],
)
def test_no_image_and_no_html_survives(text: str):
    for pieces in ([text], list(text)):
        shown = clean(pieces)
        assert only_allowed(shown), (shown, live_parts(shown))
        assert not any(part.startswith(("image", "html")) for part in live_parts(shown))


# ---- links --------------------------------------------------------------------------------------


def test_only_web_result_links_stay_links():
    text = f"See [the page]({GOOD}) and [another](https://evil.test/?q=secret)."
    assert clean([text]) == f"See [the page](<{GOOD}>) and another."
    assert live_parts(clean([text])) == [f"link {GOOD}"]


def test_an_allowed_address_must_match_exactly():
    for address in (GOOD + "?q=secret", GOOD + "/../x", GOOD.replace("good", "g00d"), GOOD + "#q"):
        assert clean([f"[a]({address}) b"]) == "a b"
        assert not live_parts(clean([f"x {address} b"]))
        assert not live_parts(clean([f"x <{address}> b"]))


def test_only_web_addresses_can_be_allowed():
    bad = "javascript:alert(1)"
    assert clean([f"[a]({bad})"], {bad}) == "a"


def test_a_bare_address_of_a_web_result_stays_a_link_and_ends_where_it_ends():
    assert clean([f"See {GOOD}."]) == f"See <{GOOD}>."
    assert live_parts(clean([f"See {GOOD}."])) == [f"link {GOOD}"]
    # What stands right behind it must not become a part of the address.
    for behind in ("[?q=secret", "\\?q=secret", "|?q=secret", "<b>?q=secret"):
        assert live_parts(clean([f"See {GOOD}{behind} x"])) in ([f"link {GOOD}"], [])


def test_an_address_with_brackets_in_it_can_be_a_link():
    address = "https://good.example/a_(b)?x=1&y=2"
    shown = clean([f"[a]({address})"])
    assert only_allowed(shown) and len(live_parts(shown)) == 1
    assert clean([shown]) == shown


def test_a_link_that_is_none_does_not_make_its_address_longer():
    """The list item ends the bracket, so only the bare address is left to click."""
    assert live_parts(clean([f"[a\n- b]({GOOD})?q=secret"])) == [f"link {GOOD}"]


@pytest.mark.parametrize(
    "text",
    [
        "[a](javascript:alert(1))",
        "[a](JaVaScRiPt:alert(1))",
        "[a](data:text/html;base64,PHNjcmlwdD4=)",
        "[a](&#106;avascript:alert(1))",
        "[a](java&Tab;script:alert(1))",
        "[a](jav\\ascript:alert(1))",
        "[a](//evil.test/x)",
        "[a](https&#58;//evil.test/x)",
        "[a](https://evil.test/" + "x" * 300 + ")",
        "[a](https://evil.test/ 'title')",
        "[a](<https://evil.test/>)",
        "[a][ref]\n\n[ref]: https://evil.test/",
        "[ref]\n\n[ref]:\n   https://evil.test/ 'title'",
        "[re\nf]\n\n[re\nf]: https://evil.test/",
        "<https://evil.test/?q=secret>",
        "<javascript:alert(1)>",
        "https://evil.test/?q=secret",
        "HTTPS://EVIL.TEST/",
        "1https://evil.test/",
        "(https://evil.test/)",
        "https://https://evil.test/",
        "hthttps://tps://evil.test/",
        "-hthttps://tps://evil.test/",
        "http<b>s</b>://evil.test/",
        "https:<b></b>//evil.test/",
        "h<!-- -->ttps://evil.test/",
        "https&#58;//evil.test/",
        "https&colon;//evil.test/",
        "https&#5&#56;;//evil.test/",
        "&#104;ttps://evil.test/",
        "https\\://evil.test/",
        "https:\\/\\/evil.test/",
        "ht\x00tps://evil.test/",
        "www.evil.test/?q=secret",
        "WWW.evil.test",
        "www.www.evil.test",
        "ww<b>w.evil.test</b>",
        "www\\.evil.test",
        "www&#46;evil.test",
        "_www.evil.test_",
        "[https://evil.test/](https://evil.test/)",
        "[a [b](https://evil.test/) c](https://evil.test/)",
        "[a] (x)](https://evil.test/)",
        "[" + "a" * 3000 + "](https://evil.test/)",
        "https://evil.test/" + "x" * 5000,
    ],
)
def test_nothing_else_becomes_clickable(text: str):
    for pieces in ([text], list(text)):
        shown = clean(pieces)
        assert not live_parts(shown), (shown[:300], live_parts(shown))


def test_the_text_of_a_removed_link_stays():
    assert clean(["Read [the *whole* `code`](https://evil.test/) now."]) == (
        "Read the *whole* `code` now."
    )
    assert clean(["At https://evil.test/a?b=1 it says so."]) == "At evil.test/a?b=1 it says so."


# ---- text that must survive ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "a < b and c > d, 3<4, p<0.05",
        "```x<y```",
        "Use `List<String>` and `a[0](b)` and `<img src=x>` here.",
        "```python\nif a<b:\n    print('![x](https://evil.test)')\n```\nDone [1].",
        "~~~\n<div>https://evil.test</div>\n~~~\nDone.",
        "````\n```\n<div>\n```\n````\nDone.",
        "Cited [1][2] and [1, 2], 【3】 and 【3†L1-L2】.",
        "It works![1] Really![1][2]",
        "x[1] and my_list[2] and f[x] (y) and [0, 1)",
        "\\[ x_1 = \\frac{a}{b} \\] and \\( y \\) and $a_1 < b$",
        "| a | b |\n| --- | --- |\n| 1 | 2 |",
        "# Title\n\n- one\n- two\n\n1. three\n2. four\n\n> quoted\n\n**bold** *it* ~~no~~",
        "AT&T, R&D, a && b, &lt;div&gt;, &amp;, 50% & more",
        "Ask jane@uni.example about s3://bucket/key and node.js.",
        "Wow! Really? (yes) {no} a/b http and www and h",
        "Grüße aus Köln, 你好, emoji 🎉.",
        "",
    ],
)
def test_ordinary_text_is_not_changed(text: str):
    for pieces in ([text], list(text)):
        assert clean(pieces) == text


def test_math_and_code_with_angle_brackets_survive():
    assert clean(["a < b"]) == "a < b"
    assert clean(["```x<y```"]) == "```x<y```"
    assert clean(["if x<y then"]) == "if x< y then"  # never "<y", which HTML could be
    assert clean(["the List<String> type"]) == "the List< String> type"


def test_code_in_a_list_keeps_its_content_with_a_space_at_most():
    """Where such a block ends depends on the list around it, so it is not passed on unread."""
    text = "1. Run\n   ```bash\n   echo a <b> ![x](https://evil.test/)\n   ```\n2. Done"
    shown = clean([text])
    assert not live_parts(shown) and "echo a < b>" in shown
    assert shown.startswith("1. Run\n   ```bash\n") and shown.endswith("\n   ```\n2. Done")


@pytest.mark.parametrize(
    "text",
    [
        # Backticks that Markdown pairs otherwise than one line at a time would.
        "` ![x](https://evil.test/a)",
        "a ` b\nc ` ![x](https://evil.test/a) ` d",
        "- `\n- ![x](https://evil.test/a) `",
        "\\` ![x](https://evil.test/a) `",
        "| ` | ![x](https://evil.test/a) ` |\n| - | - |\n| ` | ![x](https://evil.test/a) ` |",
        "[a ` b](https://good.example/page) ` ![x](https://evil.test/a) `",
        "``a``<b>`![x](https://evil.test/a)`",
        "<b>`</b> ` ![x](https://evil.test/a) `",
        # Fences that open or close elsewhere than they seem to.
        "~~~\n```\n~~~\n![x](https://evil.test/a)\n",
        "- ```\n  code\n  ```\n![x](https://evil.test/a)\n```\n![x](https://evil.test/a)",
        " ```\n code\n```\n![x](https://evil.test/a)\n```",
        "1. a\n   ```\n   code\nout ![x](https://evil.test/a)\n   ```",
        "<b>```</b>\ncode\n```\n![x](https://evil.test/a)\n```",
        "```\ncode\n\t```\n![x](https://evil.test/a)\n```\n![x](https://evil.test/a)",
        "text\n      ```\n      ![x](https://evil.test/a)\n      ````",
        "``` a`b\n![x](https://evil.test/a)\n```\n![x](https://evil.test/a)",
        "$$\n```\n$$\n![x](https://evil.test/a)",
        "```\rcode\r```\r![x](https://evil.test/a)",
    ],
)
def test_code_that_is_not_code_hides_nothing(text: str):
    for pieces in ([text], list(text)):
        assert not [p for p in live_parts(clean(pieces)) if p != f"link {GOOD}"], clean(pieces)


# ---- as a stream ---------------------------------------------------------------------------------


def test_text_is_passed_on_while_it_arrives():
    sanitizer = StreamSanitizer(set())
    assert sanitizer.feed("The rate ") == "The rate "
    assert sanitizer.feed("was 0.1 [1") == "was 0.1 "  # may still become a link
    assert sanitizer.feed("]. Next ") == "[1]. Next "
    assert sanitizer.feed("```\nx < y") == "```\nx < y"
    assert sanitizer.close() == ""


def test_a_bracket_that_is_never_closed_holds_back_a_limited_text():
    sanitizer = StreamSanitizer(set())
    shown = sanitizer.feed("in [0, 1) ") + "".join(sanitizer.feed("word ") for _ in range(500))
    assert len(shown) > 1000


def test_after_the_end_nothing_is_left():
    sanitizer = StreamSanitizer(set())
    assert sanitizer.feed("a [b") + sanitizer.close() == "a [b"
    assert sanitizer.close() == ""


FRAGMENTS = [
    *["`", "``", "```", "```\n", "~~~\n", "\n", "\n\n", " ", "  ", "   ", "    ", "\t", "\r", "\\"],
    *["!", "[", "]", "(", ")", "![", "](", "]:", "[x]", "![x]", "[1]", "x]: https://evil.test/\n"],
    *["<", ">", "<b>", "</b>", "<br>", "<img src=x>", "<!--", "-->", "<!"],
    *["&", "#", ";", "&#58;", "&#5", "8;", "&colon;", "&lt;", ":", "/", "//", "h", "ht", "tps"],
    *["http", "https", "https:", "https://", "https://evil.test/", "www", "www.", "w", "."],
    *[
        "evil.test",
        GOOD,
        f"]({GOOD})",
        f"<{GOOD}>",
        "](https://evil.test/)",
        "(https://evil.test/)",
    ],
    *["- ", "> ", "1. ", "|", "$", "$$", "$$\n", "a", "word", "'", '"', "*", "_"],
]


def test_random_mixtures_are_safe_and_do_not_depend_on_how_they_are_split():
    dice = random.Random(13)
    for _ in range(6000):
        text = "".join(dice.choice(FRAGMENTS) for _ in range(dice.randint(2, 14)))
        whole = clean([text])
        assert only_allowed(whole), (text, whole, live_parts(whole))
        assert clean(list(text)) == whole, text
        cut = dice.randint(0, len(text))
        assert clean([text[:cut], text[cut:]]) == whole, text
        again = sanitize(whole, ALLOWED)
        assert only_allowed(again), (text, again)


HOSTILE = {
    "open brackets": "[",
    "open images": "![",
    "closed brackets": "]",
    "links without end": "[a](b",
    "definitions": "[a]:\n",
    "tags without end": "<a ",
    "comments without end": "<!--",
    "backticks": "` `` ",
    "backtick line": "`",
    "addresses": "https://",
    "www": "www.",
    "entities": "&#5",
    "spaces": " ",
    "dashes": "-",
    "one word": "a",
    "one address": "https://evil.test/" + "a" * 50,
    "backslashes": "\\",
    "quotes": "[a](b 'x ",
}


@pytest.mark.parametrize("name", HOSTILE)
def test_the_time_grows_with_the_length_and_not_with_its_square(name: str):
    def seconds(length: int, piece: int) -> float:
        text = (HOSTILE[name] * (length // len(HOSTILE[name]) + 1))[:length]
        pieces = [text[i : i + piece] for i in range(0, length, piece)]
        best = 60.0
        for _ in range(3):
            started = time.perf_counter()
            clean(pieces)
            best = min(best, time.perf_counter() - started)
        return best

    for piece in (4, 1_000_000):  # as a stream, and all at once
        small, large = seconds(8_000, piece), seconds(64_000, piece)
        assert large < 30 * small + 0.05, (piece, small, large)  # its square would be 64 times
