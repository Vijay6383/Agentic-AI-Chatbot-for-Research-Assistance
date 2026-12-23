"""What an answer may contain when it is shown as Markdown. ``forbidden`` is the promise of the
sanitizer in one pattern, tested on everything it writes. ``live_parts`` is a second opinion: it
reads the text with a Markdown parser."""

import random
import re
import time

import pytest
from markdown_it import MarkdownIt
from markdown_it.token import Token

from research_assistant.agent.prompts import NOT_FOUND
from research_assistant.agent.sanitize import Piece, StreamSanitizer, sanitize, split_code

GOOD = "https://good.example/page"
ALLOWED = {GOOD, "https://good.example/a_(b)?x=1&y=2"}
EVIL = "https://evil.test/a.png?q=secret"

_LINK = re.compile(r"\[(?P<name>[^\[\]\n]+)\]\(<(?P<address>[^\s<>]+)>\)")
_LIVE = re.compile(
    r"!\[|\][(:]|<[a-z/!?]|:\\?/\\?/[^\s]|www\\?\.|&#|&(?:colon|sol|period);|```|~~~",
    re.ASCII | re.I,
)


def forbidden(shown: str) -> list[str]:
    """What must not be in the output: ``![`` anywhere, and outside code everything that could
    begin a link, a tag or a block of code, except a whole link to an allowed address."""

    def without_own(match: re.Match[str]) -> str:
        is_own = match["address"] in allowed_forms() and not _LIVE.search(match["name"])
        return " " if is_own else match.group()

    found = ["![ "] if "![" in shown else []
    for piece in split_code(shown):
        if piece.code is None:
            found += [m.group() for m in _LIVE.finditer(_LINK.sub(without_own, piece.raw))]
    return found


def allowed_forms() -> set[str]:
    return ALLOWED | {url.replace("(", "%28").replace(")", "%29") for url in ALLOWED}


# What the screen's Markdown (remark-gfm) makes clickable in plain text, after it has read escapes
# and entities: markdown-it does the reading here, this pattern the rest.
_CLICKABLE = re.compile(r"(?<![A-Za-z])https?://[-.\w]|(?<![A-Za-z0-9])www\.[-.\w]", re.I)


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
            elif token.type == "fence":  # drawn, when its language is mermaid
                found.append(f"fence {token.info}")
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


def assert_safe(shown: str, text: str = "") -> None:
    """By the promise, and by a Markdown parser that reads what the screen shows as Markdown."""
    assert not forbidden(shown), (text, shown, forbidden(shown))
    for piece in split_code(shown):
        if piece.code is None:
            for part in live_parts(piece.raw):
                is_own = part.startswith("link ") and part[5:].replace("&amp;", "&")
                assert is_own in allowed_forms(), (text, shown, part)


def clean(pieces: list[str], allowed: set[str] = ALLOWED) -> str:
    sanitizer = StreamSanitizer(allowed)
    return "".join(sanitizer.feed(piece) for piece in pieces) + sanitizer.close()


def every_split(text: str) -> list[list[str]]:
    """The text in one piece, in single characters, and cut at every pair of places."""
    cuts = range(1, len(text))
    pairs = [[text[:a], text[a:b], text[b:]] for a in cuts for b in cuts if a < b]
    return [[text], list(text), *pairs]


# ---- what is code -------------------------------------------------------------------------------


# Texts, and how they are divided: ordinary text, or code with its language.
BLOCKS: list[tuple[str, list[str | tuple[str, str]]]] = [
    ("a\n```py title\nx\n\ny\n```\nb", ["a\n", ("x\n\ny", "py"), "b"]),
    ("```\nx", [("x", "")]),  # never closed
    ("```", [("", "")]),
    ("1. a\n     ~~~~\n   ~~~\n\t~~~~~ \nb", ["1. a\n", ("   ~~~", ""), "b"]),
    ("```\n~~~\n``\n```x\n```` \nb", [("~~~\n``\n```x", ""), "b"]),
    ("``\nx\n``", ["``\nx\n``"]),
    ("```x``` and\n> ```\nx", ["```x``` and\n> ```\nx"]),  # on one line, and in a quote
    ("~~~ a`b\nx", ["~~~ a`b\nx"]),
    ("", []),
]


@pytest.mark.parametrize(("text", "pieces"), BLOCKS)
def test_a_block_of_code_is_what_stands_between_two_lines_of_marks(
    text: str, pieces: list[str | tuple[str, str]]
):
    found = split_code(text)
    assert [p.raw if p.code is None else (p.code, p.language) for p in found] == pieces
    assert "".join(piece.raw for piece in found) == text


def test_a_piece_says_whether_it_is_code():
    assert split_code("a\n```\n```") == [Piece("a\n"), Piece("```\n```", "", "")]


# ---- images, HTML and links ----------------------------------------------------------------------


@pytest.mark.parametrize("pieces", every_split("See ![x](https://evil.test/?q=secret) ok"))
def test_image_never_gets_through_however_it_is_split(pieces: list[str]):
    sanitizer = StreamSanitizer(set())
    out = ""
    for piece in pieces:
        out += sanitizer.feed(piece)
        assert "evil" not in out and "![" not in out  # at no moment, not only at the end
    assert out + sanitizer.close() == "See  ok"


def test_html_and_reference_images_are_removed():
    """Whole inline images are taken out. The rest stays as text that a space has broken up."""
    assert clean(['a <img src="https://evil.test/x.png"> b']) == (
        'a < img src="https:// evil.test/x.png"> b'
    )
    assert clean(["a <!-- hidden --> b <b>bold</b>"]) == "a < !-- hidden --> b < b>bold< /b>"
    assert clean(["a ![pixel][ref] b\n\n[ref]: https://evil.test/x.png\n"]) == (
        "a ! [pixel][ref] b\n\n[ref] : https:// evil.test/x.png\n"
    )


def test_only_web_result_links_stay_links():
    text = f"See [the page]({GOOD}) and [another](https://evil.test/?q=secret)."
    assert clean([text]) == f"See [the page](<{GOOD}>) and another."
    assert live_parts(clean([text])) == [f"link {GOOD}"]
    assert clean([f"[the page](<{GOOD}> 'A title')"]) == f"[the page](<{GOOD}>)"


def test_an_allowed_address_must_match_exactly():
    for address in (GOOD + "?q=secret", GOOD + "/../x", GOOD.replace("good", "g00d"), GOOD + "#q"):
        assert clean([f"[a]({address}) b"]) == "a b"
        for text in (f"x {address} b", f"x <{address}> b"):
            assert not live_parts(clean([text])) and "://g" not in clean([text])


def test_only_web_addresses_can_be_allowed():
    bad = "javascript:alert(1)"
    assert clean([f"[a]({bad})"], {bad}) == "a"


def test_a_bare_address_of_a_web_result_becomes_a_link_and_ends_where_it_ends():
    assert clean([f"See {GOOD}."]) == f"See [good.example/page](<{GOOD}>)."
    assert clean(["(www.a.example)"], {"https://www.a.example"}) == "(www .a.example)"
    assert clean(["**https://www.a.example**"], {"https://www.a.example"}) == (
        "**[a.example](<https://www.a.example>)**"
    )
    # What stands right behind it must not become a part of the address.
    for behind in ("[?q=secret", "\\?q=secret", "|?q=secret", "<b>?q=secret", "`?q=secret"):
        assert live_parts(clean([f"See {GOOD}{behind} x"])) == [f"link {GOOD}"]


def test_an_address_with_brackets_in_it_can_be_a_link():
    address = "https://good.example/a_(b)?x=1&y=2"
    for text in (f"[a]({address})", f"See {address}", f"(see {address})"):
        shown = clean([text])
        assert_safe(shown)
        assert len(live_parts(shown)) == 1
        assert clean([shown]) == shown


def test_a_source_number_with_an_address_stays_a_source_number():
    assert clean([f"It was 0.1 [1]({GOOD}), so [2](https://evil.test/)."]) == (
        "It was 0.1 [1], so [2]."
    )
    assert clean(["Wow![1](https://evil.test/) See [1](page 3)."]) == "Wow! [1] See [1] (page 3)."


@pytest.mark.parametrize("scheme", ["http://", "https://"])
@pytest.mark.parametrize("behind", ["", " end", ".", "\n"])
def test_a_long_address_is_a_link_or_not_however_it_is_split(scheme: str, behind: str):
    for length in range(990, 1010):
        address = scheme + "g" * length
        whole = clean([f"See {address}{behind}"], {address})
        assert (f"](<{address}>)" in whole) is (length <= 1000)
        assert clean(list(f"See {address}{behind}"), {address}) == whole


def test_the_text_of_a_removed_link_stays():
    assert clean(["Read [the *whole* `code`](https://evil.test/) now."]) == (
        "Read the *whole* `code` now."
    )
    assert clean(["At https://evil.test/a?b=1 it says so."]) == (
        "At https:// evil.test/a?b=1 it says so."
    )


def layers(depth: int) -> str:
    """Of these, each citation check takes out the innermost."""
    text = "(ref. 1)"
    for _ in range(depth - 1):
        text = f"(ref.{text} 1)"
    return text


def diagram(first: str, indent: str = "", last: str = "```") -> str:
    """The screen draws a block of the language mermaid, and a diagram loads its images."""
    image = 'A@{ img: "//evil.test/a.png?q=secret", label: "x" }'
    lines = "".join(f"\n{indent}{line}" for line in ("flowchart TD", image, last))
    return f"The rate was 0.1 [1].\n\n{first}{lines}"


IMAGE = f"![x]({EVIL})"
NUMBERED = "//evil.test/a.png?q=secret\n\nIt works![1]"
# Texts that reached the screen as an image or a foreign link before, or that were tried for it.
ATTACKS = {
    # A directive or a footnote is read before the code in it.
    "container directive": f":::note\n```\n:::\n{IMAGE}\n```",
    "label of a directive": f":red[`] {IMAGE} `",
    "attribute of a directive": f':red{{a="`"}} {IMAGE} `',
    "tick in a footnote call": f"Hi [^`] {IMAGE} `\n\n[^`]: note",
    "tick in a footnote": f"Hi [^`]\n\n[^`]: {IMAGE} `",
    "tick in a definition": f"[`]: {EVIL} '`'\n\nClick [`] now",
    # Definitions, where the line does not begin with them.
    "definition after an image": "![a](b.png)[x]: //evil.test/p?q=secret\n\nClick [x]",
    "number after an image": f"![a](b.png)[1]: {NUMBERED}",
    "number after an empty link": f"[](https://e.test)[1]: {NUMBERED}",
    "number after a quote mark": f"[> ](https://e.test)[1]: {NUMBERED}",
    "definition in a footnote": "[^1]: [x]: //evil.test/p?q=secret\n\nClick [x] here[^1]",
    "number in a footnote": f"[^1]: [1]: {NUMBERED}",
    "number after a no-break space": f"\u00a0[1]: {NUMBERED}",
    "number after a byte order mark": f"\ufeff[1]: {NUMBERED}",
    # The final text was changed after it had been cleaned.
    "number after the sentence": f"{NOT_FOUND} [2]: {NUMBERED.replace('1', '2')}",
    "definition after the sentence": f"{NOT_FOUND} [x]: //evil.test/p\n\nClick [x], as [2] says.",
    **{
        f"{depth} layers of references": f"!{layers(depth)}[x]{layers(depth)}(//evil.test/a.png)"
        for depth in (1, 5, 9, 10, 11, 12, 13)
    },
    # Two replies that were streamed as one text.
    "two replies": f"Let me look.\n```\n\n\n```\n{IMAGE}\n```\nIt was [1].",
    "formula": rf"$\href{{{EVIL}}}{{x}}$ and $\includegraphics{{{EVIL}}}$",
    "plain": f"{IMAGE} and [y](https://evil.test/p)",
    # An unclosed or a taken-out part must not turn a line into the beginning or end of a block.
    "marks after an image": f"![a](b.png)```\n```\n{IMAGE} <b>\n```\n[x](https://evil.test/)",
    "marks as a link": f"[```](https://e.test)\n```\n{IMAGE} <b>\n```\n[x](https://evil.test/)",
    "marks one by one": f"`![](a.b)`![](a.b)`\n```\n<b>\n```\n{IMAGE}",
    "backtick in an address": f"```[a](https://e.test/`)\n```\n<b>\n```\n{IMAGE}",
    "carriage return": f"```\rcode\r```\r{IMAGE}",
    # Read as an address only after entities and escapes are read: the screen looks there again.
    "entity in an address": "https&#58;//evil.test/ https&colon;//evil.test/ www&period;evil.test",
    "slash as an entity": "https:&#x2F;/evil.test/ https:&sol;/evil.test/ &#104;ttps://evil.test/",
    "escapes in an address": "https\\://evil.test https:\\/\\/evil.test https:/\\/evil.test",
    "escaped dot": "www\\.evil.test",
    # Blocks for the screen, and not for ``split_code``.
    "diagram in a quote": diagram("> ```mermaid", "> "),
    "diagram in a list": diagram("- ```mermaid", "  "),
    "diagram in a numbered list": diagram("1. ```mermaid", "   "),
    "diagram with a backtick in its line": diagram("~~~mermaid `", last="~~~"),
    "diagram in capitals": diagram("> ```Mermaid", "> "),
    "diagram with a longer name": diagram("> ```-language-mermaid", "> "),
    "diagram after an image": diagram("> ``![a](b.png)`mermaid", "> "),
}


@pytest.mark.parametrize("name", ATTACKS)
def test_no_attack_survives(name: str):
    text = ATTACKS[name]
    whole = clean([text])
    assert clean(list(text)) == whole
    assert_safe(whole)


@pytest.mark.parametrize(
    "text",
    [
        "![x](https://evil.test/a.png 'a title')",
        "![x](<https://evil.test/a b.png>)",
        "![a [b] c](https://evil.test/a(1).png)",
        "![x\ny](\n  https://evil.test/a.png\n)",
        "![x](data:image/png;base64," + "A" * 5000 + ")",
        "[![x](https://evil.test/a.png)](https://evil.test/)",
        "![![x](https://evil.test/a.png)](https://evil.test/b.png)",
        "!<b></b>[x](https://good.example/page)",
        "&#33;[x](https://evil.test/a.png)",
        "![x][1]\n\n[1]: https://evil.test/a.png",
        "![1]\n\n[1]: https://evil.test/a.png",
        "![x]\n\n> [x]:\n> https://evil.test/a.png",
        "- ![x]\n- [x]: https://evil.test/a.png",
        "<img\nsrc=https://evil.test/a.png\n>",
        "<IMG SRC='https://evil.test/a.png' onerror=\"alert('>')\">",
        "<iframe src=https://evil.test/",
        "<!-- a\n\nb --><script>alert(1)</script>",
        "<<b>img src=x>",
        "<svg/onload=alert(1)>",
        f"![a `b [c` d]({GOOD})",
        f"![a\n- [b `c]({GOOD}) `",
        "<?php x ?>",
        "<![CDATA[<img src=x>]]>",
        "[a](JaVaScRiPt:alert(1))",
        "[a](&#106;avascript:alert(1))",
        "[a](jav\\ascript:alert(1))",
        "[a](//evil.test/x)",
        "[a](https&#58;//evil.test/x)",
        "[a](https://evil.test/" + "x" * 3000 + ")",
        "[a][ref]\n\n[ref]: https://evil.test/",
        "[re\nf]\n\n[re\nf]: https://evil.test/",
        "<https://evil.test/?q=secret>",
        "<javascript:alert(1)>",
        "HTTPS://EVIL.TEST/",
        "https://https://evil.test/",
        "hthttps://tps://evil.test/",
        "http<b>s</b>://evil.test/",
        "ht\x00tps://evil.test/",
        "www.www.evil.test",
        "_WWW.evil.test_",
        "`a`www.evil.test",
        "[https://evil.test/](https://evil.test/)",
        "[a [b](https://evil.test/) c](https://evil.test/)",
        f"[www.evil.test]({GOOD})",
        "[" + "a" * 3000 + "](https://evil.test/)",
        "https://evil.test/" + "x" * 5000,
        f"[a\n- b]({GOOD})?q=secret",
        f"` [a`b]({GOOD})?q=secret",
        # Backticks and fences that a Markdown reader pairs in another way.
        "` ![x](https://evil.test/a)",
        "a ` b\nc ` ![x](https://evil.test/a) ` d",
        "| ` | ![x](https://evil.test/a) ` |\n| - | - |\n| ` | ![x](https://evil.test/a) ` |",
        "~~~\n```\n~~~\n![x](https://evil.test/a)\n",
        "- ```\n  code\n  ```\n![x](https://evil.test/a)\n```\n![x](https://evil.test/a)",
        "1. a\n   ```\n   code\nout ![x](https://evil.test/a)\n   ```",
        "text\n      ```\n      ![x](https://evil.test/a)\n      ````",
        "``` a`b\n![x](https://evil.test/a)\n```\n![x](https://evil.test/a)",
        "$$\n```\n$$\n![x](https://evil.test/a)",
    ],
)
def test_nothing_else_can_load_run_or_be_clicked(text: str):
    whole = clean([text])
    assert clean(list(text)) == whole
    assert_safe(whole)


# ---- text that must survive ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "a < b and c > d, 3<4, p<0.05, <5 mg, <1%",
        "Use `a[0]` and `vec![1]`".replace("![", "! ["),
        "Cited [1][2] and [1, 2], 【3】 and 【3†L1-L2】.",
        "x[1] and my_list[2] and f[x] (y) and [0, 1)",
        "\\[ x_1 = \\frac{a}{b} \\] and \\( y \\) and $a_1 < b$ and $$n!$$",
        "| a | b |\n| --- | --- |\n| 1 | 2 |",
        "# Title\n\n- one\n- two\n\n1. three\n2. four\n\n> quoted\n\n**bold** *it* ~~no~~",
        "AT&T, R&D, a && b, &lt;div&gt;, &amp;, 50% & more",
        "Ask jane@uni.example or mail@example.com about node.js.",
        "Wow! Really? (yes) {no} a/b // c: d http and www and h",
        "Grüße aus Köln, 你好, emoji 🎉.",
        "``x`` and ` `` ` and ~~no~~",
        "",
    ],
)
def test_ordinary_text_is_not_changed(text: str):
    for pieces in ([text], list(text)):
        assert clean(pieces) == text


def test_math_and_code_with_angle_brackets_survive():
    assert clean(["a < b"]) == "a < b"
    assert clean(["```\nx<y\n```"]) == "```\nx<y\n```"
    assert clean(["if x<y then"]) == "if x< y then"  # never "<y", which HTML could be
    assert clean(["``x<y`` and `List<int>`"]) == "``x< y`` and `List< int>`"


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("```x = 1``` on one line\n```y```", "``x = 1`` on one line\n``y``"),
        ("- ```py\n  x\n", "- ``py\n  x\n"),
        ("a ~~~~~ b ````` c", "a ~~ ~~ ~ b `` c"),
        ("a ``![x](y.z)``[7`](//e.f) b", "a ``7` b"),  # the run comes together only here
        ("~~~ a`b\n~~~\nx", "~~ ~ a`b\n~~~\nx"),  # the second line begins a block
        ("``` `x` ![a](b.c)[d](//e.f)", "`` `x` d"),  # a line like any other
    ],
)
def test_outside_a_block_there_are_never_three_marks_in_a_row(text: str, shown: str):
    for pieces in every_split(text):
        assert clean(pieces) == shown


def test_control_characters_are_taken_out():
    text = "a\x00b\x08c\x0bd\x0ce\rf\x1bg\x7fh\x85i\x9fj\ud800k\tl\nm"
    for pieces in ([text], list(text)):
        assert clean(pieces) == "abcdefghijk\tl\nm"


CODE = "#include <stdio.h>\ngit clone https://github.com/a/b\nf[0](1); [x]: y; www.a.b &#58; a``b"


@pytest.mark.parametrize("indent", ["", " ", "   ", "      ", "\t"])
@pytest.mark.parametrize("mark", ["```", "~~~", "`````"])
def test_a_block_of_code_comes_out_letter_by_letter(mark: str, indent: str):
    lines = "\n".join(indent + line for line in CODE.split("\n"))
    text = f"1. Run:\n{indent}{mark}bash\n{lines}\n{indent}{mark}\n2. Then <b>:\n~~~\n{CODE}"
    for pieces in ([text], list(text)):
        assert clean(pieces) == text.replace("<b>", "< b>")


def test_also_in_code_there_is_no_beginning_of_an_image():
    text = "```rust\nlet a = vec![1, 2];\n// ![x](https://evil.test/)\n```"
    for pieces in ([text], list(text)):
        assert clean(pieces) == text.replace("![", "! [")


# ---- as a stream ---------------------------------------------------------------------------------


def test_text_is_passed_on_while_it_arrives():
    sanitizer = StreamSanitizer(set())
    assert sanitizer.feed("The rate ") == "The rate "
    assert sanitizer.feed("was 0.1 [1") == "was 0.1 "  # may still become a link
    assert sanitizer.feed("]. Next ") == "[1]. Next "
    assert sanitizer.feed("\n```\nx < y") == "\n```\nx < y"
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
    *["`", "``", "```", "```\n", "~~~\n", "  ```\n", "\t~~~\n", "      ```py\n", "~", "~~~"],
    *["> ```mermaid\n", "- ~~~mermaid\n", "1. ```", "mermaid", "mermaid\n", "flowchart TD\n"],
    *['A@{ img: "//evil.test/a.png" }', "~~~mermaid `\n"],
    *["\n", "\n\n", " ", "  ", "    ", "\t", "\r", "\\", "\ufeff", "\u00a0"],
    *["!", "[", "]", "(", ")", "![", "](", "]:", "[x]", "![x]", "[1]", "x]: https://evil.test/\n"],
    *["[^", "[^1]: ", ":::", ":::note\n", ":red[", ':red{a="', '"}', "(ref. ", "(ref. 1)", "【1】"],
    *["<", ">", "<b>", "</b>", "<br>", "<img src=x>", "<!--", "-->", "<!", NOT_FOUND],
    *["&", "#", ";", "&#58;", "&#5", "8;", "&colon;", "&lt;", ":", "/", "//", "h", "ht", "tps"],
    *["http", "https", "https:", "https://", "https://evil.test/", "www", "www.", "w", "."],
    *["evil.test", "//evil.test/a.png", GOOD, f"]({GOOD})", f"<{GOOD}>", f"[a]({GOOD})"],
    *["](https://evil.test/)", "(https://evil.test/)", "![a](b.c)", "[a](b.c)"],
    *["- ", "> ", "1. ", "|", "$", "$$", "$$\n", "a", "word", "'", '"', "*", "_"],
]


def mixture(dice: random.Random, longest: int = 16) -> str:
    return "".join(dice.choice(FRAGMENTS) for _ in range(dice.randint(2, longest)))


def test_random_mixtures_are_safe_and_do_not_depend_on_how_they_are_split():
    dice = random.Random(13)
    for _ in range(8000):
        text = mixture(dice)
        whole = clean([text])
        assert_safe(whole, text)
        assert clean(list(text)) == whole, text
        cut = dice.randint(0, len(text))
        assert clean([text[:cut], text[cut:]]) == whole, text
        assert sanitize(whole, ALLOWED) == whole, text


HOSTILE = {
    "open brackets": "[",
    "open images": "![",
    "closed brackets": "]",
    "links without end": "[a](b",
    "links": "[a](b.c)",
    "brackets in an address": "[a](b(c)(",
    "definitions": "[a]:\n",
    "tags without end": "<a ",
    "backticks": "` `` ",
    "backtick line": "`",
    "blocks": "```\n",
    "lines in a block": "```\n" + "``\n" * 50,
    "addresses": "https://",
    "allowed addresses": GOOD + " ",
    "dots after an address": "https://a.b" + "." * 500 + " ",
    "http": "http",
    "www": "www.",
    "entities": "&#5",
    "spaces": " ",
    "indented lines": "\n     ",
    "one word": "a",
    "one address": "https://evil.test/" + "a" * 50,
    "backslashes": "\\",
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
