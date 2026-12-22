"""From Docling's document to blocks, with documents made by hand: the cases that are hard to
get out of a real file with a layout model (equations, numbers of lists). No model is loaded."""

import pytest

pytest.importorskip("docling_core")
from docling_core.types.doc import BoundingBox, DocItemLabel, ProvenanceItem  # noqa: E402
from docling_core.types.doc.document import DoclingDocument  # noqa: E402

from research_assistant.parsing.docling_reader import _blocks  # noqa: E402

pytestmark = pytest.mark.real_reading


def on_page(number: int) -> ProvenanceItem:
    return ProvenanceItem(page_no=number, bbox=BoundingBox(l=0, t=10, r=10, b=0), charspan=(0, 1))


def test_an_equation_is_kept_with_the_characters_that_docling_keeps_for_it():
    document = DoclingDocument(name="t")
    document.add_text(label=DocItemLabel.TEXT, text="The loss is", prov=on_page(1))
    document.add_text(
        label=DocItemLabel.FORMULA, text="", orig="L(θ) = Σ ℓ(x) + λ‖θ‖² (1)", prov=on_page(1)
    )
    document.add_text(label=DocItemLabel.FORMULA, text="x = 1", orig="ignored", prov=on_page(1))
    assert [(b.kind, b.text, b.page) for b in _blocks(document, markdown=False)] == [
        ("paragraph", "The loss is", 1),
        ("paragraph", "L(θ) = Σ ℓ(x) + λ‖θ‖² (1)", 1),
        ("paragraph", "x = 1", 1),  # the text, when there is some, is the better of the two
    ]


def test_numbered_items_keep_their_marker_and_plain_bullets_get_none():
    document = DoclingDocument(name="t")
    group = document.add_list_group()
    document.add_list_item(
        "A. Smith. Deep results.", enumerated=True, marker="[1]", parent=group, prov=on_page(2)
    )
    document.add_list_item(
        "Repeat step 1", enumerated=True, marker="2.", parent=group, prov=on_page(2)
    )
    document.add_list_item(
        "lettered", enumerated=False, marker="(a)", parent=group, prov=on_page(2)
    )
    document.add_list_item("a bullet", enumerated=False, marker="•", parent=group, prov=on_page(2))
    document.add_list_item("a dash", enumerated=False, marker="-", parent=group, prov=on_page(2))
    document.add_list_item("no marker", enumerated=False, marker="", parent=group, prov=on_page(2))
    assert [(b.kind, b.text) for b in _blocks(document, markdown=False)] == [
        ("list_item", "[1] A. Smith. Deep results."),
        ("list_item", "2. Repeat step 1"),
        ("list_item", "(a) lettered"),
        ("list_item", "a bullet"),
        ("list_item", "a dash"),
        ("list_item", "no marker"),
    ]
