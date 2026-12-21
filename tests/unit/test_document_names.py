from research_assistant.documents.service import MAX_FILENAME_LENGTH, display_name, distinct_name


def test_only_the_last_part_of_a_path_is_shown():
    assert display_name("../../evil.pdf") == "evil.pdf"
    assert display_name("C:\\Users\\me\\paper.pdf") == "paper.pdf"


def test_control_characters_are_removed():
    assert display_name("pa\x00per\n\u202e.pdf") == "paper.pdf"


def test_long_names_are_cut_but_keep_their_extension():
    name = display_name("a" * 500 + ".pdf")
    assert len(name) == MAX_FILENAME_LENGTH and name.endswith("aaa.pdf")


def test_an_empty_name_gets_a_placeholder():
    assert display_name("/") == "document"


def test_a_taken_name_gets_the_next_free_number():
    assert distinct_name("report.txt", set()) == "report.txt"
    assert distinct_name("report.txt", {"report.txt"}) == "report (2).txt"
    assert distinct_name("report.txt", {"report.txt", "report (2).txt"}) == "report (3).txt"
    assert distinct_name("notes", {"notes"}) == "notes (2)"
