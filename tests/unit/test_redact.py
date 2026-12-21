from research_assistant.config import redact_url


def test_user_and_password_are_removed_from_an_address():
    assert redact_url("http://me:s3cret-pw@host:11434") == "http://host:11434"
    assert redact_url("http://me@host/a/b?x=1") == "http://host/a/b?x=1"
    assert redact_url("postgresql+psycopg://u:p%40ss@db:5432/x") == "postgresql+psycopg://db:5432/x"
    assert redact_url("http://[::1]:6333") == "http://[::1]:6333"


def test_an_address_without_a_password_is_left_alone():
    assert redact_url("http://127.0.0.1:6333") == "http://127.0.0.1:6333"
    assert redact_url("http://localhost:11434/") == "http://localhost:11434/"


def test_something_that_is_not_an_address_never_shows_what_looks_like_a_password():
    assert "s3cret" not in redact_url("me:s3cret@host")
    assert "s3cret" not in redact_url("http://me:s3cret@[bad")
    assert redact_url("") == ""


def test_it_cuts_at_the_last_at_sign_after_the_scheme_as_a_second_line_of_defence():
    """For an address that settings would have refused, nothing before the last @ is shown."""
    for written in [
        "http://me:Zq7a/Zq7b@127.0.0.1:9",
        "http://me:Zq7a?Zq7b@127.0.0.1:9",
        "http://me:Zq7a#Zq7b@127.0.0.1:9",
        "me:Zq7a/Zq7b@127.0.0.1:9",
        "http://me:Zq7a@Zq7b@127.0.0.1:9",
    ]:
        assert "Zq7" not in redact_url(written), written


def test_a_colon_in_a_password_is_fine_and_is_not_shown():
    assert redact_url("http://me:Zq7a:Zq7b@127.0.0.1:9") == "http://127.0.0.1:9"
