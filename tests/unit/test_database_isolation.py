from research_assistant.db.session import get_engine


def test_a_test_outside_the_integration_folder_never_gets_the_real_database():
    # Creating an engine does not connect, so this only checks the name.
    assert get_engine().url.database.endswith("_test")
