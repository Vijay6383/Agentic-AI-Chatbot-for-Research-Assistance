"""The command ``research-assistant``. Its one job so far is ``reindex``.

It needs neither FastAPI nor Docling, so it also runs in the worker's image.
"""

import argparse
import logging

from research_assistant.config import settings_or_exit
from research_assistant.db.migrate import upgrade_database_locked
from research_assistant.db.session import get_engine
from research_assistant.db.setup import connection_failure_reason, is_connection_failure
from research_assistant.errors import safe_reason


def _reindex() -> None:
    settings = settings_or_exit()
    # Loading the model takes seconds: not needed to show the help.
    from research_assistant.db.locks import LockLost
    from research_assistant.jobs.reindex import ReindexRunning, reindex
    from research_assistant.jobs.worker import build_services

    try:
        upgrade_database_locked()
        reindex(build_services(settings))
    except (ReindexRunning, LockLost) as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        reason = (
            connection_failure_reason(error) if is_connection_failure(error) else safe_reason(error)
        )
        raise SystemExit(
            f"reindex did not finish ({reason}). Check that Postgres and Qdrant are running and "
            "that the embedding model can be loaded, then run it again."
        ) from None
    finally:
        get_engine().dispose()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="research-assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "reindex",
        help="move the search to the splitting and embedding model of the settings",
        description="Build a new search index from the text of the documents that were read "
        "before, switch to it and remove the old one. The app can keep running.",
    )
    parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    _reindex()


if __name__ == "__main__":
    main()
