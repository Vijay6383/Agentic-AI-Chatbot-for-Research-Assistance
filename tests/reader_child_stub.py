"""A reading child for tests, started in place of the real one: python reader_child_stub.py
<behavior> <pid file>. It is the real child (it reads the request, keeps the channel, ends when its
parent is gone) except for what it does in the "docling" mode:

    hang      starts a child of its own, writes both process ids to the pid file, and never answers
    hang_both the same, also when the plain reader is asked (the fallback)
    slow      does the same as hang, but says "10 percent" once its process runs (a reading
              stopped in the middle)
    crash     ends at once without a word, as a process that is killed does
    noisy     prints to the normal output (which must not reach the parent), then answers
    environment   answers with the names of its environment variables and its folder for files
    broken    answers with an error code ("failed") and the name of an error class
    bad       answers with something that is not a document
    setup     answers with the code for "Docling or its models are not there"
    tick      says "10 percent", waits until the file "go" is next to the pid file, then answers
              with a reading of one paragraph made by "docling"
"""

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from research_assistant.parsing import child


def _start_grandchild_and_report(pid_file: Path) -> None:
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
    with pid_file.open("a") as file:  # appended: a reading that is tried twice reports twice
        file.write(f"{os.getpid()} {grandchild.pid} ")


def main() -> None:
    behavior, pid_file = sys.argv[1], Path(sys.argv[2])

    def hang(request: dict[str, Any], channel: TextIO) -> None:
        _start_grandchild_and_report(pid_file)
        time.sleep(3600)

    def slow(request: dict[str, Any], channel: TextIO) -> None:
        # its own process first: one that is still being started when the child is ended is not
        # in the tree that is ended, and that is not what the tests with this stub look at
        _start_grandchild_and_report(pid_file)
        child._send(channel, {"progress": 10})
        time.sleep(3600)

    def crash(request: dict[str, Any], channel: TextIO) -> None:
        os._exit(1)

    def noisy(request: dict[str, Any], channel: TextIO) -> None:
        print("not json at all, on the normal output")
        sys.stdout.flush()
        os.write(1, b'{"result": "this is not a document"}\n')  # the same, written to fd 1
        child._send(channel, {"result": {"title": "t", "page_count": None, "reader": "plain",
                                          "blocks": []}})  # fmt: skip

    def environment(request: dict[str, Any], channel: TextIO) -> None:
        child._send(
            channel,
            {"result": {"names": sorted(os.environ), "temp": os.environ.get("TEMP", "")}},
        )

    def broken(request: dict[str, Any], channel: TextIO) -> None:
        child._send(channel, {"error": child.FAILED, "kind": "KeyError"})

    def bad(request: dict[str, Any], channel: TextIO) -> None:
        child._send(channel, {"result": {"nonsense": 1}})

    def not_an_object(request: dict[str, Any], channel: TextIO) -> None:
        child._send(channel, {"result": ["not", "a", "reading"]})

    def setup(request: dict[str, Any], channel: TextIO) -> None:
        child._send(channel, {"error": child.SETUP, "kind": "models"})

    def tick(request: dict[str, Any], channel: TextIO) -> None:
        child._send(channel, {"progress": 10})
        go = pid_file.with_name("go")
        while not go.exists():
            time.sleep(0.02)
        paragraph = {"kind": "paragraph", "text": "Read by Docling.", "page": 1, "level": None,
                     "table": None}  # fmt: skip
        child._send(
            channel,
            {"result": {"title": request["title"], "page_count": 2, "reader": "docling",
                        "blocks": [paragraph]}},
        )  # fmt: skip

    child._MODES["docling"] = {
        "hang": hang, "hang_both": hang, "slow": slow, "crash": crash, "noisy": noisy,
        "environment": environment, "broken": broken, "setup": setup, "tick": tick, "bad": bad,
        "not_an_object": not_an_object,
    }[behavior]  # fmt: skip
    if behavior == "hang_both":
        child._MODES["plain"] = hang
    child.main()


if __name__ == "__main__":
    main()
