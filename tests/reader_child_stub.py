"""A reading child for tests, started in place of the real one: python reader_child_stub.py
<behavior> <pid file>. It is the real child (it reads the request, keeps the channel, ends when its
parent is gone) except for what it does in the "docling" mode:

    hang      starts a child of its own, writes both process ids to the pid file, and never answers
    hang_both the same, also when the plain reader is asked (the fallback)
    slow      says "10 percent", then does the same as hang (a reading stopped in the middle)
    crash     ends at once without a word, as a process that is killed does
    noisy     prints to the normal output (which must not reach the parent), then answers
    environment   answers with the names of its environment variables and its folder for files
    broken    answers with an error code ("failed")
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
        child._send(channel, {"progress": 10})
        hang(request, channel)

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
        child._send(channel, {"error": child.FAILED})

    child._MODES["docling"] = {
        "hang": hang, "hang_both": hang, "slow": slow, "crash": crash, "noisy": noisy,
        "environment": environment, "broken": broken,
    }[behavior]  # fmt: skip
    if behavior == "hang_both":
        child._MODES["plain"] = hang
    child.main()


if __name__ == "__main__":
    main()
