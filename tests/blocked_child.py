"""The real reading child with a package that cannot be imported, as in a broken installation.

    python -I blocked_child.py <package>[:OSError][,<package>...]

An import of the package raises ``ImportError``, or with ``:OSError`` what a library that cannot be
loaded raises (torch does, on Linux).
"""

import sys
from collections.abc import Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType


class LibraryMissing(MetaPathFinder):
    def __init__(self, package: str) -> None:
        self.package = package

    def find_spec(
        self, name: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if name == self.package:
            raise OSError(f"a library of {name} cannot be loaded")
        return None


def main() -> None:
    for name in sys.argv[1].split(","):
        package, _, error = name.partition(":")
        if error == "OSError":
            sys.meta_path.insert(0, LibraryMissing(package))
        else:
            sys.modules[package] = None  # type: ignore[assignment]  # an import raises ImportError
    from research_assistant.parsing import child

    child.main()


if __name__ == "__main__":
    main()
