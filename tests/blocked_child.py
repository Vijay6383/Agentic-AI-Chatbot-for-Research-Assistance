"""The real reading child with a package that cannot be imported, as in a broken installation.

python -I blocked_child.py <package>[,<package>...]
"""

import sys


def main() -> None:
    for name in sys.argv[1].split(","):
        sys.modules[name] = None  # type: ignore[assignment]  # an import of it raises ImportError
    from research_assistant.parsing import child

    child.main()


if __name__ == "__main__":
    main()
