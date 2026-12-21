"""Password hashing with Argon2id.

Hashing is slow and uses memory on purpose. It runs in the normal worker threads, and at most
``MAX_AT_ONCE`` run at a time, so a burst of sign-ins cannot use up every thread or the memory.
"""

import threading
from functools import lru_cache
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

MAX_AT_ONCE = 4


def make_hasher() -> PasswordHasher:
    """The library's defaults: Argon2id with 64 MiB, 3 passes and 4 lanes (RFC 9106, low memory)."""
    return PasswordHasher()


HASHER = make_hasher()  # tests swap in cheap settings (tests/conftest.py)
_slots = threading.BoundedSemaphore(MAX_AT_ONCE)


def hash_password(password: str) -> str:
    with _slots:
        return HASHER.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    """Whether ``password`` matches ``hashed``. Anything that is not a hash made by Argon2
    (such as the "!" of a user that cannot sign in) matches nothing."""
    with _slots:
        try:
            return HASHER.verify(hashed, password)
        except (VerificationError, InvalidHashError):
            return False


@lru_cache(maxsize=2)
def _dummy_for(hasher: Any) -> str:
    return str(hasher.hash("no one has this password"))


def dummy_hash() -> str:
    """A fixed hash made with the current settings. Checking a password against it takes as long
    as a real check, so an unknown email cannot be told from a wrong password by the time."""
    return _dummy_for(HASHER)
