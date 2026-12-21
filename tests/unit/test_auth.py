"""Passwords and tokens, without a database or the API."""

import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import jwt
import pytest
from argon2 import PasswordHasher

from research_assistant.auth import passwords, tokens
from research_assistant.config import get_settings

# ---- passwords ------------------------------------------------------------------------------


def test_the_real_hash_settings_are_argon2id_with_a_strong_cost():
    """Every other test uses cheap settings; this is the one that checks the real ones."""
    real = passwords.make_hasher()
    hashed = real.hash("a long enough password")
    assert hashed.startswith("$argon2id$v=19$m=65536,t=3,p=4$")  # 64 MiB, 3 passes, 4 lanes
    assert real.verify(hashed, "a long enough password")


def test_a_password_checks_out_only_against_its_own_hash():
    hashed = passwords.hash_password("correct horse battery")
    assert hashed != "correct horse battery" and hashed.startswith("$argon2id$")
    assert passwords.verify_password("correct horse battery", hashed)
    assert not passwords.verify_password("Correct horse battery", hashed)
    assert passwords.hash_password("correct horse battery") != hashed  # a fresh salt each time


@pytest.mark.parametrize("stored", ["!", "", "not a hash", "$argon2id$garbage"])
def test_something_that_is_not_a_hash_never_matches(stored: str):
    assert passwords.verify_password("!", stored) is False
    assert passwords.verify_password("anything at all", stored) is False


class CountingHasher:
    """Stands in for the Argon2 hasher and records how many calls run at the same time."""

    def __init__(self) -> None:
        self.running = 0
        self.most = 0
        self._lock = threading.Lock()
        self._real = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)

    def hash(self, password: str) -> str:
        return self._slowly(lambda: self._real.hash(password))

    def verify(self, hashed: str, password: str) -> bool:
        return self._slowly(lambda: self._real.verify(hashed, password))

    def _slowly(self, work: Any) -> Any:
        with self._lock:
            self.running += 1
            self.most = max(self.most, self.running)
        try:
            time.sleep(0.05)
            return work()
        finally:
            with self._lock:
                self.running -= 1


def test_only_a_few_passwords_are_hashed_at_the_same_time(monkeypatch: pytest.MonkeyPatch):
    counting = CountingHasher()
    monkeypatch.setattr(passwords, "HASHER", counting)
    threads = [
        threading.Thread(target=passwords.hash_password, args=("x" * 12,)) for _ in range(16)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert 1 < counting.most <= passwords.MAX_AT_ONCE


# ---- tokens ---------------------------------------------------------------------------------

SECRET = "s" * 64  # long enough for HS512 too, so only the algorithm differs


@pytest.fixture(autouse=True)
def _fresh_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    tokens.forget_generated_secret()
    monkeypatch.setenv("JWT_SECRET", SECRET)
    get_settings.cache_clear()


def _forged(claims: dict[str, Any], secret: str = SECRET, algorithm: str = "HS256") -> str:
    return jwt.encode(claims, secret, algorithm=algorithm)


def _claims(**changes: Any) -> dict[str, Any]:
    now = datetime.now(UTC)
    claims = {"sub": str(uuid4()), "iat": now, "exp": now + timedelta(minutes=5)}
    return {**claims, **changes}


def test_a_token_gives_back_the_user_it_was_made_for():
    user_id = uuid4()
    assert tokens.read_token(tokens.issue_token(user_id)) == user_id


def test_a_token_lasts_sixty_minutes():
    now = datetime.now(UTC)
    decoded = jwt.decode(tokens.issue_token(uuid4(), now=now), SECRET, algorithms=["HS256"])
    assert decoded["exp"] - decoded["iat"] == 60 * 60
    assert decoded["iat"] == int(now.timestamp())


def test_an_expired_token_is_refused():
    started = datetime.now(UTC) - timedelta(minutes=61)
    with pytest.raises(tokens.InvalidToken):
        tokens.read_token(tokens.issue_token(uuid4(), now=started))
    still_good = datetime.now(UTC) - timedelta(minutes=59)
    tokens.read_token(tokens.issue_token(uuid4(), now=still_good))


def test_altered_and_foreign_tokens_are_refused():
    good = tokens.issue_token(uuid4())
    header, payload, signature = good.split(".")
    other = tokens.issue_token(uuid4()).split(".")[1]
    for bad in [
        header + "." + payload + "." + signature[:-2] + ("AA" if signature[-2:] != "AA" else "BB"),
        header + "." + other + "." + signature,  # another person's payload, this signature
        _forged(_claims(), secret="x" * 64),  # signed with another secret
        _forged(_claims(), algorithm="HS512"),  # the algorithm is fixed to HS256
        jwt.encode(_claims(), None, algorithm="none"),  # unsigned
        "not a token",
        "",
        good + "x",
    ]:
        with pytest.raises(tokens.InvalidToken):
            tokens.read_token(bad)


@pytest.mark.parametrize("missing", ["exp", "iat", "sub"])
def test_a_token_without_exp_iat_or_sub_is_refused(missing: str):
    claims = _claims()
    del claims[missing]
    with pytest.raises(tokens.InvalidToken):
        tokens.read_token(_forged(claims))


def test_a_subject_that_is_not_a_user_id_is_refused():
    with pytest.raises(tokens.InvalidToken):
        tokens.read_token(_forged(_claims(sub="not-a-uuid")))


def test_a_secret_under_32_characters_stops_the_start_with_a_plain_message(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("JWT_SECRET", "short" * 6)  # 30 characters
    get_settings.cache_clear()
    with pytest.raises(tokens.SecretTooShort, match="JWT_SECRET is too short.*32"):
        tokens.signing_secret()
    monkeypatch.setenv("JWT_SECRET", "s" * 32)
    get_settings.cache_clear()
    assert tokens.signing_secret() == "s" * 32


def test_without_a_secret_the_api_makes_a_random_one_and_says_what_that_means(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.delenv("JWT_SECRET")
    get_settings.cache_clear()
    caplog.set_level(logging.WARNING)
    first = tokens.signing_secret()
    assert len(first) >= 32
    assert tokens.signing_secret() == first  # the same one for the whole run
    assert caplog.text.count("is not set") == 1  # said once
    assert "sign-ins end" in caplog.text and first not in caplog.text
    user_id = uuid4()
    assert tokens.read_token(tokens.issue_token(user_id)) == user_id
